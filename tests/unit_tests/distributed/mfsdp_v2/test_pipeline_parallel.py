# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Pipeline-parallel integration tests for MFSDP v2.

``virtual_pipeline_model_parallel_size > 1`` manifests as multiple model chunks
on a rank, and ``wrap_model_chunks_with_ddp`` wraps each chunk in its own
``FullyShardedDataParallelV2``. For MFSDP v2 the helper opens one ambient
``fully_shard_context`` around the whole per-chunk loop; each chunk's adapter
joins it through ``current_fully_shard_context()`` instead of opening a second
context, and the helper finalizes the shared context exactly once after the
loop. This test drives the helper directly and asserts that all wrapped chunks
share the same ``FsdpContext``.
"""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from megatron.core import Timers
from megatron.core.distributed import DistributedDataParallelConfig, FullyShardedDataParallel
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallelV2
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental import (
    GradientFinalizationMode,
    PrefetchOrder,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.execution_order import (
    ExecutionEvent,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.fully_shard import (
    current_fully_shard_context,
)
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.module import FsdpModule
from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.phase import Phase
from megatron.core.energy_monitor import EnergyMonitor
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.schedules import (
    forward_backward_pipelining_without_interleaving,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import TransformerConfig
from megatron.training import global_vars, training
from megatron.training.state import TrainState
from megatron.training.training import wrap_model_chunks_with_ddp
from tests.unit_tests.distributed.mfsdp_v2.mcore_utils import destroy_model_parallel
from tests.unit_tests.test_utilities import Utils


class _VirtualPipelineChunk(nn.Module):
    """One virtual-pipeline stage: a tiny dense block with its own parameters."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        # finalize_model_grads reads the model config and embedding-sharing contract.
        self.config = config
        # This dense chunk has no input embeddings. The finalizer also uses this
        # attribute to locate the underlying MCore model through its wrappers.
        self.pre_process = False
        self.share_embeddings_and_output_weights = False
        self.fc = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _mfsdp_v2_ddp_config() -> DistributedDataParallelConfig:
    """A DistributedDataParallelConfig accepted by MFSDP v2 validation."""
    return DistributedDataParallelConfig(
        use_megatron_fsdp=True,
        megatron_fsdp_version=2,
        data_parallel_sharding_strategy="optim_grads_params",
    )


@pytest.fixture
def process_group_collection(distributed_setup, request):
    """Reset model-parallel state before distributed_setup tears down the groups."""
    Utils.initialize_model_parallel(
        tensor_model_parallel_size=1, pipeline_model_parallel_size=getattr(request, "param", 1)
    )
    yield ProcessGroupCollection.use_mpu_process_groups()
    destroy_model_parallel()


@pytest.mark.parametrize("process_group_collection", [2], indirect=True)
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires at least 2 CUDA devices.")
def test_shared_context_across_virtual_pipeline_chunks(distributed_setup, process_group_collection):
    """Shared chunks record their complete execution across separate backward calls."""
    device = distributed_setup.device

    # The ambient context is shared for both ordinary PP and VPP wrapping.
    config = TransformerConfig(
        num_layers=4,
        hidden_size=16,
        num_attention_heads=1,
        bf16=True,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=2,
    )

    chunks = [
        _VirtualPipelineChunk(config).to(device=device, dtype=torch.bfloat16) for _ in range(2)
    ]
    wrapped_chunks = wrap_model_chunks_with_ddp(
        chunks,
        config,
        _mfsdp_v2_ddp_config(),
        DP=FullyShardedDataParallel,
        pg_collection=process_group_collection,
        disable_bucketing_per_chunk=[False] * len(chunks),
    )

    # Every chunk is an MFSDP v2 wrapper whose root is an FsdpModule.
    assert len(wrapped_chunks) == len(chunks)
    for wrapped_chunk in wrapped_chunks:
        assert isinstance(wrapped_chunk, FullyShardedDataParallelV2)
        assert isinstance(wrapped_chunk.module, FsdpModule)

    # The whole point of the feature: all chunks share ONE context, so each chunk
    # must report the same context object as the first one.
    context = wrapped_chunks[0].module.context
    for wrapped_chunk in wrapped_chunks:
        assert wrapped_chunk.module.context is context

    # The shared context was finalized exactly once after the loop, so it is
    # ready to drive forward/backward without an extra finalize.
    context.ensure_finalized()

    # The helper left no ambient context behind: the chunks joined its scope and
    # that scope, which owned the only finalize call, has since exited.
    assert current_fully_shard_context() is None

    assert context.prefetch_order is PrefetchOrder.RECORDED
    inputs = torch.ones(2, 16, device=device, dtype=torch.bfloat16)
    expected = (
        [ExecutionEvent(chunk.module, Phase.FORWARD) for chunk in wrapped_chunks]
        + [ExecutionEvent(chunk.module, Phase.BACKWARD) for chunk in reversed(wrapped_chunks)]
    ) * 2
    with context.finalize_gradients(mode=GradientFinalizationMode.REDUCE_OUTER):
        for _ in range(2):
            for chunk in wrapped_chunks:
                chunk.zero_grad(set_to_none=True)
            for microbatch in range(2):
                with wrapped_chunks[0].no_sync() if microbatch == 0 else nullcontext():
                    outputs = [chunk(inputs) for chunk in wrapped_chunks]
                    for output in reversed(outputs):
                        output.float().sum().backward()
            # Exercise production schedule completion so a missing context.post_backward()
            # in finalize_model_grads cannot be hidden by calling it directly in the test.
            finalize_model_grads(wrapped_chunks, pg_collection=process_group_collection)
            assert not context.is_recording_execution_order
            assert list(context.execution_order) == expected
            assert context.execution_order.position == 0
            # Each of two microbatches contributes two to every weight gradient.
            for chunk in wrapped_chunks:
                for parameter in chunk.parameters():
                    torch.testing.assert_close(
                        parameter.grad, torch.full_like(parameter.grad, 4), rtol=0, atol=0
                    )


@pytest.mark.parametrize("process_group_collection", [2], indirect=True)
@pytest.mark.skipif(Utils.world_size < 2, reason="Requires two pipeline stages.")
def test_training_reduces_pipeline_gradients(
    distributed_setup, process_group_collection, run_config, monkeypatch
):
    """Training's MFSDP v2 hook registration must allow the final backward to reduce."""
    pg = process_group_collection
    config = TransformerConfig(
        num_layers=2,
        hidden_size=1,
        num_attention_heads=1,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
    )

    class Stage(_VirtualPipelineChunk):
        def __init__(self):
            super().__init__(dim=1)
            self.config = config
            self.pg_collection = pg
            self.pre_process = False
            self.share_embeddings_and_output_weights = False
            nn.init.ones_(self.fc.weight)

        def set_input_tensor(self, tensors):
            self.input_tensor = tensors[0]

        def forward(self, inputs):
            return super().forward(self.input_tensor if inputs is None else inputs)

    model = FullyShardedDataParallelV2(
        config,
        DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            megatron_fsdp_version=2,
            data_parallel_sharding_strategy="no_shard",
        ),
        Stage().to(distributed_setup.device),
        pg_collection=pg,
    )
    run_config.dist.align_grad_reduce = True
    for name, value in {
        "_GLOBAL_ARGS": SimpleNamespace(),
        "_GLOBAL_TRAIN_STATE": TrainState(),
        "_GLOBAL_TIMERS": Timers(0, "minmax"),
        "_GLOBAL_ENERGY_MONITOR": EnergyMonitor(),
    }.items():
        monkeypatch.setattr(global_vars, name, value)

    def forward_step(_iterator, wrapped):
        inputs = torch.full((1, 1, 1), float(pg.dp.rank() + 1), device=distributed_setup.device)
        return wrapped(inputs if pg.pp.rank() == 0 else None), lambda output: (output.sum(), {})

    class BackwardComplete(Exception):
        pass

    def run_schedule(_message):
        # Run after train() installs its hooks, before unrelated training-loop setup.
        forward_backward_pipelining_without_interleaving(
            forward_step_func=forward_step,
            data_iterator=None,
            model=[model],
            num_microbatches=1,
            seq_length=1,
            micro_batch_size=1,
            p2p_communicator=P2PCommunicator(pp_group=pg.pp, config=config),
            pg_collection=pg,
        )
        raise BackwardComplete()

    monkeypatch.setattr(training, "print_datetime", run_schedule)
    with pytest.raises(BackwardComplete):
        training.train(
            forward_step_func=forward_step,
            model=[model],
            optimizer=None,
            opt_param_scheduler=None,
            train_data_iterator=None,
            config=config,
            checkpointing_context={},
            next_train_iterator=lambda _iteration, iterator: iterator,
            run_eval=None,
        )
    gradient = model.module.fc.weight.grad
    assert not any(placement.is_partial() for placement in gradient.placements)
    # Each unit-weight stage has dloss/dweight = input; DP must average the inputs.
    torch.testing.assert_close(
        gradient.to_local(), torch.full_like(gradient.to_local(), (pg.dp.size() + 1) / 2)
    )
