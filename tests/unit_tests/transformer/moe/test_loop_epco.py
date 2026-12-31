# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Regression checks for the opt-in Loop TE expert backend."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
    OffloadTensorGroup,
    is_fine_grained_offload_suppressed,
)
from megatron.core.pipeline_parallel.pinned_activation_buffer import PinnedActivationBuffer
from megatron.core.transformer.forward_replay import (
    forced_router_draw,
    in_forward_replay,
    replay_contexts,
    routing_tape_active,
    taped_topk,
)
from megatron.core.transformer.moe.epco_contract import fixed_receive_capacity, validate_epco
from megatron.core.transformer.moe.megakernel.mok.runtime import _MoKCallSpec
from megatron.core.transformer.moe.megakernel.te_fused_moe_op import backend
from megatron.core.transformer.moe.megakernel.te_fused_moe_op.replay import (
    restore_routing,
    save_routing,
)


def test_replay_uses_recomputed_receive_order():
    """Two rows within each expert swap places without changing the expert counts."""
    permutations = [torch.tensor([0, 1, 2, 3]), torch.tensor([1, 0, 3, 2])]
    calls = []

    class RouteContext:
        def save_for_backward(self, *values):
            self.to_save = values

    class GroupedProjection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, weight):
            order = permutations[len(calls)]
            handle = order.byte()
            buffer = SimpleNamespace(handle_mem=handle, eager=False, zero_copy=False)
            offsets = torch.tensor([0, 2, 4], dtype=torch.int64)
            received = x[order]
            state = RouteContext()
            state.buffer = buffer
            state.expert_token_offsets = offsets
            state.save_for_backward(received, weight)
            calls.append(buffer)
            marker = Mock()
            save_routing(state, buffer, offsets, marker)
            marker.assert_called_once_with(handle, offsets)
            assert handle._do_not_offload and offsets._do_not_offload
            assert buffer.handle_mem is handle and state.buffer.handle_mem is None
            ctx.save_for_backward(*state.to_save)
            state.to_save = None
            ctx.state = state
            return (received @ weight)[order.argsort()]

        @staticmethod
        def backward(ctx, dy):
            ctx.state.saved_tensors = ctx.saved_tensors
            state = restore_routing(ctx.state)
            received, weight = state.saved_tensors
            order = state.buffer.handle_mem.long()
            torch.testing.assert_close(order, permutations[1])
            assert ctx.state.buffer.handle_mem is None
            dr = dy[order]
            return (dr @ weight.T)[order.argsort()], received.T @ dr

    x = torch.arange(12, dtype=torch.float32).reshape(4, 3).requires_grad_()
    weight = torch.arange(6, dtype=torch.float32).reshape(3, 2).requires_grad_()
    dy = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    y = checkpoint(GroupedProjection.apply, x, weight, use_reentrant=False)
    y.backward(dy)
    assert len(calls) == 2
    torch.testing.assert_close(y, x @ weight)
    torch.testing.assert_close(x.grad, dy @ weight.T)
    torch.testing.assert_close(weight.grad, x.T @ dy)


def test_receive_capacity_does_not_enable_token_dropping():
    config = SimpleNamespace(
        moe_megakernel_backend_config={"max_tokens_per_rank": 16384},
        moe_expert_capacity_factor=None,
        moe_expert_rank_capacity_factor=1.125,
        moe_pad_expert_input_to_capacity=False,
        moe_router_topk=8,
        num_moe_experts=256,
        expert_model_parallel_size=64,
    )
    assert fixed_receive_capacity(config, 16384, 256) == 147456
    config.moe_expert_rank_capacity_factor = 1.001
    with pytest.raises(ValueError, match="alignment slack"):
        fixed_receive_capacity(config, 16384, 256)
    config.moe_expert_capacity_factor = 1.125
    with pytest.raises(ValueError, match="token-dropping"):
        fixed_receive_capacity(config, 16384, 256)


def test_non_te_backend_does_not_own_epco_activations():
    config = SimpleNamespace(moe_megakernel_backend="mok", offload_modules=["moe_act"])
    validate_epco(config)
    config.offload_modules = ["fused_moe_op"]
    with pytest.raises(ValueError, match="TE backend"):
        validate_epco(config)


@pytest.mark.parametrize("replaced", [False, True])
def test_epco_finalizes_only_its_own_context(monkeypatch, replaced):
    group = object()
    ep = SimpleNamespace(
        is_ep_bootstrapped=lambda: True,
        get_ep_group=lambda: group,
        _BOOTSTRAP_SETTINGS={},
        ep_finalize=Mock(),
    )
    session = backend._EpContext(ep, group, 32, ep._BOOTSTRAP_SETTINGS)
    layer = Mock()
    session.layers.add(layer)
    monkeypatch.setattr(backend, "_context", session)
    if replaced:
        ep._BOOTSTRAP_SETTINGS = {}
    backend.finalize_epco()
    backend.finalize_epco()
    layer.invalidate_ep_bootstrap.assert_called_once_with()
    assert ep.ep_finalize.call_count == int(not replaced)


def test_repeated_routing_uses_original_decisions_and_accumulates_gradients():
    """The backward visits two independent checkpoints in reverse microbatch order."""
    calls = []
    draws = []
    choices = []
    weight = torch.tensor([0.5, -1.0, 2.0], requires_grad=True)
    inputs = [
        torch.tensor([[1.0, 2.0, 0.0]], requires_grad=True),
        torch.tensor([[2.0, 0.0, 1.0]], requires_grad=True),
    ]

    def route(x):
        assert routing_tape_active() and is_fine_grained_offload_suppressed()
        calls.append(in_forward_replay())

        def draw():
            draws.append(len(calls))
            return torch.tensor([[0.0, 1.0, 2.0]]) * len(draws)

        prefix = forced_router_draw(x, draw)

        def select(scores):
            choices.append(len(calls))
            return scores.topk(1, dim=1)

        values, _ = taped_topk(x * weight + prefix, select)
        return values.square().sum()

    with set_checkpoint_early_stop(False):
        first, second = [
            checkpoint(route, x, use_reentrant=False, context_fn=replay_contexts) for x in inputs
        ]
    second.backward()
    first.backward()
    assert calls == [False, False, True, True]
    assert draws == choices == [1, 2]
    torch.testing.assert_close(first + second, torch.tensor(40.0))
    torch.testing.assert_close(weight.grad, torch.tensor([0.0, 0.0, 12.0]))
    torch.testing.assert_close(inputs[0].grad, torch.tensor([[0.0, 0.0, 8.0]]))
    torch.testing.assert_close(inputs[1].grad, torch.tensor([[0.0, 0.0, 24.0]]))
    assert not (
        routing_tape_active() or in_forward_replay() or is_fine_grained_offload_suppressed()
    )


def test_incomplete_replay_does_not_leak_offload_scope():
    """A changed execution order must not affect another microbatch."""
    original, replay = replay_contexts()
    x = torch.tensor([[1.0, 2.0]])
    with original:
        taped_topk(x, lambda scores: scores.topk(1))
    with pytest.raises(RuntimeError, match="skipped"):
        with replay:
            pass
    assert not (
        routing_tape_active() or in_forward_replay() or is_fine_grained_offload_suppressed()
    )


def test_mok_schedule_reconstructed_from_reloaded_tensors():
    """A released MoK context may contain a nested MXFP8 data/scale pair."""

    @dataclass
    class Schedule:
        assignments: torch.Tensor

    @dataclass
    class Activation:
        hidden: tuple
        flags: torch.Tensor

    spec, values = _MoKCallSpec.pack(
        Schedule(torch.tensor([3, 5])), Activation((torch.ones(2), torch.zeros(1)), torch.ones(3))
    )
    plan, act = spec.unpack(tuple(value + 1 for value in values))
    assert isinstance(plan, Schedule) and isinstance(act, Activation)
    torch.testing.assert_close(plan.assignments, torch.tensor([4, 6]))
    torch.testing.assert_close(act.hidden[0], torch.full((2,), 2.0))
    torch.testing.assert_close(act.hidden[1], torch.ones(1))
    torch.testing.assert_close(act.flags, torch.full((3,), 2.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for offload events.")
@pytest.mark.parametrize("alias_first", [True, False])
def test_offload_alias_survives_either_unpack_order(alias_first):
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
        ChunkOffloadHandler,
        OffloadTensorPool,
    )

    base = torch.arange(256, device='cuda').view(16, 16)
    view = base[:, 3:7]
    group = OffloadTensorGroup("fused_moe_op")
    pool = OffloadTensorPool(device="cpu", pin_memory=True)
    handler = ChunkOffloadHandler(1, pool)
    handler.offload_groups = [group]
    group.push_tensor((1, 0), base)
    group.push_tensor((1, 1), view)
    handler.d2h_stream.wait_stream(torch.cuda.current_stream())
    handler.bulk_offload_group(group)
    tags = [(1, 1), (1, 0)] if alias_first else [(1, 0), (1, 1)]
    values = {t: handler.tensor_pop(t) for t in tags}
    torch.testing.assert_close(values[1, 0], base)
    torch.testing.assert_close(values[1, 1], view)
    assert values[1, 1].untyped_storage().data_ptr() == values[1, 0].untyped_storage().data_ptr()
    assert not group._tensors and not group._aliases


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for pinned storage.")
def test_nonempty_pinned_pool_recycles_only_released_slots():
    """Bound a rolling two-slot queue and preserve exact reader/writer ordering."""
    pool = PinnedActivationBuffer(512)
    first = pool.allocate((64,), torch.float32)
    second = pool.allocate((64,), torch.float32)
    with pytest.raises(RuntimeError, match="budget exceeded"):
        pool.allocate((1,), torch.float32)
    reader = torch.cuda.Stream()
    writer = torch.cuda.Stream()
    first.fill_(7)
    with torch.cuda.stream(reader):
        saved = first.to('cuda', non_blocking=True)
        pool.release(first, stream=reader)
    with torch.cuda.stream(writer):
        replacement = pool.allocate((64,), torch.float32, stream=writer)
        replacement.copy_(torch.full_like(saved, 3), non_blocking=True)
    writer.synchronize()
    assert first.data_ptr() == replacement.data_ptr() != second.data_ptr()
    assert torch.equal(saved.cpu(), torch.full((64,), 7.0))
    assert torch.equal(replacement, torch.full((64,), 3.0))
    with pytest.raises(ValueError, match="already released"):
        pool.release(first)
    pool.release(second)
    pool.release(replacement)
    assert pool.live_bytes == 0 and pool.high_water_bytes == 512
