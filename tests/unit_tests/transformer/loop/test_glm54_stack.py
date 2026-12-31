# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Compare two visits of the tied core with independent pipeline backward calls."""

import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from megatron.core.transformer.loop.cross_loop_kv import current_cross_loop_pass
from megatron.core.transformer.loop.glm_dsa import GLMDSALoopStack, LoopResidualGate
from megatron.core.transformer.loop.live_recompute import dp_ranges
from megatron.core.transformer.loop.ring_pp import LoopRingCall, LoopRingRoundView, loop_ring_call


def test_ring_refreshes_first_microbatch_once_per_physical_chunk():
    """An optimizer step changes the MXFP8 scales even on a shared core."""

    class Chunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = nn.Identity()
            self.refreshes = 0

        def set_is_first_microbatch(self):
            self.refreshes += 1

    chunks = [Chunk() for _ in range(3)]
    for step in (1, 2):
        for lap, physical in enumerate((0, 1, 1, 2)):
            view = LoopRingRoundView(chunks[physical], None, lap, {}, {}, None)
            view.set_is_first_microbatch()
        assert [m.refreshes for m in chunks] == [step] * 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="MXFP8 requires CUDA")
def test_indexer_te_mxfp8_packed():
    """Use the actual TE quantizer and packed 128-wide indexer scales."""
    from megatron.core.quantization.indexer_quantization import quantize_indexer_mxfp8_packed_ue8m0

    x = torch.randn(32, 128, dtype=torch.bfloat16, device="cuda")
    data, scales = quantize_indexer_mxfp8_packed_ue8m0(x)
    assert data.shape == x.shape and data.dtype == torch.float8_e4m3fn
    assert scales.numel() == x.size(0) and scales.dtype == torch.int32


class _Stack(GLMDSALoopStack):
    """Use a small differentiable bank in place of sparse attention."""

    def __init__(self, replay):
        nn.Module.__init__(self)
        self.config = SimpleNamespace(
            hidden_size=8,
            params_dtype=torch.float64,
            pipeline_model_parallel_size=4,
            loop_recompute_ring_gates=replay,
            loop_recompute=replay,
            loop_ring_recompute_group_sizes=(2,) * 4,
            loop_ring_live_coda_prefix=False,
        )
        self.pg_collection = SimpleNamespace(pp=SimpleNamespace(rank=lambda: 3))
        self.loop_gates = nn.ModuleList(LoopResidualGate(self.config) for _ in range(2))
        for gate, bias in zip(self.loop_gates, (-0.033447265625, -0.01495361328125)):
            nn.init.uniform_(gate.proj.weight, -0.2, 0.2)
            nn.init.constant_(gate.proj.bias, bias)
        self.layers = nn.ModuleList([nn.Linear(8, 8, dtype=torch.float64), nn.SiLU()])
        self.call_roles = None

    def _run_range(self, x, start, end, ctx, label):
        assert (start, end) == (0, 2)
        bank = current_cross_loop_pass()
        if bank is None:
            return x * 1.5
        y = self.layers[0](x)
        if bank.is_source:
            bank.publish(self.layers[0], "latent", y)
        else:
            y = y + bank.read(self.layers[0], "latent").square()
        return self.layers[1](y)


def _reference(module, x):
    x = x * 1.5
    for visit, gate in enumerate(module.loop_gates):
        y = module.layers[0](x)
        if visit == 0:
            latent = y
        else:
            y = y + latent.square()
        norm = x * ((x * x).mean(-1, keepdim=True) + torch.finfo(x.dtype).eps).rsqrt()
        beta = (norm @ gate.proj.weight.T + gate.proj.bias).sigmoid()
        x = x + beta * (nn.functional.silu(y) - x)
    return x


@pytest.mark.parametrize("replay", [False, True])
def test_ring_two_visits(replay):
    """Check two outstanding microbatches, both gates, shared dW and cross-visit dKV."""
    torch.manual_seed(123)
    model = _Stack(replay)
    ref = copy.deepcopy(model)
    inputs = torch.randn(2, 3, 1, 8, requires_grad=True, dtype=torch.float64)
    independent = inputs.detach().clone().requires_grad_()
    expected = _reference(ref, independent)
    expected.square().sum().backward()
    gates, banks, leaves, outputs = {}, {}, {}, {}
    for lap, role in enumerate(("prelude", "core", "core")):
        model.loop_ring = SimpleNamespace(role=role, live_tail_blocks=(0,) * 4)
        for mb in range(2):
            x = inputs[mb] if lap == 0 else outputs[lap - 1, mb].detach().requires_grad_()
            leaves[lap, mb] = x
            call = LoopRingCall(False, False, False, lap, mb, banks, gates)
            with loop_ring_call(model, call):
                outputs[lap, mb] = model._pipeline_visit(x, None)
            assert model.call_roles is None and current_cross_loop_pass() is None
    assert len(gates) == 4 and not banks
    for mb in (1, 0):
        torch.testing.assert_close(outputs[2, mb], expected[mb])
        outputs[2, mb].square().sum().backward()
        assert leaves[1, mb].grad is None
        for lap in (1, 0):
            outputs[lap, mb].backward(leaves[lap + 1, mb].grad)
    assert not gates
    torch.testing.assert_close(inputs.grad, independent.grad)
    for actual, reference in zip(model.parameters(), ref.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, reference.grad)


def test_split_visits():
    """A live R2 tail cannot change R1 on the same physical layers."""
    cfg = SimpleNamespace(loop_dp_live_tail_blocks=(0, 0, 17, 0))
    assert list(dp_ranges(cfg, 1, 52, 108)) == [(52, 108, True)]
    assert list(dp_ranges(cfg, 2, 52, 108)) == [(52, 74, True), (74, 108, False)]
    with pytest.raises(ValueError, match="complete"):
        list(dp_ranges(cfg, 2, 52, 82))
