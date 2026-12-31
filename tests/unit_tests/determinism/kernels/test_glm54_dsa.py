# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""GLM fixed-loop projection gradients and sparse attention row clearing."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.fusions.fused_mla_yarn_rope_apply import HAVE_TRITON, fused_mla_rope_concat
from megatron.core.transformer.experimental_attention_variant import dsa, dsa_masking
from megatron.core.transformer.experimental_attention_variant.direct_query_rope import (
    fused_mla_project_query_rope,
)
from megatron.core.transformer.experimental_attention_variant.head_batched_matmul import (
    head_batched_matmul,
)
from tests.unit_tests.determinism.kernels.harness import (
    assert_replays_bit_exact,
    bytes_equal,
    seeded,
)


def test_pending_first_indexer_call_accumulates_both_gradients():
    # The first invocation is the last one to backpropagate. Its original
    # overwrite flag must not destroy dW from a later visit to this parameter.
    x = torch.arange(8).float().view(2, 4).requires_grad_()
    weight = torch.arange(12).float().view(3, 4).requires_grad_()
    outputs = []
    for _ in range(2):
        weight.main_grad = torch.zeros_like(weight)
        linear = SimpleNamespace(is_first_microbatch=True, fuse_wgrad_accumulation=True)
        indexer = SimpleNamespace(_weights_proj_te_gemm_supported=False)
        first = dsa._DSAWeightsProjection.apply(x, weight, linear, indexer)
        second = dsa._DSAWeightsProjection.apply(2 * x, weight, linear, indexer)
        second.sum().backward()
        first.sum().backward()
        outputs.append(weight.main_grad)
        torch.testing.assert_close(weight.main_grad, (3 * x.sum(0)).expand_as(weight))
    assert bytes_equal(*outputs)


requires_triton = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAVE_TRITON), reason="requires CUDA and Triton"
)


@requires_triton
@pytest.mark.parametrize("width", [512, 576])
def test_clear_empty_rows_matches_mask(width):
    seeded()
    x = torch.randn(17, 64, width, device="cuda", dtype=torch.bfloat16)
    lengths = torch.arange(17, device=x.device, dtype=torch.int32) % 5
    x[lengths == 0] = torch.nan
    expected = x.masked_fill((lengths == 0)[:, None, None], 0)
    for _ in range(3):
        scratch = x.clone()
        dsa_masking.clear_empty_attention_rows_(scratch, lengths)
        assert bytes_equal(scratch, expected)


@requires_triton
@pytest.mark.parametrize("cp_rank", [0, 1])
def test_packed_direct_projection_and_gradients(cp_rank):
    seeded()
    # Two nonempty docs, a repeated offset and the physical, strided K-weight view.
    cu = torch.tensor([0, 256, 256, 384], device="cuda", dtype=torch.int32)
    q = torch.randn(192, 12, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    combined = torch.randn(12, 448, 512, device=q.device, dtype=q.dtype, requires_grad=True)
    angle = torch.randn(256, 1, 1, 64, device=q.device)
    cos, sin = angle.cos().to(q.dtype), angle.sin().to(q.dtype)
    args = (cos, sin, cu, cp_rank, 2)

    def direct(query, kv):
        return fused_mla_project_query_rope(query, kv[:, :192], *args)

    inputs = (q, combined)
    result = direct(*inputs)
    reference = fused_mla_rope_concat(
        head_batched_matmul(q[..., :192], combined[:, :192]), q[..., 192:], *args
    )
    assert bytes_equal(result, reference)
    dy = torch.randn_like(result)
    actual = torch.autograd.grad(result, inputs, dy)
    expected = torch.autograd.grad(reference, inputs, dy)
    for x, y in zip(actual, expected):
        assert bytes_equal(x, y)
    assert_replays_bit_exact(direct, inputs, replays=3, what="direct THD query and dQ")
