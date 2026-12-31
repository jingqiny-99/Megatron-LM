# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Two logical visits share the sparse prefix and use a joint causal softmax."""

import weakref
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.experimental_attention_variant import dsa
from megatron.core.transformer.experimental_attention_variant import dsa_kv_prefetch as kv
from megatron.core.transformer.experimental_attention_variant.dsa_loop_kv import (
    compact_source_topk,
    gather_packed_window_kv,
    packed_window_positions,
    two_bank_topk,
)
from megatron.core.transformer.loop.cross_loop_kv import CrossLoopPass
from megatron.core.transformer.loop.live_recompute import is_live, live_range


def test_two_bank_padding():
    # A sentinel-based producer may interleave -1 with valid entries.
    raw = torch.tensor([[[-1, 0], [1, -1], [2, 0], [0, 2]]])
    ends = torch.arange(1, 5)
    indices, lengths = compact_source_topk(raw, None, causal_ends=ends)
    # A length-based producer may leave arbitrary values beyond the valid prefix.
    indices = indices.masked_fill(indices == -1, 3)
    selected, total = two_bank_topk(indices, lengths, window_size=2, causal_ends=ends, bank_size=4)
    assert selected.tolist() == [[[0, 4, -1, -1], [1, 4, 5, -1], [0, 2, 5, 6], [0, 2, 6, 7]]]
    assert total.tolist() == [[2, 3, 4, 4]]


def _dense_reference(query, key1, key2, up, topk, window):
    # This indexer scores each key by token position, so its causal top-k is exactly
    # the most recent topk positions. Each bank participates in the same softmax.
    seq, _, _, dim = query.shape
    row = torch.arange(seq, device=query.device)
    distance = row[:, None] - row
    banks = [key1] if key2 is None else [key1, key2]
    supports = [(distance >= 0) & (distance < span) for span in (topk, window)[: len(banks)]]
    scores = torch.einsum("sbhd,tbd->sbht", query, torch.cat(banks)[:, :, 0]) * dim**-0.5
    scores = scores.masked_fill(~torch.cat(supports, dim=-1)[:, None, None], -torch.inf)
    latent = torch.einsum(
        "sbht,tbd->sbhd", scores.softmax(dim=-1), torch.cat(banks)[:, :, 0, : up.size(2)]
    )
    return torch.einsum("sbhd,hvd->sbhv", latent, up).flatten(2)


@pytest.mark.parametrize("fused", [False, True], ids=["torch", "cudnn_flashmla"])
@pytest.mark.parametrize("packed", ["mask", "lengths"], ids=["padded_thd", "padded_thd_lengths"])
def test_native_dsa_rounds_and_gradients(fused, packed, monkeypatch):
    if fused and (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9):
        pytest.skip("cuDNN/FlashMLA needs SM90+")
    device = "cuda" if fused else "cpu"
    dtype = torch.bfloat16 if fused else torch.float32
    seq, batch, heads, k, window = 17, 1, 2, 4, 3
    documents = [slice(0, 7), slice(7, seq)]
    real = torch.ones(seq, dtype=torch.bool, device=device)
    real[[6, 15, 16]] = False
    cu = torch.tensor([0, 6, 14], device=device, dtype=torch.int32)
    padded = torch.tensor([0, 7, 17], device=device, dtype=torch.int32)
    packed_params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=padded,
        cu_seqlens_kv_padded=padded,
        max_seqlen_q=10,
        max_seqlen_kv=10,
    )
    if packed == "mask":
        packed_params.real_token_mask_q = real
    rank, rope = (512, 64) if fused else (4, 2)
    torch.manual_seed(444)
    config = SimpleNamespace(
        num_layers=1,
        mtp_num_layers=0,
        dsa_indexer_topk=k,
        dsa_indexer_topk_freq=1,
        dsa_indexer_skip_topk_offset=0,
        loop_reuse_sparse_kv=True,
        loop_sparse_kv_window_size=window,
        kv_lora_rank=rank,
        qk_pos_emb_head_dim=rope,
        sequence_parallel=False,
        attention_backend="unfused",
        dsa_indexer_loss_coeff=0,
        dsa_indexer_use_sparse_loss=True,
        dsa_indexer_scoring_relu=True,
        dsa_indexer_reuse_checkpoint_topk=False,
        calculate_per_token_loss=False,
        dsa_kernel_backend="cudnn" if fused else "none",
    )
    calls = []

    class PositionIndexer(torch.nn.Module):
        _kpool_gate_score = None

        def forward_before_topk(self, x, qr, packed):
            calls.append("indexer")
            keys = torch.arange(seq, device=device).float()[:, None, None].expand(-1, batch, 1)
            q = torch.ones(seq, batch, 1, 1, device=device)
            return q, keys, q[..., 0]

    monkeypatch.setattr(dsa, "build_module", lambda *args, **kwargs: PositionIndexer())
    module = dsa.DSAttention(
        config,
        dsa.DSAttentionSubmodules(indexer=None),
        1,
        AttnMaskType.causal,
        "self",
        softmax_scale=(rank + rope) ** -0.5,
        pg_collection=SimpleNamespace(),
    )

    def tensor(*shape):
        return torch.randn(*shape, device=device, dtype=dtype, requires_grad=True)

    q1, q2 = (tensor(seq, batch, heads, rank + rope) for _ in range(2))
    key1, key2 = (tensor(seq, batch, 1, rank + rope) for _ in range(2))
    up = tensor(heads, 4, rank)
    x = torch.zeros(seq, batch, 2, device=device)

    def run(query, key):
        return module(
            query,
            key,
            None,
            None,
            x,
            x,
            attn_mask_type=AttnMaskType.causal,
            up_v_weight=up,
            packed_seq_params=packed_params,
        )

    bank = {}
    source = CrossLoopPass(0, bank)
    with source.activate():
        out1 = run(q1, key1)
    source.finish_source()
    assert calls == ["indexer"]

    # Turn on the indexer loss here: the consumer must neither score keys nor attach a loss.
    config.dsa_indexer_loss_coeff = 0.01
    if fused:
        config.attention_backend = "auto"
        # A silently declined external kernel would make this an unfused test.
        monkeypatch.setattr(
            dsa, "_unfused_absorbed_dsa_fn", lambda *a, **kw: pytest.fail("fallback")
        )
    with CrossLoopPass(1, bank).activate():
        out2 = run(q2, key2)
    assert calls == ["indexer"]

    inputs = (q1, key1, q2, key2, up)
    r_q1, r_k1, r_q2, r_k2, r_up = refs = [t.detach().float().requires_grad_() for t in inputs]
    ref1 = torch.cat([_dense_reference(r_q1[t], r_k1[t], None, r_up, k, window) for t in documents])
    ref2 = torch.cat(
        [_dense_reference(r_q2[t], r_k1[t], r_k2[t], r_up, k, window) for t in documents]
    )
    ref2 = ref2.masked_fill(~real[:, None, None], 0)
    gradients = tuple(torch.randn_like(t) * real[:, None, None] for t in (out1, out2))
    actual = torch.autograd.grad((out1, out2), inputs, gradients)
    expected = torch.autograd.grad((ref1, ref2), refs, tuple(g.float() for g in gradients))
    for observed, desired in zip((out1, out2, *actual), (ref1, ref2, *expected)):
        if fused:
            # BF16 projection and sparse attention round independently in the production path.
            assert (observed.float() - desired).norm() <= 0.03 * desired.norm()
        else:
            torch.testing.assert_close(observed, desired, atol=2e-5, rtol=2e-5)


def test_compact_support_respects_source_views_masks_boundaries_and_visit_lifetime():
    from megatron.core.transformer.experimental_attention_variant.dsa_loop_kv import (
        compact_loop_source_topk,
    )

    raw = torch.tensor([[[0, -1], [0, 1]]], dtype=torch.int32)
    counts = torch.tensor([[1, 2]], dtype=torch.int32)
    ends = torch.tensor([1, 2])
    starts = torch.zeros_like(ends)
    valid = torch.tensor([[True, False]])
    source = CrossLoopPass(0, {})

    def compact(src=source, indices=raw, lengths=counts, begin=starts, end=ends, mask=valid):
        return compact_loop_source_topk(
            src, indices, lengths, causal_starts=begin, causal_ends=end, valid_rows=mask
        )

    first = compact()
    second = compact(indices=raw.view_as(raw))
    assert all(x is y for x, y in zip(first, second))
    assert first[0].tolist() == [[[0, -1], [-1, -1]]]

    for changed in (
        dict(indices=raw.clone()),
        dict(lengths=counts.clone()),
        dict(begin=starts.clone()),
        dict(end=ends.clone()),
        dict(mask=valid.clone()),
        dict(src=CrossLoopPass(0, {})),
    ):
        current = compact()
        new = compact(**changed)
        assert all(x is not y for x, y in zip(current, new))

    before = compact()
    valid[0, 1] = True
    mutated = compact()
    assert mutated[0] is not before[0]
    assert mutated[0].tolist() == raw.tolist()
    source.finish_source()
    replay = compact()
    assert all(x is not y for x, y in zip(mutated, replay))


def test_local_kv_matches_reverse_visits_and_does_not_alias(monkeypatch):
    # CP2 simulation. Do not populate the output until wait(), which verifies
    # that the caller does not consume rank-major storage before completion.
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    cfg = SimpleNamespace(
        loop_kv_rebuild_mode="prefetch", context_parallel_size=2, max_seqlen_per_dp_cp_rank=4
    )
    history = []

    def gather(dst, src, **kw):
        assert kw == {"group": group, "async_op": True}
        value = int(src[0, 0, 0, 0])
        history.append(("issue", value))

        def wait():
            history.append(("wait", value))
            dst.copy_(torch.cat([src, src + 10], dim=0))

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    keys = []
    index = torch.tensor([0, 1, 4, 5, 6, 7, 2, 3])
    for mb in (0, 1):
        stack = []
        with live_range(cfg, 3):
            for j in range(3):
                x = torch.full((4, 1, 1, 8), 3 * mb + j, dtype=torch.bfloat16, requires_grad=True)
                tail = x.detach()[: j + 1].clone() + 20
                token = kv.make_kv_rebuild(x, tail, index, group, label="r2")
                ref = torch.cat([torch.cat([x.detach(), x.detach() + 10])[index], tail]).view(-1, 8)
                stack.append((token, ref))
        keys.append(stack)
    for mb in (1, 0):
        restored = []
        for j, (token, ref) in enumerate(reversed(keys[mb])):
            item = token.rebuild_flat()
            assert not item.requires_grad
            if j < 2:
                assert history[-1] == ("issue", mb * 3 + 1 - j)
            restored.append((item, ref))
        for actual, ref in restored:
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
        with pytest.raises(RuntimeError, match="repeated"):
            keys[mb][0][0].rebuild_flat()
    assert history == [(op, i) for i in reversed(range(6)) for op in ("issue", "wait")]


def test_shard_lifetime_and_versions():
    group = SimpleNamespace(size=lambda: 2, rank=lambda: 0)
    cfg = SimpleNamespace(
        loop_kv_rebuild_mode="prefetch", context_parallel_size=2, max_seqlen_per_dp_cp_rank=4
    )
    all_rows = torch.zeros(8, 1, 1, 8, dtype=torch.bfloat16)
    order = torch.arange(8)
    with pytest.raises(RuntimeError, match="aliases"):
        with live_range(cfg, 1):
            kv.make_kv_rebuild(all_rows[:4], None, order, group, label="r1")
    local = all_rows[:4].clone()
    with live_range(cfg, 1):
        handle = kv.make_kv_rebuild(local, None, order, group, label="r1")
    local.add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        handle.rebuild_flat()
    assert not is_live()


def test_split_mtp_static_geometry_does_not_keep_activations():
    slot = PackedSeqParams(qkv_format="thd")
    slot.cp_partition_route = object()
    geometry = {"zigzag": slot, "contiguous": None}
    parent = dsa.get_dsa_index_sharing_payload(slot, None, None)
    parent.topk_by_layer[12] = torch.tensor([4, 3])
    live, layouts = dsa.split_mtp_forward_params(slot, geometry)
    assert live is layouts["zigzag"] and live is not slot
    assert layouts["contiguous"] is None and geometry["zigzag"] is slot
    assert live.cp_partition_route is slot.cp_partition_route
    sentinel = object()
    getattr(live, dsa.dsa_layout.PACKED_CP_LAYOUT_MEMO_ATTR)["route"] = sentinel
    shared = dsa.get_dsa_mtp_sharing_payload(live, None, None, create=True)
    shared.latent_kv_by_layer[79] = torch.ones(8)
    old = weakref.ref(shared.latent_kv_by_layer[79])
    state = dsa.get_dsa_index_sharing_payload(live, None, None)
    assert state.topk_by_layer[12] is parent.topk_by_layer[12]
    state.topk_by_layer[79] = torch.tensor([1, 2])
    assert 79 not in parent.topk_by_layer
    second, _ = dsa.split_mtp_forward_params(slot, None)
    assert getattr(second, dsa.dsa_layout.PACKED_CP_LAYOUT_MEMO_ATTR)["route"] is sentinel
    assert dsa.get_dsa_mtp_sharing_payload(second, None, None) is None
    assert dsa.get_dsa_mtp_sharing_payload(slot, None, None) is None
    del live, layouts, shared, state
    assert old() is None


def test_split_mtp_checkpoint_reads_its_own_forward():
    slot = PackedSeqParams(qkv_format="thd")

    def run(x, selected):
        params, _ = dsa.split_mtp_forward_params(slot, None)
        payload = dsa.get_dsa_mtp_sharing_payload(params, None, None, create=True)
        payload.topk_by_layer[79] = torch.tensor(selected)

        def checkpointed(y):
            current = dsa.get_dsa_mtp_sharing_payload(params, None, None)
            return y.index_select(0, current.topk_by_layer[79]).square().sum()

        return checkpoint(checkpointed, x, use_reentrant=True)

    x = torch.arange(1.0, 6.0, requires_grad=True)
    a = run(x, [1, 3])
    b = run(x, [2, 4])
    b.backward()
    torch.testing.assert_close(x.grad, torch.tensor([0.0, 0.0, 6.0, 0.0, 10.0]))
    a.backward()
    torch.testing.assert_close(x.grad, torch.tensor([0.0, 4.0, 6.0, 8.0, 10.0]))


def test_packed_zigzag_rebuild_and_dkv():
    """Exercise the real CP collectives with a halo and a short fallback document."""
    from tests.unit_tests.test_utilities import Utils

    if not torch.cuda.is_available() or Utils.world_size < 2:
        pytest.skip("run under torchrun with at least two GPUs")
    Utils.initialize_distributed()
    _check_packed_zigzag(torch.distributed.group.WORLD, torch.device("cuda"))


def _check_packed_zigzag(group, device):
    size, rank = group.size(), group.rank()
    offsets = (0, size * 8, size * 8, size * 10)
    rows, window = offsets[-1], 3

    def owner_positions(r):
        parts = []
        for start, end in zip(offsets, offsets[1:]):
            if start != end:
                chunks = torch.arange(start, end, device=device).chunk(2 * size)
                parts.extend([chunks[r], chunks[-r - 1]])
        return torch.cat(parts)

    order = torch.cat([owner_positions(r) for r in range(size)]).argsort()
    pos = owner_positions(rank)
    local = pos.remainder(13).bfloat16().view(-1, 1, 1, 1)
    source = local.clone().requires_grad_()
    current = (local + 32).requires_grad_()
    prefix = gather_from_sequence_parallel_region(source, group=group).index_select(0, order)
    tail = gather_packed_window_kv(current, offsets, window, group)
    positions, ends = packed_window_positions(offsets, size, rank, window, device)
    bank = torch.cat([prefix, tail])
    cfg = SimpleNamespace(
        loop_kv_rebuild_mode="prefetch",
        context_parallel_size=size,
        max_seqlen_per_dp_cp_rank=pos.numel(),
    )
    with live_range(cfg, 1):
        handle = kv.make_kv_rebuild(source, tail, order, group, label="r2")
    rebuilt = handle.rebuild_flat()
    assert not rebuilt.requires_grad
    torch.testing.assert_close(rebuilt, bank.flatten(1), atol=0, rtol=0)

    # The first bank contributes one key per row. Every current-bank token
    # contributes to min(window, rows left in its own document) global queries.
    start = torch.where(pos < offsets[1], 0, offsets[1])
    end = torch.where(pos < offsets[1], offsets[1], rows)
    length = (pos + 1 - start).clamp_max(window)
    ids, _ = two_bank_topk(
        pos[None, :, None].int(),
        torch.ones_like(pos[None], dtype=torch.int32),
        window,
        causal_ends=ends,
        causal_starts=ends - length,
        bank_size=rows,
    )
    selected = ids[ids >= 0].long()
    loss = bank[selected].float().sum()
    dsource, dcurrent = torch.autograd.grad(loss, (source, current))
    torch.testing.assert_close(dsource, torch.ones_like(source))
    torch.testing.assert_close(dcurrent.flatten(), (end - pos).clamp_max(window).bfloat16())
    reference = positions.remainder(13)
    reference[rows:] += 32
    torch.testing.assert_close(rebuilt.flatten(), reference.bfloat16())
    expected = torch.cat(
        [
            torch.cat([pos[i : i + 1], torch.arange(max(s, p - window + 1), p + 1, device=device)])
            for i, (p, s) in enumerate(zip(pos.tolist(), start.tolist()))
        ]
    )
    torch.testing.assert_close(positions[selected], expected)


def test_private_value_grad_and_rebuilt_kv(monkeypatch):
    """Exercise fused autograd with CPU stand-ins for the two vendor kernels."""
    from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels as ops

    lengths = torch.tensor([[1, 0, 1]], dtype=torch.int32)
    indices = torch.tensor([[[0], [-1], [2]]], dtype=torch.int32)
    q = torch.arange(24).float().reshape(3, 1, 2, 4).requires_grad_()
    k = torch.arange(12).float().reshape(3, 1, 4).requires_grad_()
    w = torch.arange(16).float().reshape(2, 2, 4).requires_grad_()
    calls = []

    def forward(query, key, *args, **kwargs):
        result = query * key[:, None]
        result[1] = 0
        return result, torch.zeros(3, 2)

    def backward(query, key, out, dout, lse, sink, ids, *, softmax_scale, topk_length):
        assert torch.all(dout[1] == 0)
        assert torch.isposinf(lse[1]).all()
        assert torch.all(topk_length == 1) and ids[1, 0] == 0
        dq = dout * key[:, None]
        dq[1] = torch.nan
        return {"dq": dq, "dkv": (dout * query).sum(dim=1)}

    def rebuild():
        calls.append(1)
        assert not torch.is_grad_enabled()
        return k.detach().flatten(1).clone()

    monkeypatch.setattr(ops, "_dsa_fwd_flash_mla", forward)
    backend = SimpleNamespace(sparse_attention_backward_wrapper=backward)
    monkeypatch.setattr(ops, "_cudnn_dsa", backend)
    output, lse = ops.FusedSparseAttentionFunc.apply(
        q, k, indices, 1.0, 4, lengths, False, False, True, w, SimpleNamespace(rebuild_flat=rebuild)
    )
    assert all(t.data_ptr() != k.data_ptr() for t in output.grad_fn.saved_tensors)
    dy = torch.ones_like(output)
    actual = torch.autograd.grad(output, (q, k, w), dy)
    assert calls == [1] and torch.all(dy == 1) and torch.all(lse == 0)
    expected_out = torch.einsum("sbhd,hvd->sbhv", q * k.unsqueeze(2), w)
    expected_out = expected_out * lengths.T[:, :, None, None]
    torch.testing.assert_close(output, expected_out)
    expected = torch.autograd.grad(expected_out, (q, k, w), dy)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b)


def test_checkpointed_indexer_target_and_gradient(monkeypatch):
    """Non-reentrant replay reuses the teacher. Backward may overwrite its score inputs."""
    from megatron.core.transformer.experimental_attention_variant import dsa_cudnn_kernels as ops

    width = 128
    q = torch.ones(2, 1, 1, 1, requires_grad=True)
    k = torch.linspace(0, 1, width).reshape(width, 1, 1).requires_grad_()
    w = torch.full((2, 1, 1), 0.75, requires_grad=True)
    teacher = torch.arange(1, width + 1).float()
    raw = q.flatten()[:, None] * w.flatten()[:, None] * k.flatten()
    ids = torch.arange(width, dtype=torch.int32).expand(1, 2, -1)
    lengths = torch.full((1, 2), width, dtype=torch.int32)
    valid = torch.tensor([[True, False]])
    calls = []
    holder = dsa.dsa_kernels.CheckpointIndexerLoss()

    def target(*args, **kwargs):
        calls.append("target")
        return teacher.expand(1, 2, -1).clone()

    def grad(query, weights, key, target, pred, ids, *, loss_coeff, grad_loss, **kwargs):
        calls.append("backward")
        assert torch.all(ids[0, 1] == -1)
        ds = (pred - target) * grad_loss * loss_coeff / 2
        target.zero_()
        pred.zero_()
        dq = (ds @ key).unsqueeze(-1) * weights.unsqueeze(-1)
        dw = (ds @ key) * query[..., 0]
        dk = ds.transpose(1, 2) @ (query[..., 0] * weights).sum(-1, keepdim=True)
        return dq, dw, dk

    def run(query, key, weights):
        return ops.SparseIndexerLossFromTopKFunc.apply(
            query,
            key,
            weights,
            q.detach(),
            k.detach(),
            ids,
            lengths,
            raw.detach()[None],
            1.0,
            0.2,
            False,
            1,
            valid,
            None,
            False,
            torch.zeros(2, 1),
            holder,
        )

    monkeypatch.setattr(ops, "_cudnn_dsa", SimpleNamespace())
    monkeypatch.setattr(ops, "_compute_attn_target", target)
    monkeypatch.setattr(ops, "_run_sparse_indexer_backward", grad)
    actual = checkpoint(run, q, k, w, use_reentrant=False)
    assert calls == ["target"]
    grads = torch.autograd.grad(3 * actual, (q, k, w))
    assert calls == ["target", "backward"]
    normalized = teacher / teacher.sum()
    torch.testing.assert_close(holder.target[0, 0], normalized)
    expected = 0.2 * torch.nn.functional.kl_div(raw[0].log_softmax(-1), normalized, reduction="sum")
    torch.testing.assert_close(actual, expected)
    for a, b in zip(grads, torch.autograd.grad(3 * expected, (q, k, w))):
        torch.testing.assert_close(a, b)
