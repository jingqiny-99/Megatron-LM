# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Fixed-depth GTP visit, aliasing and embedding-gradient regression tests."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.tensor_parallel import generalized_tensor_parallelism as gtp
from megatron.core.tensor_parallel.gtp_visits import VisitSchedule, active_schedule


def _params():
    group = object()
    weights = []
    cache = SimpleNamespace(_slots=[])
    for i in range(3):
        weights.append(
            SimpleNamespace(
                group=group,
                chain_id="dense",
                _debug_name=f"layer.{i}",
                _unsharded_shape_padded=(4, 4),
                dtype=torch.bfloat16,
                _need_weight_prefetch=True,
                _need_weight_prefetch_bwd=True,
                is_cuda=False,
                _ag_ticket_fwd=i,
                _ag_ticket_bwd=i,
                _ag_ticket_recompute=i,
                _recompute_prefetch_handle=None,
                _recompute_already_drained=False,
                _version=1,
                _prefetch_available=lambda: False,
                _verify_gathers=lambda: True,
            )
        )
        cache._slots.append(SimpleNamespace(key=i, buf=torch.empty(4, 4)))
    return weights, cache


def test_dense_visit_orders_and_reused_parameter():
    (a, b, c), cache = _params()
    plan = VisitSchedule()

    def run(order, capture=False):
        targets = []
        with plan.update(2, capture=capture):
            for _ in range(2):
                plan.begin_microbatch()
                plan.enter(a, "fwd", peek=True)
                for slot, weights in (("fwd", order), ("bwd", [b, c, a])):
                    for w in weights:
                        plan.enter(w, slot)
                        plan.consumed(w, slot, cache)
                        targets.append(plan.target(w, slot, cache))
                plan.end_microbatch()
        return targets

    assert run([a, b, a, c]) == [None] * 14
    with pytest.raises(RuntimeError, match="rank disagreement"):
        plan.certify("different")
    plan.certify(plan.signature)
    assert run([a, b, a, c], capture=True) == [b, a, c, None, c, a, None] * 2
    # A same-shaped neighbor may share a pooled slot and must then gather on demand.
    cache._slots[1].buf = cache._slots[0].buf
    assert run([a, b, a, c]) == [None, None, c, None, c, a, None] * 2
    with pytest.raises(RuntimeError, match="unexpected"):
        run([a, c, a, b])
    assert active_schedule() is None


@pytest.mark.parametrize("conflict", ["none", "version", "buffer"])
def test_repeated_replay_reuse_requires_the_same_live_storage(conflict):
    (a, b, _), cache = _params()
    plan = VisitSchedule()

    def run():
        with plan.update(1):
            plan.begin_microbatch()
            result = []
            for i in range(2):
                plan.enter(a, "recompute")
                reused = plan.ready_replay(a, cache)
                result.append(reused)
                if not reused:
                    plan.issued(a, "recompute", False, [cache._slots[0].buf], None)
                plan.consumed(a, "recompute", cache)
                assert plan.target(a, "recompute", cache) is None
                if i == 0:
                    if conflict == "version":
                        a._version += 1
                    if conflict == "buffer":
                        plan.issued(b, "fwd", False, [cache._slots[0].buf], None)
            plan.end_microbatch()
        return result

    assert run() == [False, False]
    plan.certify(plan.signature)
    assert run() == [False, conflict == "none"]


def test_gather_tickets_are_single_use_and_directional():
    ledger = gtp._GatherLedger()
    a, b, slot = object(), object(), object()
    ledger.record(a, "fwd", slot, prefetch=True)
    assert ledger.is_current(a, "fwd", slot)
    assert not ledger.take(a, "bwd", slot)
    ledger.record(b, "fwd", slot, prefetch=True)
    assert not ledger.take(a, "fwd", slot)
    assert ledger.take(b, "fwd", slot)
    assert not ledger.take(b, "fwd", slot)
    ledger.record(a, "recompute", slot, prefetch=True)
    ledger.clear()
    assert not ledger.take(a, "recompute", slot)


def test_embedding_reduction_does_not_round_the_cross_rank_sum(monkeypatch):
    monkeypatch.setattr(gtp, "uses_gtp_symm_pool", lambda group, collective: False)
    weight = SimpleNamespace(
        main_grad=torch.zeros(2, 2),
        group=object(),
        _unsharded_shape=(3, 2),
        _unsharded_shape_padded=(4, 2),
        pad_length=1,
        _wgrad_padded_send=None,
        _debug_name="embedding",
        _rs_uses_fp32_accumulation=lambda: False,
        _finish_inflight_reduce_scatter=lambda: None,
    )
    widen = gtp.GTPShardedParam.widen_wgrad_for_reduce_scatter
    reduced = torch.zeros_like(weight.main_grad)
    for value in (256, 1):
        gradient = torch.full((3, 2), value, dtype=torch.bfloat16)
        logical = widen(weight, gradient)
        padded = weight._wgrad_padded_send
        assert logical.data_ptr() == padded.data_ptr()
        assert logical.dtype == padded.dtype == torch.float32
        assert not padded[-1].count_nonzero()
        reduced.add_(padded[:2])
        with pytest.raises(RuntimeError, match="never reduce-scattered"):
            widen(weight, gradient)
        weight._wgrad_padded_send = None
    assert torch.equal(reduced, torch.full_like(reduced, 257))
