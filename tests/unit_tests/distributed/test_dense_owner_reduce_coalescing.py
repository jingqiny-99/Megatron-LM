# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from contextlib import nullcontext
from types import SimpleNamespace

import torch

from megatron.core.distributed.dense_owner_grad import DenseOwnerGradients


def test_small_reduces_follow_original_owners_and_reuse_window_storage(monkeypatch):
    reducer = object.__new__(DenseOwnerGradients)
    reducer.world, reducer.rank, reducer.coalesce_window = 8, 1, 5
    reducer.small_reduce_inputs = reducer.small_reduce_calls = 0
    reducer.stream = None
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    # Bucket 2 has a large Reduce, bucket 5 uses ReduceScatter, and bucket 4
    # has no second packet for its owner. Keep all three on the direct path.
    owners = [
        [(0, 3), (1, 8)],
        [(0, 4)],
        [(2, 262145)],
        [(0, 6), (1, 9)],
        [(2, 3)],
        [(r, 2) for r in range(8)],
        [(1, 3)],
        [(1, 4)],
        [(0, 2)],
    ]
    reducer.states = []
    for shards in owners:
        offset = 0
        state = SimpleNamespace(param=torch.empty(0), spans=[], local_gradient=None)
        for owner, size in shards:
            state.spans.append((owner, offset, size))
            if owner == reducer.rank:
                state.local_gradient = torch.zeros(size)
            offset += size
        reducer.states.append(state)
    reducer.buckets = [[i] for i in range(len(owners))]
    reducer._plan_small_reduces()

    assert reducer.small_reduce_inputs == 9
    assert reducer.small_reduce_calls == 5
    assert reducer.coalescing_buffer_bytes == (3 + 4 + 6 + 8 + 9) * 4
    assert [i for i, writes in enumerate(reducer.small_writes) if writes] == [0, 1, 3, 6, 7]
    assert [[owner for owner, *_ in group] for group in reducer.small_flushes] == [
        [],
        [],
        [],
        [0, 1],
        [],
        [],
        [],
        [1],
        [],
    ]

    # Exercise both windows twice. Send tensors may alias the same arena in
    # different windows, but each owner must observe the right input and target.
    for mb in range(2):
        for i, writes in enumerate(reducer.small_writes):
            for owner, views in writes.items():
                for view in views:
                    view.fill_(100 * mb + 10 * i + owner)
            for owner, packed, targets, reduced in reducer.small_flushes[i]:
                packed.mul_(reducer.world)
                if owner == reducer.rank:
                    torch._foreach_add_(targets, reduced)
    for i in (0, 3, 6, 7):
        actual = reducer.states[i].local_gradient
        assert torch.all(actual == reducer.world * (100 + 20 * i + 2 * reducer.rank))
