# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Value-only CP gathers for retained visits in a two-pass GLM decoder.

Look ahead one gather in reverse order within each retained range.
Ownership ends at the boundary of that range.
No table is keyed by a physical layer, task ID, or recurrent visit.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import NamedTuple

import torch
from torch import Tensor

from megatron.core.transformer.forward_replay import in_forward_replay, routing_tape_active

_ACTIVE = ContextVar("live_packed_kv_schedule", default=None)


class _LocalBank(NamedTuple):
    """Detached resident aliases scoped to this decoder occurrence."""

    shard: Tensor
    window: Tensor | None
    reorder: Tensor
    versions: tuple[int, ...]

    def check_versions(self):
        """Reject a mutation to any retained KV operand before it is consumed."""
        versions = tuple(
            x._version for x in (self.shard, self.window, self.reorder) if x is not None
        )
        if versions != self.versions:
            raise RuntimeError("A local KV rebuild input changed between forward and backward")


def _local_bank(shard, window, reorder, size):
    if (
        not isinstance(shard, Tensor)
        or shard.ndim != 4
        or shard.shape[1:3] != (1, 1)
        or shard.size(0) <= 0
        or shard.size(-1) <= 0
        or shard.dtype != torch.bfloat16
        or not shard.is_contiguous()
    ):
        raise ValueError("KV rebuild requires a contiguous BF16 [local_rows, 1, 1, width] shard")
    rows = shard.size(0) * size
    if (
        not isinstance(reorder, Tensor)
        or reorder.shape != (rows,)
        or reorder.dtype not in (torch.int32, torch.int64)
        or reorder.device != shard.device
    ):
        raise ValueError("KV rebuild requires the packed CP permutation for every global row")
    if window is not None and (
        window.ndim != 4
        or window.shape[1:] != shard.shape[1:]
        or window.size(0) <= 0
        or window.size(0) > rows
        or window.dtype != shard.dtype
        or window.device != shard.device
    ):
        raise ValueError("Incompatible compact R2 KV window")
    # Only these detached aliases outlive forward. The original differentiable
    # gather/reorder/concatenation stays on the fused function's input edge.
    tensors = tuple(x.detach() if x is not None else None for x in (shard, window, reorder))
    for tensor in tensors:
        if tensor is not None:
            tensor._do_not_offload = True
    return _LocalBank(*tensors, tuple(x._version for x in tensors if x is not None))


class PackedKVRebuild(NamedTuple):
    """One-use handle for the exact autograd node consuming these values."""

    schedule: _KVRebuildSchedule
    visit: int

    def rebuild_flat(self):
        """Materialize the global BF16 rows in logical order once."""
        return self.schedule.consume(self.visit)


class _KVRebuildSchedule:
    """One native CP communicator and at most one pending gather per range."""

    def __init__(self, expected_visits, cp_size, rows):
        if type(expected_visits) is not int or expected_visits < 1 or cp_size <= 1 or rows <= 0:
            raise ValueError("Expected a nonempty live decoder range with CP sharding")
        self.expected_visits, self.cp_size, self.rows = expected_visits, cp_size, rows
        self._stack = []
        self._closed = False
        self._group = self._geometry = self._stream = None
        self._scratch = self._ticket = self._work = None

    def register(self, shard, window, reorder, cp_group, label):
        """Append a live KV use to the current range's reverse-order plan."""
        if self._closed or len(self._stack) >= self.expected_visits:
            raise RuntimeError("Unexpected KV visit or registration outside the live range")
        if not torch.is_grad_enabled() or in_forward_replay() or routing_tape_active():
            raise RuntimeError("KV rebuild requires a live decoder forward")
        if label not in ("trunk", "r1", "r2") or (window is not None) != (label == "r2"):
            raise ValueError("A compact window belongs only to a second-pass KV visit")
        if cp_group is None or cp_group.size() != self.cp_size:
            raise ValueError("Expected the full active CP communicator")
        if self._group is not None and self._group is not cp_group:
            raise RuntimeError("CP communicator changed within one live range")
        bank = _local_bank(shard, window, reorder, cp_group.size())
        geometry = (tuple(shard.shape), shard.device, cp_group.rank(), label)
        if shard.size(0) != self.rows or self._geometry not in (None, geometry):
            raise RuntimeError("A KV schedule crossed a role or changed its local shape")
        # A narrow view into a full gather would keep the entire bank alive.
        if (
            shard.untyped_storage().nbytes()
            >= shard.numel() * shard.element_size() * cp_group.size()
        ):
            raise RuntimeError("KV shard aliases storage large enough to hold the global bank")
        self._group, self._geometry = cp_group, geometry
        index = len(self._stack)
        self._stack.append(bank)
        return PackedKVRebuild(self, index)

    def seal(self):
        """Verify that forward registered exactly one descriptor per live attention."""
        if self._closed or len(self._stack) != self.expected_visits:
            raise RuntimeError(
                f"Expected {self.expected_visits} live DSA calls, got {len(self._stack)}"
            )
        self._closed = True

    def _issue(self):
        if self._work is not None or self._ticket is not None:
            raise RuntimeError("Another gather owns the KV scratch buffer")
        bank = self._stack[-1]
        bank.check_versions()
        index = len(self._stack) - 1
        shard, size = bank.shard, self._group.size()
        if self._scratch is None:
            self._scratch = shard.new_empty((size * shard.size(0), *shard.shape[1:]))
        # NCCL waits for preceding reads on the caller stream before writing
        # scratch again. The stack keeps the send storage live until wait().
        self._work = torch.distributed.all_gather_into_tensor(
            self._scratch, shard, group=self._group, async_op=True
        )
        if self._work is None:
            raise RuntimeError("Native asynchronous CP gather returned no work handle")
        self._ticket = index

    def _release(self):
        self._stack.clear()
        self._scratch = self._work = self._ticket = self._group = self._stream = None

    def abort(self):
        """Drain outstanding communication and retire the remaining descriptors."""
        self._closed = True
        try:
            if self._work is not None:
                if self._stream is None:
                    self._work.wait()
                else:
                    with torch.cuda.stream(self._stream):
                        self._work.wait()
        finally:
            self._release()

    @torch.no_grad()
    def consume(self, index):
        """Rebuild one visit and discard the plan safely on failure."""
        try:
            return self._consume(index)
        except BaseException:
            self.abort()
            raise

    def _consume(self, index):
        if not self._closed or not self._stack or index != len(self._stack) - 1:
            raise RuntimeError(f"Out-of-order or repeated KV backward at visit {index}")
        bank = self._stack[-1]
        if bank.shard.is_cuda:
            stream = torch.cuda.current_stream(bank.shard.device)
            if self._stream is not None and self._stream != stream:
                raise RuntimeError("Live KV reconstruction changed compute stream")
            self._stream = stream
        if self._work is None:
            self._issue()
        if self._ticket != index:
            raise RuntimeError("KV prefetch ticket belongs to a different visit")
        bank.check_versions()
        self._work.wait()
        self._ticket = self._work = None
        prefix = self._scratch
        rows = prefix.size(0)
        extra = 0 if bank.window is None else bank.window.size(0)
        # The attention kernel may still read this output while NCCL is
        # already writing the next rank-major gather into the same scratch.
        result = prefix.new_empty((rows + extra, *prefix.shape[1:]))
        torch.index_select(prefix, 0, bank.reorder, out=result[:rows])
        if bank.window is not None:
            result[rows:].copy_(bank.window)
        self._stack.pop()
        if self._stack:
            self._issue()
        else:
            self._release()
        return result.view(-1, result.size(-1))


@contextmanager
def live_kv_range(config, expected_visits):
    """Bind forward registration only. Backward follows the captured occurrence handles."""
    mode = getattr(config, "loop_kv_rebuild_mode", "none")
    if mode == "none" or not torch.is_grad_enabled():
        yield None
        return
    if mode != "prefetch":
        raise ValueError(f"Invalid live KV rebuild mode {mode!r}")
    if _ACTIVE.get() is not None or in_forward_replay() or routing_tape_active():
        raise RuntimeError("Nested or replayed live KV range")
    schedule = _KVRebuildSchedule(
        expected_visits, config.context_parallel_size, config.max_seqlen_per_dp_cp_rank
    )
    token = _ACTIVE.set(schedule)
    try:
        yield schedule
        schedule.seal()
    except BaseException:
        schedule.abort()
        raise
    finally:
        _ACTIVE.reset(token)


def make_kv_rebuild(shard, window, reorder, cp_group, *, label):
    """Bind local inputs to one live attention visit."""
    schedule = _ACTIVE.get()
    if schedule is None:
        raise RuntimeError("A packed KV visit has no active live-range owner")
    return schedule.register(shard, window, reorder, cp_group, label)
