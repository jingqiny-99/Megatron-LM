# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Opt-in dense GTP lookahead for a fixed, repeated execution schedule.

Record actual materializations in execution order. A plan
covers one serial forward/backward update. Each microbatch has independent
cursors per communicator, logical chain and direction. The backward engine
can execute Python on a worker thread, so the owner is process-local and
nested execution is rejected. Full-iteration CUDA replay uses only captured
collectives, buffers and events.
"""

import hashlib
import json
from collections import defaultdict
from contextlib import contextmanager

_ACTIVE = None
_TICKET = {"fwd": "_ag_ticket_fwd", "bwd": "_ag_ticket_bwd", "recompute": "_ag_ticket_recompute"}


def _check(ok, reason):
    if not ok:
        raise RuntimeError("GTP visit schedule: " + reason)


def active_schedule():
    """Return the PP1 schedule while executing a training update, or None."""
    return _ACTIVE


def current(weight):
    """Routed experts retain their block-granular materialization protocol."""
    if _ACTIVE is None or weight.is_routed_expert:
        return None
    from . import generalized_tensor_parallelism as gtp

    _check(gtp.GTP_CONFIG.weight_prefetch, "weight prefetch disabled")
    return _ACTIVE


def has_replay(weight):
    """Whether the weight has a pending or already drained replay gather."""
    return weight._recompute_prefetch_handle is not None or weight._recompute_already_drained


def _available(weight, slot):
    return has_replay(weight) if slot == "recompute" else weight._prefetch_available()


def _identity(w):
    return (
        w._debug_name,
        tuple(w._unsharded_shape_padded),
        str(w.dtype),
        bool(w._need_weight_prefetch),
        bool(w._need_weight_prefetch_bwd),
    )


def _allowed(w, slot):
    return w._need_weight_prefetch and (slot != "bwd" or w._need_weight_prefetch_bwd)


def _key(w, slot):
    return id(w.group), w.chain_id, slot


class VisitSchedule:
    """One discovery update followed by independently checked warmups and capture.

    Use only for fixed schedules. The caller agrees on the discovery digest
    across participating ranks before enabling speculative collectives.
    A changed sequence is fatal. Never retry an unexpected collective order
    locally. Disable this feature for data-dependent execution.
    """

    def __init__(self):
        self.plans = {}
        self.signature = None
        self.certified = False
        self.failed = False
        self.identities = {}
        self.groups = {}

    def certify(self, agreed_signature):
        """Enable speculative gathers after the peers agree on the recorded order."""
        _check(
            self.signature is not None and agreed_signature == self.signature, "rank disagreement"
        )
        self.certified = True

    @contextmanager
    def update(self, n_microbatches, capture=False):
        """Own the dense gather plan for a serial training update."""
        global _ACTIVE
        _check(_ACTIVE is None and not self.failed, "nested update or invalid schedule")
        _check(n_microbatches > 0, "empty update")
        self.discover = self.signature is None
        _check(not capture or not self.discover, "capture before discovery")
        _check(self.discover or self.certified, "uncertified rank order")
        self.mb = 0
        self.collecting = False
        self.actions = []
        self.pending = {}
        self.n_microbatches = n_microbatches
        _ACTIVE = self
        try:
            yield self
            _check(
                not self.collecting and self.mb == n_microbatches, "incomplete microbatch sequence"
            )
            _check(self.actions, "no GTP accesses observed")
            digest = hashlib.sha256(
                json.dumps(self.actions, separators=(",", ":")).encode()
            ).hexdigest()
            if self.discover:
                self.signature = digest
            else:
                _check(self.signature == digest, "warmup order changed")
        except BaseException:
            self.failed = True
            raise
        finally:
            _ACTIVE = None

    def begin_microbatch(self):
        """Start independent chain cursors and storage tracking for one microbatch."""
        _check(not self.collecting and self.mb < self.n_microbatches, "interleaved microbatch")
        self.mb += 1
        self.collecting = True
        self.cursors = defaultdict(int)
        self.consumers = defaultdict(list)
        self.storage = {}
        self.streams = {}
        self.ready = {}
        self.peeks = {}
        self.live = {}
        self.action_index = 0
        self.plan = self.plans.get(self.mb)
        self.history = []
        _check(self.discover or self.plan is not None, "new microbatch")

    def end_microbatch(self):
        """Reject partial or unconsumed operations before the next forward."""
        _check(self.collecting, "no active microbatch")
        _check(not self.ready, "incomplete consume at microbatch boundary")
        _check(not self.pending and not self.peeks, "unconsumed gather or peek at boundary")
        _check(not self.live, "missing prefetch decision at boundary")
        if self.discover:
            self.plans[self.mb] = (self.history, dict(self.consumers))
        else:
            _check(self.action_index == len(self.plan[0]), "missing actions in microbatch")
        self.pending.clear()
        self.collecting = False

    def _action(self, w, slot, kind):
        _check(self.collecting and slot in _TICKET, "access outside microbatch")
        key = _key(w, slot)
        entry = (id(w), key, kind, _identity(w))
        if self.discover:
            self.history.append(entry)
            if kind == "consume":
                self.consumers[key].append(w)
        else:
            ref = self.plan[0]
            _check(
                self.action_index < len(ref) and ref[self.action_index] == entry,
                f"unexpected {kind} {slot} {w._debug_name} in "
                f"microbatch {self.mb} at {self.action_index}",
            )
        self.action_index += 1
        # IDs serialize alias structure without comparing process-local addresses.
        index = self.identities.setdefault(id(w), len(self.identities))
        group = self.groups.setdefault(id(w.group), len(self.groups))
        self.actions.append((self.mb, kind, group, w.chain_id, slot, index, _identity(w)))
        return key

    def enter(self, w, slot, peek=False):
        """Validate a peek or consumption against the expected slot and chain."""
        key = self._action(w, slot, "peek" if peek else "consume")
        import torch

        stream = torch.cuda.current_stream().cuda_stream if w.is_cuda else None
        _check(self.streams.setdefault(key, stream) == stream, "compute stream changed")
        had = _available(w, slot)
        ticket = self.pending.get(key)
        current = ticket is not None and ticket[0] is w and ticket[1] == w._version
        _check((ticket is not None) == had and (not had or current), "foreign or modified ticket")
        _check(self.peeks.get(key, w) is w, "peek does not match the next consumer")
        if had:
            _check(w._prefetched_buffers_current(slot, consume=False), "stale gather buffer")
        _check(key not in self.ready, "interleaved consumes in one scheduling domain")
        if peek:
            self.peeks[key] = w
        else:
            self.cursors[key] += 1
            self.ready[key] = had

    def ready_replay(self, w, cache):
        """Check whether the current replay value is already materialized."""
        if has_replay(w):
            return True
        if self.discover or w._ag_ticket_recompute is None:
            return False
        key = _key(w, "recompute")
        if self.cursors[key] < 2 or self.plan[1][key][self.cursors[key] - 2] is not w:
            return False
        value = cache._slots[w._ag_ticket_recompute].buf
        if value is None or self.storage.get(id(value)) != (id(w), "recompute", w._version):
            return False
        # A synchronous fill has no associated producer event. The native
        # consumer also calls event.wait(), which would otherwise join a
        # stale event, so use an explicit, read-only cache view instead.
        return True

    def consumed(self, w, slot, cache):
        """Retire the ticket and record the current weight as an active reader."""
        key = _key(w, slot)
        had = self.ready.pop(key)
        if not had and slot == "recompute":
            ticket = w._ag_ticket_recompute
            value = cache._slots[ticket].buf
            current = self.storage.get(id(value)) == (id(w), slot, w._version)
            _check(current, "stale recompute value")
        if had and not w._verify_gathers():
            _check(w._prefetched_buffers_current(slot, consume=True), "ticket retired twice")
        if had:
            self.pending.pop(key, None)
        self.peeks.pop(key, None)
        self.live[key] = w

    def issued(self, w, slot, asynchronous, buffers, ledger):
        """Track a demand gather or a single in-flight asynchronous prefetch."""
        key = _key(w, slot)
        self.storage[id(buffers[0])] = (id(w), slot, w._version)
        if not w._verify_gathers():
            ledger.record(w, slot, buffers[0], prefetch=asynchronous)
        if asynchronous:
            _check(key not in self.pending, "second outstanding gather")
            self.pending[key] = (w, w._version)

    def target(self, w, slot, cache):
        """Resolve lookahead from the next actual use in this phase and microbatch."""
        key = self._action(w, slot, "submit")
        _check(self.live.pop(key, None) is w, "submit missing its consume")
        if self.discover:
            return None
        order = self.plan[1][key]
        pos = self.cursors[key]
        if pos == len(order):
            return None
        target = order[pos]
        if not _allowed(target, slot):
            return None
        _check(_key(target, slot) == key, "prefetch crosses a scheduling domain")
        _check(not _available(target, slot), "reuse of an in-flight prefetch")
        # A released cache ticket still points to its reusable storage. A
        # repeated parameter or a different same-key neighbor can alias
        # the current reader. Leave such transitions on demand.
        old = getattr(w, _TICKET[slot])
        new = getattr(target, _TICKET[slot])
        _check(old is not None and new is not None, "uninitialized ticket")
        a, b = cache._slots[old], cache._slots[new]
        if target is w or a.key == b.key or (a.buf is not None and a.buf is b.buf):
            return None
        return target
