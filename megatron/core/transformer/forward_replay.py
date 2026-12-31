# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Keep a checkpoint's expert choices and suppress duplicate forward statistics."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch

_REPLAY = ContextVar("forward_replay", default=False)
_ROUTING_TAPE = ContextVar("routing_tape", default=None)


@dataclass
class RoutingTape:
    """One ordered set of router decisions per non-reentrant checkpoint."""

    forced_logits: list[torch.Tensor] = field(default_factory=list)
    indices: list[torch.Tensor] = field(default_factory=list)
    forced_cursor: int = 0
    cursor: int = 0


@contextmanager
def forward_replay():
    """Ignore recomputed forwards when counting tokens and reporting losses."""
    token = _REPLAY.set(True)
    try:
        yield
    finally:
        _REPLAY.reset(token)


def in_forward_replay():
    """Check whether the current forward is rebuilding saved tensors."""
    return _REPLAY.get()


@contextmanager
def record_routing(tape):
    """Capture decisions on the original forward."""
    tape.forced_logits.clear()
    tape.indices.clear()
    token = _ROUTING_TAPE.set((tape, False))
    try:
        yield
    finally:
        _ROUTING_TAPE.reset(token)


@contextmanager
def replay_routing(tape):
    """Restore routing decisions and reject an incomplete replay."""
    tape.cursor = tape.forced_cursor = 0
    token = _ROUTING_TAPE.set((tape, True))
    try:
        yield
    finally:
        _ROUTING_TAPE.reset(token)
    if tape.cursor != len(tape.indices) or tape.forced_cursor != len(tape.forced_logits):
        raise RuntimeError("Checkpoint replay skipped a router or a forced balancing draw")


def replay_contexts():
    """Give torch checkpoint a private tape and one saved-tensor hook owner per pass."""
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
        suppress_fine_grained_offload,
    )
    from megatron.core.tensor_observation import suspend_tensor_observations

    tape = RoutingTape()

    @contextmanager
    def original():
        with record_routing(tape), suppress_fine_grained_offload():
            yield

    @contextmanager
    def replay():
        with (
            forward_replay(),
            suspend_tensor_observations(),
            replay_routing(tape),
            suppress_fine_grained_offload(),
        ):
            yield

    return original(), replay()


def routing_tape_active():
    """Return whether a checkpoint owns the current router pass."""
    return _ROUTING_TAPE.get() is not None


def forced_router_draw(logits, draw):
    """Do not advance the expert-parallel RNG a second time during replay."""
    active = _ROUTING_TAPE.get()
    if active is None:
        return draw()
    tape, replay = active
    if not replay:
        result = draw()
        tape.forced_logits.append(result.detach())
        return result
    if tape.forced_cursor >= len(tape.forced_logits):
        raise RuntimeError("Checkpoint replay requested an extra forced balancing draw")
    result = tape.forced_logits[tape.forced_cursor]
    tape.forced_cursor += 1
    if (
        result.shape != logits.shape
        or result.device != logits.device
        or result.dtype != logits.dtype
    ):
        raise RuntimeError("Forced balancing logits changed geometry during replay")
    return result


def taped_topk(scores, compute):
    """Select once, then gather from the graph-connected scores on both passes."""
    current = _ROUTING_TAPE.get()
    if current is None:
        return compute(scores)
    tape, replay = current
    if not replay:
        _, indices = compute(scores.detach())
        tape.indices.append(indices)
    else:
        if tape.cursor >= len(tape.indices):
            raise RuntimeError("Checkpoint replay made an extra routing decision")
        indices = tape.indices[tape.cursor]
        tape.cursor += 1
        if indices.shape[0] != scores.shape[0] or indices.device != scores.device:
            raise RuntimeError("Router inputs changed geometry during replay")
    return scores.gather(1, indices), indices
