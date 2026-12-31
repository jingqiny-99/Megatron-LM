# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Four GLM visits over three physical chunks using the native interleaved schedule."""

from __future__ import annotations

import contextlib
import copy
import weakref
from dataclasses import dataclass
from typing import Any, Dict, Iterator, Optional

import torch
from torch import Tensor, nn

from megatron.core.models.hybrid.hybrid_block import HybridStackCallRoles
from megatron.core.transformer.loop.cross_loop_kv import CrossLoopPass
from megatron.core.transformer.loop.guards import checkpointed_gtp_ring
from megatron.core.transformer.loop.ring_selector_p2p import RingSelectorCommunicator
from megatron.core.utils import get_attr_wrapped_model, get_model_config

_CHUNKS = (0, 1, 1, 2)
_TRIMMED = weakref.WeakSet()


@dataclass(frozen=True)
class LoopRingCall(HybridStackCallRoles):
    """Step-local storage shared only by the matching forward and backward visits."""

    lap: int
    microbatch: int
    sparse_banks: dict
    gate_banks: dict


@contextlib.contextmanager
def loop_ring_call(stack, call: LoopRingCall) -> Iterator[None]:
    """Set ``stack.call_roles = call`` for one call of a ring chunk and clear it on exit, also
    when the call raises (the built flags are never touched)."""
    if stack.call_roles is not None:
        raise RuntimeError(
            "A ring chunk call started inside another call of the same chunk "
            f"(roles {stack.call_roles})"
        )
    stack.call_roles = call
    try:
        yield
    finally:
        stack.call_roles = None


class RingCrossLoopPass(CrossLoopPass):
    """A stage-local first-round bank for independent pipeline backward calls.

    A consumer backward must stop on this chunk, without traversing round one's
    graph before its scheduled backward. All later rounds accumulate into the
    same detached leaf; round one's own bank gradient joins those contributions.
    """

    def publish(self, module: nn.Module, name: str, value: Tensor) -> None:
        if not self.is_source:
            raise RuntimeError("Only the first ring round can publish attention tensors")
        if self._saved is None:
            # The source checkpoint is replaying during its scheduled backward.
            return
        key = (module, name)
        if key in self._saved:
            raise RuntimeError(f"Ring round one published {name!r} twice on the same layer")
        leaf = value.detach()
        if torch.is_grad_enabled() and value.requires_grad:
            leaf.requires_grad_()

            def merge_consumers(gradient):
                total, leaf.grad = leaf.grad, None
                return gradient if total is None else gradient + total

            value.register_hook(merge_consumers)
        self._saved[key] = leaf


class RingInjection:
    """Bridge the gate residual into the scheduled producer backward."""

    def __init__(self, store: Dict[int, "RingInjection"], key: int, embedding: Tensor):
        if key in store:
            raise RuntimeError(f"Ring injection store already holds microbatch {key}")
        self.store = store
        self.key = key
        self.grad_mode = torch.is_grad_enabled() and embedding.requires_grad
        self.tensor = embedding.detach().requires_grad_() if self.grad_mode else embedding
        self.total: Optional[Tensor] = None
        store[key] = self

    def add(self, gradient: Tensor) -> None:
        """Add one round's gradient into the sink (in ``tensor``'s dtype; the first one is
        copied, so the sink owns its buffer)."""
        self.total = gradient.clone() if self.total is None else self.total + gradient

    def release(self) -> None:
        """Remove the entry from its store and drop its tensors."""
        if self.store.get(self.key) is self:
            del self.store[self.key]
        self.tensor = None
        self.total = None


class _RingInjectionSource(torch.autograd.Function):
    """Round 1's injection on the round-start chunk: the identity (a view) on the prelude output.

    Its backward returns round 1's gradient plus the sink (the gradients rounds 2..R sent while
    their backwards ran, which the schedule's data dependencies order before round 1's) and
    releases the store entry, so the prelude output's producer gets one gradient, the sum over
    all rounds.
    """

    @staticmethod
    def forward(ctx, embedding: Tensor, entry: RingInjection) -> Tensor:
        """The identity (a view of the prelude output); keeps the store entry."""
        ctx.entry = entry
        return embedding.view_as(embedding)

    @staticmethod
    def backward(ctx, gradient: Tensor):
        """Round 1's gradient plus the sink; releases the store entry."""
        entry, ctx.entry = ctx.entry, None
        total = entry.total
        entry.release()
        return (gradient if total is None else gradient + total), None


class _RingInjectionUse(torch.autograd.Function):
    """The injection of rounds 2..R on the round-start chunk: the identity (a view) on the stored
    detached leaf. Its backward adds the incoming gradient into the entry's sink and returns
    none, so the leaf never accumulates a gradient and the backward of a later round stops here
    (it never reaches the prelude, which runs once)."""

    @staticmethod
    def forward(ctx, leaf: Tensor, entry: RingInjection) -> Tensor:
        """The identity (a view of the stored leaf); keeps the store entry."""
        ctx.entry = entry
        return leaf.view_as(leaf)

    @staticmethod
    def backward(ctx, gradient: Tensor):
        """Add this round's gradient into the entry's sink; no gradient for the leaf."""
        ctx.entry.add(gradient)
        return None, None


def ring_injection_source(embedding: Tensor, entry: RingInjection) -> Tensor:
    """Round 1's injection: ``_RingInjectionSource`` on the prelude output when the entry tracks
    gradients, else the prelude output itself."""
    if entry.grad_mode:
        return _RingInjectionSource.apply(embedding, entry)
    return embedding


def ring_injection_use(entry: RingInjection) -> Tensor:
    """The injection of a later round: ``_RingInjectionUse`` on the stored leaf when the entry
    tracks gradients, else the stored prelude output."""
    if entry.grad_mode != torch.is_grad_enabled():
        raise RuntimeError(
            f"Ring injection of microbatch {entry.key}: autograd was "
            f"{'on' if entry.grad_mode else 'off'} in round 1 but not in a later round"
        )
    if entry.grad_mode:
        return _RingInjectionUse.apply(entry.tensor, entry)
    return entry.tensor


def _wraps_float16_module(module: nn.Module) -> bool:
    """True if the ``.module`` chain from ``module`` passes a ``Float16Module``."""
    # pylint: disable=import-outside-toplevel
    from megatron.core.transformer.module import Float16Module

    while True:
        if isinstance(module, Float16Module):
            return True
        if not hasattr(module, "module"):
            return False
        module = module.module


class LoopRingRoundView(nn.Module):
    """One logical visit. The physical chunk remains the only DDP and parameter owner."""

    def __init__(self, chunk, config, lap, sparse, gates, communicator):
        super().__init__()
        object.__setattr__(self, "module", chunk)
        physical = get_attr_wrapped_model(chunk, "decoder", return_model_obj=True)
        object.__setattr__(self, "_model", physical)
        self.config = config
        self.view_index = lap
        self.calls = 0
        self.sparse = sparse
        self.gates = gates
        self.communicator = communicator
        self._float16 = _wraps_float16_module(chunk)

    def set_is_first_microbatch(self):
        """Refresh MXFP8 scales once per physical chunk after each optimizer update."""
        # The scheduler marks the first microbatch of each logical view. The
        # second core visit reuses the weights and converted scales of the first.
        if self.view_index == _CHUNKS.index(_CHUNKS[self.view_index]):
            self._model.set_is_first_microbatch()

    def set_input_tensor(self, input_tensor):
        """Pass the receive buffer through to the physical chunk."""
        self._model.set_input_tensor(input_tensor)

    def forward(self, *args, **kwargs):
        """Rebind scheduling metadata without altering constructed pipeline roles."""
        model = self._model
        decoder = model.decoder
        mb, lap = self.calls, self.view_index
        ordinal = getattr(decoder, "current_microbatch", None)
        if ordinal is not None and ordinal != mb:
            raise RuntimeError(f"GLM visit {lap} received microbatch {ordinal}, expected {mb}")
        roles = LoopRingCall(
            bool(model.pre_process),
            bool(model.post_process),
            bool(model.mtp_process),
            lap,
            mb,
            self.sparse,
            self.gates,
        )
        if self._float16:
            kwargs["fp32_output"] = roles.post_process
        with self.communicator.for_microbatch(lap, mb), loop_ring_call(decoder, roles):
            result = self.module(*args, **kwargs)
        self.calls += 1
        return result


def _replay_copy(item: Any) -> Any:
    """What one round view receives of a replayed batch: a dict shallowly copied (the data path
    rebinds its entries, e.g. ``get_batch`` moves them to the GPU in place), anything else as
    is."""
    return dict(item) if isinstance(item, dict) else item


class RingReplaySource:
    """One physical chunk's data iterator, replayed to the chunk's R round views in one step.

    The first view to ask for microbatch m (round 1's: the views run a microbatch's rounds in
    order) pulls it from ``source``; the other views get the cached batch, which is released
    after its R-th read. The source is therefore consumed once per microbatch, in order, exactly
    as the standard schedule consumes it (a ``RerunDataIterator`` keeps its semantics).
    """

    def __init__(self, source: Iterator, rounds: int):
        self.source = source
        self.rounds = rounds
        self.pulled = 0
        self._cache: Dict[int, list] = {}  # microbatch -> [batch, reads]

    def get(self, microbatch: int) -> Any:
        """Microbatch ``microbatch`` of the source (pulled on its first read)."""
        entry = self._cache.get(microbatch)
        if entry is None:
            if microbatch != self.pulled:
                raise RuntimeError(
                    f"Ring replay: microbatch {microbatch} asked for after {self.pulled} pulled "
                    "(every round view reads the chunk's microbatches in order)"
                )
            entry = [next(self.source), 0]
            self.pulled += 1
            self._cache[microbatch] = entry
        entry[1] += 1
        if entry[1] == self.rounds:
            del self._cache[microbatch]
        return _replay_copy(entry[0])

    def pending(self) -> tuple[int, ...]:
        """The microbatches pulled but not yet read by all R views."""
        return tuple(sorted(self._cache))


class RingReplayIterator:
    """A round view's data iterator: its i-th ``next()`` is microbatch i of its physical chunk's
    source (``RingReplaySource``), read while the view's call i runs (its data step comes
    before the model call), so the batch and the view's microbatch always agree."""

    def __init__(self, source: RingReplaySource, view: "LoopRingRoundView"):
        self.source = source
        self.view = view
        self.served = 0

    def __iter__(self):
        return self

    def __next__(self) -> Any:
        microbatch = self.served
        if self.view.calls != microbatch:
            raise RuntimeError(
                f"Ring replay of round view {self.view.view_index}: batch {microbatch} asked for "
                f"by call {self.view.calls} (one batch per call of a data-loading chunk)"
            )
        item = self.source.get(microbatch)
        self.served += 1
        return item


def trim_cache_before_first_grad_sync(chunks, trimmed_models):
    """Trim at most once per physical model in eager training, before its first finalization."""
    if (
        chunks[0] not in trimmed_models
        and torch.cuda.is_available()
        and not torch.cuda.is_current_stream_capturing()
        and any(param.is_cuda for chunk in chunks for param in chunk.parameters())
    ):
        torch.cuda.empty_cache()
        trimmed_models.add(chunks[0])


def forward_backward_loop_ring(
    *,
    data_iterator,
    model,
    num_microbatches,
    pg_collection=None,
    forward_only=False,
    p2p_communicator=None,
    **kwargs,
):
    """Run four laps while reading each physical iterator once per microbatch."""
    from megatron.core.pipeline_parallel.schedules import (
        _build_default_pg_collection,
        forward_backward_pipelining_with_interleaving,
    )

    if p2p_communicator is not None or len(model) != 3 or len(data_iterator) != 3:
        raise ValueError("The GLM ring owns its communicator and needs three physical chunks")
    if pg_collection is None:
        pg_collection = _build_default_pg_collection()
    config = get_model_config(model[0])
    if config.grad_sync_func is not None or config.param_sync_func is not None:
        raise ValueError("Ring views require synchronous DDP on physical chunks")
    decoders = [get_attr_wrapped_model(chunk, "decoder") for chunk in model]
    if [d.loop_ring.role for d in decoders] != ["prelude", "core", "coda"]:
        raise ValueError("Wrong GLM physical chunk order")
    ring = copy.copy(config)
    ring.virtual_pipeline_model_parallel_size = 4
    finalized = False

    def finish(views, num_tokens=None, pg_collection=None, force_all_reduce=False):
        nonlocal finalized
        if finalized or any(
            view.module is not model[idx] for view, idx in zip(views, _CHUNKS, strict=True)
        ):
            raise RuntimeError("Finalize each physical GLM chunk exactly once")
        if ring.loop_ring_trim_cache_before_first_grad_sync and not forward_only:
            trim_cache_before_first_grad_sync(model, _TRIMMED)
        finalized = True
        return config.finalize_model_grads_func(
            model, num_tokens, pg_collection=pg_collection, force_all_reduce=force_all_reduce
        )

    if config.finalize_model_grads_func is not None:
        ring.finalize_model_grads_func = finish
    communicator = RingSelectorCommunicator(
        pg_collection.pp, ring, num_microbatches, core=decoders[1], coda=decoders[2]
    )
    sparse, gates = {}, {}
    views = [
        LoopRingRoundView(model[idx], ring, lap, sparse, gates, communicator)
        for lap, idx in enumerate(_CHUNKS)
    ]
    inputs = [
        None if it is None else RingReplaySource(it, _CHUNKS.count(i))
        for i, it in enumerate(data_iterator)
    ]
    replay = [
        None if inputs[i] is None else RingReplayIterator(inputs[i], v)
        for i, v in zip(_CHUNKS, views, strict=True)
    ]
    gather_scope = contextlib.nullcontext()
    if checkpointed_gtp_ring(config):
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
            checkpointed_ring_gathers,
        )

        gather_scope = checkpointed_ring_gathers()
    with gather_scope:
        result = forward_backward_pipelining_with_interleaving(
            data_iterator=replay,
            model=views,
            num_microbatches=num_microbatches,
            forward_only=forward_only,
            pg_collection=pg_collection,
            p2p_communicator=communicator,
            **kwargs,
        )
    communicator.finish()
    if sparse or gates or any(it.pending() for it in inputs if it is not None):
        raise RuntimeError("Unconsumed GLM inputs, latent shards or gate residuals")
    if any(v.calls != num_microbatches for v in views):
        raise RuntimeError("Incomplete GLM ring step")
    if not forward_only and config.finalize_model_grads_func is not None and not finalized:
        raise RuntimeError("Missing GLM gradient finalization")
    return result
