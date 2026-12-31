# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""GLM-style two-pass text decoder using native token-level sparse MLA."""

import copy
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.hybrid_layer_specs import hybrid_stack_spec
from megatron.core.models.hybrid.layers.utils import Symbols
from megatron.core.transformer.experimental_attention_variant.dsa import (
    DSAttention,
    dsa_nonreentrant_checkpoint_scope,
)
from megatron.core.transformer.forward_replay import (
    in_forward_replay,
    replay_contexts,
    routing_tape_active,
)
from megatron.core.transformer.loop.cross_loop_kv import CrossLoopPass
from megatron.core.transformer.loop.guards import is_ring_loop_config, ring_slice
from megatron.core.transformer.loop.live_recompute import dp_ranges, live_range
from megatron.core.transformer.loop.ring_pp import (
    RingCrossLoopPass,
    RingInjection,
    ring_injection_source,
    ring_injection_use,
)
from megatron.core.utils import make_viewless_tensor


class LoopResidualGate(nn.Module):
    """The release gate owns a projection and a bias. Its RMS normalization has no scale."""

    def __init__(self, config, device=None):
        super().__init__()
        self.proj = nn.Linear(config.hidden_size, 1, device=device, dtype=config.params_dtype)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def beta(self, x):
        """Use the PyTorch opmath default epsilon, as in the release model."""
        return self.proj(nn.functional.rms_norm(x, (x.size(-1),))).sigmoid()

    def forward(self, x, y, *, beta=None):
        """Interpolate in the elementwise operation order of the released gate."""
        if beta is None:
            beta = self.beta(x)
        return x + beta * (y - x)


_INDEX_SHARE = ContextVar("glm_loop_dsa_index_share", default=None)


class GLMLoopDSAttention(DSAttention):
    """Number decoder blocks (D + FFN) and start each section with its own selector."""

    def __init__(self, config, submodules, layer_number, **kwargs):
        if layer_number % 2 != 1:
            raise ValueError("Expected native DSA in the first sublayer of each decoder block")
        ordinal = (layer_number + 1) // 2
        first_core = 1 + config.loop_prelude_sublayers // 2
        first_coda = 1 + (config.num_layers - config.loop_coda_sublayers) // 2
        config = copy.copy(config)
        if ordinal >= first_coda:
            config.dsa_indexer_skip_topk_offset = first_coda
        elif ordinal >= first_core:
            config.dsa_indexer_skip_topk_offset = first_core
        super().__init__(config, submodules, layer_number=ordinal, **kwargs)

    def _get_index_share_carrier(self, packed_seq_params, attention_mask):
        carrier = _INDEX_SHARE.get()
        if carrier is None:
            raise RuntimeError("A GLM loop DSA layer needs its microbatch's index-sharing scope")
        return carrier


class GLMDSALoopStack(HybridStack):
    """Train the same physical core twice with a microbatch-local sparse bank."""

    is_glm_loop = True
    _owns_full_recompute = True

    def __init__(self, config, **kwargs):
        if not config.glm54_release_gate or kwargs.get("is_mtp_layer"):
            raise ValueError("The GLM loop stack only owns the two-pass trunk")
        super().__init__(config=config, **kwargs)
        if self._execution_layer_indices != list(range(len(self.layers))):
            raise ValueError("The fixed loop needs individual attention and FFN layers")
        self.loop_ring = None
        if is_ring_loop_config(config):
            self.loop_ring = ring_slice(
                config, self.pp_layer_offset, len(self.layers), self.pg_collection.pp.rank()
            )
        if config.gtp_weight_remat_size > 1:
            from megatron.core.tensor_parallel.generalized_tensor_parallelism import GTP_CONFIG

            GTP_CONFIG.verify_prefetched_gathers = True
        device = kwargs.get("device")
        if device is None:
            device = "cpu" if config.use_cpu_initialization else torch.cuda.current_device()
        owner = self.loop_ring is None or (
            self.loop_ring.role == "core"
            and self.pg_collection.pp.rank() == config.pipeline_model_parallel_size - 1
        )
        self.loop_gates = nn.ModuleList(
            LoopResidualGate(config, device) for _ in range(2 if owner else 0)
        )
        if (
            getattr(config, "loop_ring_mtp_split_depth", 0)
            and self.loop_ring is not None
            and self.loop_ring.role == "prelude"
            and dist.is_initialized()
        ):
            # The first decoder is built before PP0 synchronizes its token embedding
            # with the MTP stages, which may only reach that collective in their coda.
            from megatron.core.transformer.loop.ring_selector_p2p import initialize_ring_pairs

            initialize_ring_pairs(self.pg_collection.pp)
        pattern = self.layer_type_list
        offset = self.pp_layer_offset
        for i, symbol in enumerate(pattern, offset):
            allowed = (Symbols.DS_ATTENTION,) if i % 2 == 0 else (Symbols.MOE, Symbols.MLP)
            if symbol not in allowed:
                raise ValueError(
                    "GLM loop requires alternating DSA and dense or expert FFN sublayers"
                )
            # Backward through the first visit must add to dW from the second
            # visit, even on microbatch zero. TE uses this tag to disable overwrite.
            if config.loop_prelude_sublayers <= i < config.num_layers - config.loop_coda_sublayers:
                for module in self.layers[i - offset].modules():
                    if hasattr(module, "is_first_microbatch"):
                        module.is_repeated_layer = True
        if self.loop_ring is not None and "layernorm" in (
            getattr(config, "loop_ring_live_recompute_modules", None) or ()
        ):
            self._prepare_live_norms()

    def _prepare_live_norms(self):
        """Prepare quantized consumers only on physical layers with retained visits.

        TE must save a reference to the original norm output for a discarded-output
        checkpoint. The actual norm checkpoint is selected independently on each lap.
        """
        laps = {"prelude": (0,), "core": (1, 2), "coda": (3,)}[self.loop_ring.role]
        indices = {
            i
            for lap in laps
            for start, end, replay in self._ring_decoder_ranges(lap, True)
            if not replay
            for i in range(start, end)
        }
        for i in sorted(indices):
            layer = self.layers[i]
            attention = self.layer_type_list[i] == Symbols.DS_ATTENTION
            if attention and not layer.mhc_checkpoint_input_layernorm:
                raise ValueError("Live DSA requires a materialized input norm")
            if not attention and not (
                layer.is_moe_layer and layer.mhc_checkpoint_pre_mlp_layernorm
            ):
                raise ValueError("Live FFN requires a materialized pre-MoE norm")
            if layer.config.fp8 or layer.config.fp4:
                if attention:
                    layer.self_attention.set_for_recompute_input_layernorm()
                else:
                    layer.mlp.set_for_recompute_pre_mlp_layernorm()

    @contextmanager
    def layer_prewarm_context(self, chunk_carriers):
        """Share the standalone prewarm sample's indices only within this physical chunk."""
        if "glm_index_holder" not in chunk_carriers:
            chunk_carriers["glm_index_holder"] = SimpleNamespace()
        token = _INDEX_SHARE.set(chunk_carriers["glm_index_holder"])
        link = None
        try:
            if (
                getattr(self.config, "loop_ring_mtp_split_depth", 0)
                and self.loop_ring is not None
                and self.loop_ring.role in ("core", "coda")
            ):
                from megatron.core.transformer.loop.ring_selector_p2p import prewarm_selector_link

                if "glm_selector_link" not in chunk_carriers:
                    chunk_carriers["glm_selector_link"] = prewarm_selector_link(self)
                link = chunk_carriers["glm_selector_link"]
            with link.bind() if link is not None else nullcontext():
                yield
        finally:
            if link is not None:
                link.finish_send()
            _INDEX_SHARE.reset(token)

    def _run_range(self, x, start, end, ctx, label):
        # The block checkpoint closures hold ctx and the original pass label. A
        # different microbatch or a second core visit must never replace their indices.
        if ctx.forward_adapter_context is None:
            ctx.forward_adapter_context = {}
        holders = ctx.forward_adapter_context
        if label not in holders:
            holders[label] = SimpleNamespace()
        carrier = holders[label]
        checkpoint = nullcontext()
        if self.config.dsa_indexer_reuse_checkpoint_topk and routing_tape_active():
            # A pass may have several disjoint block checkpoints, replayed in reverse order.
            # The holder is specific to this physical stack, sample and logical visit.
            owners = vars(carrier).setdefault("checkpoint_owners", {})
            key = (start, end)
            if not in_forward_replay():
                owners[key] = object()
            checkpoint = dsa_nonreentrant_checkpoint_scope(owners[key], replay=in_forward_replay())
        token = _INDEX_SHARE.set(carrier)
        try:
            with checkpoint:
                for i in range(start, end):
                    x = self._run_layer(i, x, ctx)
                return x
        finally:
            _INDEX_SHARE.reset(token)

    def _ring_decoder_ranges(self, lap, recompute):
        """Apply the stage plan to this visit, keeping a prefix only on Coda."""
        end = len(self.layers)
        keep = 2 * self.loop_ring.live_tail_blocks[lap]
        if not recompute or keep == end:
            yield 0, end, False
        elif not keep:
            yield 0, end, True
        elif lap == 3 and self.config.loop_ring_live_coda_prefix:
            yield 0, keep, False
            yield keep, end, True
        else:
            yield 0, end - keep, True
            yield end - keep, end, False

    def _visit(self, x, ctx, lap, ranges, bank):
        """Bind the original sparse pass and checkpoint owner again during replay."""
        for start, stop, replay in ranges:
            if start == stop:
                x = make_viewless_tensor(x.view_as(x), x.requires_grad, keep_graph=True)
            elif replay and torch.is_grad_enabled():
                stride = self.config.loop_ring_recompute_group_sizes[lap]
                for first in range(start, stop, stride):
                    # Do not capture mutable loop bounds or the next microbatch.
                    def block(h, lo=first, hi=min(first + stride, stop)):
                        with bank.activate() if bank is not None else nullcontext():
                            return self._run_range(h, lo, hi, ctx, lap)

                    # Routing and offload contexts must finish every replayed call.
                    with set_checkpoint_early_stop(False):
                        x = checkpoint(block, x, use_reentrant=False, context_fn=replay_contexts)
            else:
                retain = (
                    live_range(self.config, (stop - start) // 2) if self.training else nullcontext()
                )
                with bank.activate() if bank is not None else nullcontext(), retain:
                    x = self._run_range(x, start, stop, ctx, lap)
        if bank is not None and bank.is_source:
            bank.finish_source()
        return x

    def _gate(self, lap, previous, candidate, beta=None):
        gate = self.loop_gates[lap - 1]
        if self.config.loop_recompute_ring_gates and torch.is_grad_enabled():
            return checkpoint(
                gate, previous, candidate, use_reentrant=False, preserve_rng_state=False
            )
        return gate(previous, candidate, beta=beta)

    def _layer_loop(self, x, ctx):
        if ctx.inference_context is not None:
            raise ValueError("The GLM training stack does not support incremental decoding")
        if ctx.packed_seq_params is None or x.shape[:2] != (
            self.config.max_seqlen_per_dp_cp_rank,
            1,
        ):
            raise ValueError("GLM requires a fixed per-rank THD packed input")
        if self.loop_ring is not None:
            return self._pipeline_visit(x, ctx)
        a = self.config.loop_prelude_sublayers
        b = len(self.layers) - self.config.loop_coda_sublayers
        saved = {}
        for lap, (first, last) in enumerate(((0, a), (a, b), (a, b), (b, len(self.layers)))):
            core = lap in (1, 2)
            bank = CrossLoopPass(lap - 1, saved) if core else None
            ranges = (
                dp_ranges(self.config, lap, first, last)
                if self.config.loop_recompute
                else [(first, last, False)]
            )
            beta = None
            if core and not self.config.loop_recompute_ring_gates:
                beta = self.loop_gates[lap - 1].beta(x)
            y = self._visit(x, ctx, lap, ranges, bank)
            x = self._gate(lap, x, y, beta) if core else y
        return x

    def _pipeline_visit(self, x, ctx):
        call = self.call_roles
        if call is None or self.loop_ring.role != ("prelude", "core", "core", "coda")[call.lap]:
            raise RuntimeError("Physical GLM chunk and scheduled visit disagree")
        lap, mb = call.lap, call.microbatch
        bank = None
        if lap == 1:
            if mb in call.sparse_banks:
                raise RuntimeError("Duplicate first pass")
            call.sparse_banks[mb] = {}
            bank = RingCrossLoopPass(0, call.sparse_banks[mb])
        if lap == 2:
            bank = RingCrossLoopPass(1, call.sparse_banks.pop(mb))
        ranges = self._ring_decoder_ranges(lap, self.config.loop_recompute)
        y = self._visit(x, ctx, lap, ranges, bank)
        if self.pg_collection.pp.rank() == self.config.pipeline_model_parallel_size - 1:
            if lap in (1, 2):
                entry = call.gate_banks[mb, lap - 1]
                y = self._gate(lap, ring_injection_use(entry), y)
                if not entry.grad_mode:
                    entry.release()
            if lap < 2:
                entry = RingInjection(call.gate_banks, (mb, lap), y)
                out = ring_injection_source(y, entry)
                y = make_viewless_tensor(out.view_as(out), y.requires_grad, keep_graph=True)
        return y


def loop_hybrid_glm_dsa_stack_spec(config):
    """Keep the ordinary absorbed-MLA/TE training spec and specialize index selection."""
    submodules = hybrid_stack_spec.submodules
    layer = submodules.dsa_layer
    attention = layer.submodules.self_attention
    core = replace(attention.submodules.core_attention, module=GLMLoopDSAttention)
    attention = replace(attention, submodules=replace(attention.submodules, core_attention=core))
    layer = replace(layer, submodules=replace(layer.submodules, self_attention=attention))
    module = GLMDSALoopStack
    return replace(
        hybrid_stack_spec,
        module=module,
        # Repeated MTP has its own native layer numbers, index carrier, and latent-KV scope.
        submodules=replace(submodules, dsa_layer=layer, mtp_stack_submodules=submodules),
    )
