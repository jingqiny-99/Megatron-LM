# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Configuration and layer ownership for the fixed GLM two-pass stack."""

from dataclasses import dataclass


def uses_split_mtp_heads(config):
    """Whether MTP runs on the last two stages with the loss on the last stage."""
    return bool(getattr(config, "loop_ring_split_heads", False))


def is_ring_loop_config(config):
    """A physical prelude, core and coda on each pipeline stage."""
    return getattr(config, "loop_schedule", None) == "ring"


def checkpointed_gtp_ring(config):
    """Weight gathers must stay valid across the forward and its non-reentrant replay."""
    return is_ring_loop_config(config) and config.gtp_weight_remat_size > 1


def resolve_loop_ring_recompute_plan(config):
    """Return four decisions per PP rank, ordered prelude, R1, R2, coda."""
    plan = tuple((config.loop_ring_recompute_plan or "").split("/"))
    if len(plan) != config.pipeline_model_parallel_size or any(
        code != ("CCCC" if config.loop_recompute else "nnnn") for code in plan
    ):
        raise ValueError("Use one consistent four-visit GLM checkpoint plan per stage")
    return plan


def live_matrix(config):
    """Parse the immutable per-stage counts of blocks outside whole-layer checkpoints."""
    value = config.loop_ring_live_tail_blocks
    if value is None:
        return ((0, 0, 0, 0),) * config.pipeline_model_parallel_size
    rows = tuple(tuple(map(int, r.split(","))) for r in value.split("/"))
    if len(rows) != config.pipeline_model_parallel_size or any(
        len(r) != 4 or min(r) < 0 for r in rows
    ):
        raise ValueError("Use four nonnegative live block counts per pipeline stage")
    return rows


def validate_glm(c):
    """Validate the supported training modes before allocating a layer."""
    ring = is_ring_loop_config(c)
    if c.loop_architecture == "none":
        if any(
            (
                ring,
                c.glm54_release_gate,
                c.loop_reuse_sparse_kv,
                c.gtp_visit_prefetch,
                c.loop_ring_split_heads,
                c.loop_ring_mtp_split_depth,
                c.mtp_tv_full_graph_early_backward,
                c.loop_kv_rebuild_mode != "none",
                c.loop_recompute,
                c.loop_direct_query_rope,
                c.loop_sparse_mask_optimization,
                c.loop_dp_live_tail_blocks,
                c.loop_ring_live_tail_blocks,
            )
        ):
            raise ValueError("GLM options require the fixed two-pass decoder")
        return
    if not (
        c.loop_architecture == "huginn"
        and c.loop_carrier == "gated_residual"
        and c.glm54_release_gate
        and c.loop_iterations == 2
        and c.loop_exit_criterion == "fixed"
        and c.experimental_attention_variant == "dsa"
        and c.multi_latent_attention
        and c.loop_reuse_sparse_kv
        and c.loop_compact_packed_window
        and c.loop_shard_packed_sparse_kv
        and c.loop_sparse_kv_window_size == 128
        and c.dsa_indexer_kpool == 1
        and c.dsa_kernel_backend == "cudnn"
        and c.apply_rope_fusion
        and c.bf16
        and c.dsa_indexer_use_sparse_loss
        and c.dsa_indexer_precision == "mxfp8"
        and c.dsa_indexer_reuse_checkpoint_topk
        and (c.dsa_indexer_loss_coeff or 0) > 0
        and c.tensor_model_parallel_size == c.expert_gtp_weight_remat_size == 1
        and not c.enable_mhc_connections
        and not c.enable_attention_residuals
        and c.loop_prelude_sublayers
        and c.loop_coda_sublayers
        and c.mtp_use_repeated_layer
        and c.mtp_num_layers == 7
        and set(c.mtp_repeated_layer_shared_components or ())
        == {"latent_kv", "sparse_attention_index"}
        and c.mtp_loss_type == "e2e_tv"
        and c.mtp_detach_heads
        and c.mtp_tv_head_chunk_size > 0
    ):
        raise ValueError("Expected two GLM-5.4 passes, packed cuDNN DSA and seven shared TV drafts")
    gtp = c.gtp_weight_remat_size
    if not (
        c.dynamic_context_parallel
        and c.sequence_packing_scheduler == "default_dynamic_cp"
        and c.attention_cp_layout == c.cp_partition_mode == "zigzag"
        and c.linear_cp_layout in (None, "zigzag")
        and c.context_parallel_size % gtp == 0
        and c.gtp_remat_num_sequence_shards == gtp
        and c.expert_model_parallel_size % gtp == 0
        and c.calculate_per_token_loss
        and c.fine_grained_activation_offloading
    ):
        raise ValueError("Packed GLM needs zigzag THD, complete GTP groups and activation offload")
    graph = c.cuda_graph_impl == "full_iteration"
    if c.cuda_graph_impl not in ("full_iteration", "none") or (
        graph and (not c.cuda_graph_static_dynamic_cp or c.cuda_graph_warmup_steps < 2)
    ):
        raise ValueError("Expected eager or static full-step graph with at least two warmups")
    if ring:
        resolve_loop_ring_recompute_plan(c)
        if not (
            c.pipeline_model_parallel_size == 4
            and c.virtual_pipeline_model_parallel_size == 3
            and c.loop_ring_separate_edges
            and c.loop_ring_split_heads
            and 0 < c.loop_ring_mtp_split_depth < c.mtp_num_layers
            and not c.mtp_loss_early_backward
            and not c.gtp_visit_prefetch
            and graph
            and c.overlap_p2p_comm
            and not c.deallocate_pipeline_outputs
            and not c.batch_p2p_comm
            and not c.overlap_p2p_comm_warmup_flush
            and c.loop_dp_live_tail_blocks is None
            and not c.defer_embedding_wgrad_compute
        ):
            raise ValueError(
                "Ring GLM requires three physical chunks and overlapped retained sends"
            )
        if (gtp > 1) != c.loop_recompute:
            raise ValueError(
                "Dense GTP in the ring requires the checkpointed long-context schedule"
            )
    elif not (
        c.pipeline_model_parallel_size == 1
        and c.gtp_visit_prefetch
        and gtp > 1
        and c.mtp_loss_early_backward
        and c.mtp_tv_full_graph_early_backward == graph
        and not c.loop_ring_mtp_split_depth
        and not c.loop_ring_split_heads
        and not c.loop_ring_recompute_plan
        and not c.loop_ring_live_tail_blocks
        and not c.loop_ring_separate_edges
    ):
        raise ValueError("Local GLM requires PP1, dense visit prefetch and early TV backward")
    if c.loop_recompute:
        groups = c.loop_ring_recompute_group_sizes or ()
        if not (
            c.loop_recompute_edges
            and c.loop_recompute_ring_gates
            and len(groups) == 4
            and all(g > 0 and g % 2 == 0 for g in groups)
            and c.loop_kv_rebuild_mode == "prefetch"
            and c.moe_megakernel_backend == "te"
        ):
            raise ValueError("Use even GLM checkpoint strides with separate gates and local KV")
        if ring:
            if not (
                c.recompute_granularity == "full"
                and c.recompute_method == "uniform"
                and c.loop_ring_live_coda_prefix
                and any(map(any, live_matrix(c)))
                and set(c.loop_ring_live_recompute_modules or ()) == {"layernorm", "mla_up_proj"}
            ):
                raise ValueError("A live ring range needs uniform checkpoints and selective replay")
        elif (
            graph
            or c.dsa_checkpoint_indexer_policy != "target"
            or len(c.loop_dp_live_tail_blocks or ()) != 4
        ):
            raise ValueError("Retained PP1 ranges require eager execution with indexer targets")
    elif (
        c.loop_kv_rebuild_mode != "none"
        or c.loop_ring_recompute_group_sizes
        or c.loop_ring_live_tail_blocks
        or c.loop_dp_live_tail_blocks
        or c.loop_recompute_ring_gates
        or c.loop_recompute_edges
        or c.loop_ring_live_recompute_modules
    ):
        raise ValueError("Live ranges require an outer block checkpoint plan")
    if not (ring and c.loop_recompute):
        modules = set(c.recompute_modules or ())
        if c.recompute_granularity != "selective" or modules not in (
            {"layernorm"},
            {"layernorm", "mla_up_proj"},
        ):
            raise ValueError("Use GLM selective LayerNorm or LayerNorm and MLA recomputation")


@dataclass(frozen=True)
class RingSlice:
    """One virtual chunk on one physical stage, in global sublayer coordinates."""

    offset: int
    role: str
    local: object
    live_tail_blocks: tuple


def validate_pattern(config, main, draft):
    """Check complete DSA/FFN pairs, local checkpoint limits and selector handoffs."""
    from .ring_selector_p2p import selector_edges

    symbols = main.replace("|", "")
    a, b = config.loop_prelude_sublayers, config.num_layers - config.loop_coda_sublayers
    if not (
        0 < a < b < len(symbols) == config.num_layers
        and not (a | b | len(symbols)) % 2
        and all(symbols[j : j + 2] in ("D-", "DE") for j in range(0, len(symbols), 2))
        and draft == "DE"
    ):
        raise ValueError("GLM expects a nonempty prelude, core and coda with repeated /DE")
    if not is_ring_loop_config(config):
        if "|" in main:
            raise ValueError("PP1 cannot partition the hybrid pattern")
        counts = config.loop_dp_live_tail_blocks or (0,) * 4
        if any(
            not 0 <= 2 * n <= size
            for n, size in zip(counts, (a, b - a, b - a, len(symbols) - b), strict=True)
        ):
            raise ValueError("PP1 retained block count outside visit")
        return
    segments = main.split("|")
    p = config.pipeline_model_parallel_size
    if len(segments) != 3 * p or segments[-1]:
        raise ValueError("The last ring stage must terminate with a loss-only decoder chunk")
    matrix = live_matrix(config)
    offset = 0
    for lap, (role, stop) in enumerate(zip(("prelude", "core", "coda"), (a, b, len(symbols)))):
        outgoing = None
        for rank, segment in enumerate(segments[lap * p : (lap + 1) * p]):
            if len(segment) % 2 or (not segment and role != "coda"):
                raise ValueError("Only complete decoder blocks are supported")
            if role == "prelude":
                from ..experimental_attention_variant.dsa import is_dsa_skip_topk_layer

                if is_dsa_skip_topk_layer(
                    offset // 2 + 1,
                    config.dsa_indexer_skip_topk_offset,
                    config.dsa_indexer_topk_freq,
                ):
                    raise ValueError("Prelude cannot start on a shared selector")
            else:
                incoming, send = selector_edges(config, offset, len(segment), role)
                if incoming != outgoing:
                    raise ValueError("Selector ownership mismatch between adjacent stages")
                outgoing = send
            for v in ((0,), (1, 2), (3,))[lap]:
                if 2 * matrix[rank][v] > len(segment):
                    raise ValueError("A retained range exceeds the local chunk")
            offset += len(segment)
        if offset != stop or outgoing is not None:
            raise ValueError("Pipeline chunks must partition the three physical GLM sections")


def ring_slice(config, offset, length, rank):
    """Resolve ownership without changing any physical layer numbers."""
    from types import SimpleNamespace

    role = (
        "prelude"
        if offset < config.loop_prelude_sublayers
        else ("core" if offset < config.num_layers - config.loop_coda_sublayers else "coda")
    )
    local = SimpleNamespace(**{role: length})
    return RingSlice(offset, role, local, live_matrix(config)[rank])
