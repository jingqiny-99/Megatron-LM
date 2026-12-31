# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Useful forward and backward work for the fixed GLM-5.4 release recipes."""

import math
import warnings


def _causal_pairs(documents, tokens, squares, caps):
    """Recover discrete causal counts when the observed moments determine both caps."""
    if any(x is None or x <= 0 or int(x) != x for x in (documents, tokens, squares)):
        raise ValueError("Missing or invalid packed document statistics")
    n, total, second = map(int, (documents, tokens, squares))
    spread = n * second - total**2
    maximum = (total - n + 1) ** 2 + n - 1
    if (
        total < n
        or spread < 0
        or (not spread and total % n)
        or second > maximum
        or (second - total) % 2
    ):
        raise ValueError("Inconsistent document count and packed length moments")
    # Cauchy-Schwarz on the other n-1 documents bounds |n * L_i - total|.
    # A zero bound certifies uniform lengths. Mixed lengths on the same
    # side of a cap also admit an exact linear or quadratic pair count.
    bound = math.isqrt((n - 1) * spread)
    dense = (second + total) // 2
    counts = [dense]
    for cap in caps:
        if total + bound <= n * cap:
            counts.append(dense)
        elif total - bound >= n * cap:
            counts.append(cap * total - n * cap * (cap - 1) // 2)
        else:
            raise ValueError("Mixed lengths require a document histogram for exact capped pairs")
    return counts


def glm54_indexer_layers(config):
    """One-based DSA loss writers on the fixed two-pass stack.

    Decoder DSA uses block numbers and restarts its selection cadence at each
    section. R2 reuses R1. Repeated /DE publishes once at the first MTP sublayer.
    """
    core = config.loop_prelude_sublayers // 2 + 1
    coda = (config.num_layers - config.loop_coda_sublayers) // 2 + 1
    offset = min(core, max(config.dsa_indexer_skip_topk_offset, 1))
    freq = config.dsa_indexer_topk_freq
    return (
        *range(1, offset),
        *range(offset, core, freq),
        *range(core, coda, freq),
        *range(coda, config.num_layers // 2 + 1, freq),
        config.num_layers + 1,
    )


def glm54_useful_flops(model, documents, tokens, squares, *, estimate_length=None):
    """Count global work, excluding padding, checkpoint replay and pipeline transfers.

    Each release input is one document. For offline verification leave estimate_length
    unset and sum over histogram bins when lengths cross a cap. Training permits an
    explicit estimate if only incomplete or ambiguous packed statistics are available.
    """
    c = model.transformer
    caps = (c.dsa_indexer_topk, c.loop_sparse_kv_window_size)
    try:
        dense_pairs, selected, local = _causal_pairs(documents, tokens, squares, caps)
        tokens = int(tokens)
    except ValueError as error:
        if estimate_length is None:
            raise
        warnings.warn(f"GLM-5.4 throughput is estimated. {error}", RuntimeWarning)
        tokens = tokens if tokens is not None else documents * estimate_length
        if not tokens:
            return 0
        length = squares / tokens if squares else estimate_length
        dense_pairs = tokens * (length + 1) / 2
        selected, local = (
            dense_pairs if length <= k else tokens * k * (1 - (k - 1) / (2 * length)) for k in caps
        )

    # validate_glm and validate_pattern enforce two passes and repeated /DE drafts.
    trunk = model.hybrid_layer_pattern.partition("/")[0].replace("|", "")
    pre, end = c.loop_prelude_sublayers, len(trunk) - c.loop_coda_sublayers
    core = trunk[pre:end]
    executed = trunk + core
    mtp = c.mtp_num_layers
    visits = executed.count("D") + mtp
    selectors = len(glm54_indexer_layers(c))

    h, heads = c.hidden_size, c.num_attention_heads
    q, kv = c.q_lora_rank, c.kv_lora_rank
    rope, nope, v = c.qk_pos_emb_head_dim, c.qk_head_dim, c.v_head_dim
    projection = h * q + q * heads * (nope + rope) + heads * (nope * kv + kv * v + v * h)
    projections = visits * projection + h * (kv + rope) * (visits - mtp + 1)
    pairs = visits * selected + core.count("D") * local
    attention = 6 * (tokens * projections + heads * (2 * kv + rope) * pairs)

    # Detached indexer inputs need only wgrad. Forward ranks all keys, sparse KL
    # differentiates the selected pairs alone.
    width = c.dsa_indexer_n_heads * c.dsa_indexer_head_dim
    index_proj = q * width + h * (c.dsa_indexer_head_dim + c.dsa_indexer_n_heads)
    indexer = selectors * (4 * tokens * index_proj + 2 * width * (dense_pairs + 2 * selected))
    expert = c.moe_ffn_hidden_size * c.moe_router_topk + (
        c.moe_shared_expert_intermediate_size or 0
    )
    total_ffn = c.ffn_hidden_size * executed.count("-") + expert * (executed.count("E") + mtp)
    ffn = (18 if c.gated_linear_unit else 12) * tokens * h * total_ffn
    gates_and_drafts = 6 * tokens * (h * c.loop_iterations + mtp * (3 * h + 2 * h**2))
    # Main head F+dX+dW, frozen TV teacher F, detached draft heads F+dX.
    logits = 2 * tokens * h * model.vocab_size * (3 + 1 + 2 * mtp)
    return attention + indexer + ffn + gates_and_drafts + logits
