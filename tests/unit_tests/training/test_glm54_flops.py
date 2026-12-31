# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Release FLOPs compared to the independent PR 6944 per-document work ledger."""

import json
from types import SimpleNamespace

import pytest

from examples.moe_recipes.glm5_4_loop.release import recipe, run
from megatron.training.logging.glm54_flops import glm54_indexer_layers, glm54_useful_flops


def _recipe(command):
    args = recipe.resolve(run.parser().parse_args(command.split()))
    config = {k: int(v) if isinstance(v, str) and v.isdigit() else v for k, v in args.items()}
    config["gated_linear_unit"] = args["swiglu"]
    config["num_layers"] = len(args["hybrid_layer_pattern"].partition("/")[0].replace("|", ""))
    model = SimpleNamespace(
        transformer=SimpleNamespace(**config),
        vocab_size=config["vocab_size"],
        hybrid_layer_pattern=config["hybrid_layer_pattern"],
    )
    return model, args


@pytest.mark.parametrize(
    "command, expected",
    [
        ("pp1 4k mok", 3_677_718_789_190_844_416),
        ("pp4 4k mok", 3_677_718_789_190_844_416),
        ("pp1 128k epco", 3_964_872_499_911_196_672),
        ("pp4 128k epco", 3_964_872_499_911_196_672),
        ("pp1 1m epco --r2-live 17", 4_621_319_622_776_160_256),
        ("pp4 1m epco --gtp 8 --live 21 --kv-prefetch", 4_621_319_622_776_160_256),
        ("pp1 1m epco --gbs 32 --r2-live 16", 4 * 4_621_319_622_776_160_256),
    ],
)
def test_global_work_ignores_padding_partitioning_and_replay(command, expected):
    from megatron.training.training import (
        _get_indexer_logging_layer_counts,
        num_floating_point_operations,
    )

    model, args = _recipe(command)
    assert _get_indexer_logging_layer_counts(model) == (163, 22)
    count = args["global_batch_size"]
    n = json.loads(args["varlen_mock_dataset_config_json"])["min_seq_len"]
    assert n < args["seq_length"]
    assert glm54_useful_flops(model, count, count * n, count * n**2) == expected
    logged = num_floating_point_operations(
        model,
        count,
        sequence_length=args["seq_length"],
        total_real_tokens_in_batch=float(count * n),
        seqlen_squared_sum_in_batch=float(count * n**2),
    )
    assert logged == expected


@pytest.mark.parametrize("docs", [[3, 4], [196, 210, 230], [2107, 2274]])
def test_certifiable_mixed_batch(docs):
    model, _ = _recipe("pp1 4k mok")
    expected = sum(glm54_useful_flops(model, 1, n, n**2) for n in docs)
    assert glm54_useful_flops(model, len(docs), sum(docs), sum(n**2 for n in docs)) == expected


@pytest.mark.parametrize("cap", [128, 2048])
def test_two_moments_can_hide_different_capped_pair_counts(cap):
    model, _ = _recipe("pp1 4k mok")
    a = [cap - 2, cap + 1, cap + 1]
    b = [cap - 1, cap - 1, cap + 2]
    totals = sum(a), sum(n**2 for n in a)
    assert totals == (sum(b), sum(n**2 for n in b))
    assert sum(glm54_useful_flops(model, 1, n, n**2) for n in a) != sum(
        glm54_useful_flops(model, 1, n, n**2) for n in b
    )
    with pytest.raises(ValueError, match="histogram"):
        glm54_useful_flops(model, 3, *totals)
    with pytest.warns(RuntimeWarning, match="estimated"):
        assert glm54_useful_flops(model, 3, *totals, estimate_length=4096) > 0


def test_missing_lengths_cannot_silently_count_the_padded_capacity():
    model, _ = _recipe("pp1 4k mok")
    with pytest.raises(ValueError, match="Missing"):
        glm54_useful_flops(model, 2048, None, None)
    with pytest.warns(RuntimeWarning, match="estimated"):
        assert glm54_useful_flops(model, 2048, None, None, estimate_length=4096) > 0


def test_indexer_tracker_counts_real_loop_and_draft_writers(monkeypatch):
    """Trace real DSA calls with an inexpensive unit loss on each scoring call."""
    import copy
    from contextvars import ContextVar

    import torch

    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.experimental_attention_variant import dsa
    from megatron.core.transformer.experimental_attention_variant.dsa_logging import (
        DSAIndexerLossLoggingHelper as metrics,
    )
    from megatron.core.transformer.experimental_attention_variant.dsa_logging import (
        get_dsa_metric_tracker_size,
    )
    from megatron.core.transformer.forward_replay import forward_replay
    from megatron.core.transformer.loop import glm_dsa
    from megatron.core.transformer.loop.cross_loop_kv import CrossLoopPass
    from megatron.core.transformer.multi_token_prediction import mtp_repeated_depth_scope
    from megatron.training.training import _get_indexer_logging_layer_counts

    model, _ = _recipe("pp1 128k epco")
    config = model.transformer
    slots, count = _get_indexer_logging_layer_counts(model)
    assert (slots, count) == (163, 22)
    config.sequence_parallel = False
    config.attention_backend = "unfused"
    config.dsa_indexer_precision = "bf16"
    config.dsa_indexer_loss_coeff = 0.5
    config.dsa_indexer_scoring_relu = True
    config.dsa_indexer_topk = 1
    config.kv_lora_rank = config.qk_pos_emb_head_dim = 1
    q = torch.ones(1, 1, 1, 2)
    x = torch.ones(1, 1, 2)
    indexer = SimpleNamespace(forward_before_topk=lambda *_: (q, x, x[..., 0]))
    ids = torch.zeros(1, 1, 1, dtype=torch.int32)
    monkeypatch.setattr(dsa, "build_module", lambda *a, **kw: indexer)
    monkeypatch.setattr(dsa.FusedDSAIndexerLoss, "apply", lambda *a: (ids, torch.tensor(1.0)))
    monkeypatch.setattr(dsa, "_run_sparse_attention", lambda **kw: x)
    carrier = ContextVar("test_glm_index_sharing", default=SimpleNamespace())
    monkeypatch.setattr(glm_dsa, "_INDEX_SHARE", carrier)
    group = object()
    tracker = dict(
        values=torch.zeros(slots),
        raw_values=torch.zeros(slots),
        agreed_size=slots,
        agreed_size_pp_group=group,
        raw_values_enabled=True,
    )
    monkeypatch.setattr(metrics, "tracker", tracker)
    cu = torch.tensor([0, 1], dtype=torch.int32)
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu)
    kwargs = dict(
        submodules=dsa.DSAttentionSubmodules(indexer=None),
        pg_collection=SimpleNamespace(),
        attn_mask_type=AttnMaskType.causal,
        attention_type="self",
        softmax_scale=1.0,
    )

    def visit(layer, key=q):
        layer(
            q, key, None, None, x, x, attn_mask_type=AttnMaskType.causal, packed_seq_params=packed
        )

    layers = [
        glm_dsa.GLMLoopDSAttention(config, layer_number=i, **kwargs) for i in range(1, 157, 2)
    ]
    for layer in layers[:26]:
        visit(layer)
    bank = {}
    first = CrossLoopPass(0, bank)
    with first.activate():
        for layer in layers[26:54]:
            visit(layer)
    first.finish_source()
    with CrossLoopPass(1, bank).activate():
        for layer in layers[26:54]:
            visit(layer)
    with first.activate(), forward_replay():
        for layer in layers[26:54]:
            visit(layer)
    for layer in layers[54:]:
        visit(layer)

    draft_config = copy.copy(config)
    draft_config.dsa_indexer_skip_topk_offset = config.num_layers + 1
    draft = dsa.DSAttention(draft_config, layer_number=1, is_mtp_layer=True, **kwargs)
    assert get_dsa_metric_tracker_size(layers + [draft]) == slots
    for depth in range(config.mtp_num_layers):
        with mtp_repeated_depth_scope(draft.layer_number, depth):
            visit(draft, key=None if depth else q)

    writes = tracker["values"]
    seen = tuple((writes.nonzero().flatten() + 1).tolist())
    assert seen == glm54_indexer_layers(config)
    assert seen[-1] == 157 and writes.sum().item() == count
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
    logged, history = {}, {}
    wandb = SimpleNamespace(log=lambda values, step: history.update(values))
    metrics.track_indexer_metrics(
        loss_scale=1.0,
        iteration=1,
        writer=None,
        wandb_writer=wandb,
        num_layers=slots,
        num_indexer_layers=count,
        total_loss_dict=logged,
        pp_group=group,
        dp_group=group,
    )
    assert logged["indexer loss"].item() == 1
    assert logged["indexer raw loss"].item() == 2
    assert logged == history
