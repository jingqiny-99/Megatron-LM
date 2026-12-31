# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""DDP and grouped Muon ownership for fixed-depth Loop training."""

from types import SimpleNamespace

import pytest
import torch

from megatron.core.distributed.distributed_data_parallel import (
    DistributedDataParallel,
    _full_expert_param_group,
)
from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
from megatron.core.distributed.param_and_grad_buffer import group_params_for_buffers
from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon, _is_muon_excluded
from megatron.core.optimizer.layer_wise_optimizer import is_managed_by_layer_wise_optimizer
from megatron.core.optimizer.optimizer import copy_optimizer_param_metadata


def test_dense_replicas_and_experts_do_not_share_optimizer_domains():
    shard, full, expert = (torch.nn.Parameter(torch.ones(8, 4)) for _ in range(3))
    shard.is_gtp_weight_remat = True
    expert.allreduce = False
    groups = group_params_for_buffers(
        [shard, full, expert], grad_reduce_in_fp32=True, gtp_shard_replicated_optimizer=True
    )
    assert len(groups) == 3
    for key, (members, offsets) in groups.items():
        assert offsets == [0]
        assert key.grad_dtype == torch.float32
        assert key.is_expert_parallel == (members[0] is expert)
        assert key.gtp_replicated_optimizer_sharded == (members[0] is full)


def test_large_expert_gather_aliases_the_full_gradient_arena():
    params = [torch.nn.Parameter(torch.ones(2, 3)) for _ in range(2)]
    arena = torch.arange(12, dtype=torch.float32)
    config = DistributedDataParallelConfig(
        overlap_grad_reduce=True,
        expert_only_grad_reduce_overlap=True,
        expert_large_param_gather=True,
        grad_reduce_in_fp32=True,
        reuse_grad_buf_for_mxfp8_param_ag=True,
    )
    buffer = SimpleNamespace(
        ddp_config=config,
        param_data=None,
        extra_main_grads=[],
        grad_dtype=arena.dtype,
        grad_data=arena,
        params=params,
        buckets=[SimpleNamespace(params_list=[p]) for p in params],
        param_index_map={p: (6 * i, 6 * i + 6, i) for i, p in enumerate(params)},
        gradient_scaling_factor=1.0,
        data_parallel_group=SimpleNamespace(rank=lambda: 0),
        data_parallel_world_size=4,
    )
    (bucket,) = _full_expert_param_group(buffer).buckets
    assert bucket.grad_data.data_ptr() == arena.data_ptr()
    assert bucket.param_to_index == {params[0]: (0, 6), params[1]: (6, 12)}
    assert len(buffer.buckets) == 2
    buffer.param_index_map[params[1]] = (7, 13, 1)
    with pytest.raises(RuntimeError, match="consecutive"):
        _full_expert_param_group(buffer)


def test_direct_main_grad_must_be_fresh_on_each_microbatch():
    param = torch.nn.Parameter(torch.ones(2, 3, 4))
    param.muon_grouped_experts = param.is_managed_by_layer_wise_optimizer = True
    param.allreduce = False
    param.main_grad = torch.full_like(param, 3.0)
    param.grad_added_to_main_grad = True
    cfg = SimpleNamespace(
        expert_only_grad_reduce_overlap=True, overlap_grad_reduce=True, grad_reduce_in_fp32=True
    )
    ready = []
    group = SimpleNamespace(ddp_config=cfg, register_grad_ready=lambda p, force: ready.append(p))
    wrapper = SimpleNamespace(
        config=SimpleNamespace(moe_megakernel_backend="te"),
        force_all_reduce=False,
        ddp_config=cfg,
        param_to_bucket_group={param: group},
    )
    hook = DistributedDataParallel._make_backward_post_hook(wrapper, param)
    hook()
    assert ready == [param] and not param.grad_added_to_main_grad
    with pytest.raises(RuntimeError, match="not ready"):
        hook()
    param.main_grad.add_(2)
    param.grad_added_to_main_grad = True
    hook()
    assert ready == [param, param]
    assert torch.equal(param.main_grad, torch.full_like(param, 5.0))


def test_grouped_muon_updates_each_expert_as_a_separate_matrix():
    source = torch.nn.Parameter(torch.empty(4, 3, 4))
    source.muon_grouped_experts = True
    weight = torch.nn.Parameter(torch.empty_like(source))
    copy_optimizer_param_metadata(weight, source)
    weight.expert_tp = True
    assert not _is_muon_excluded(weight) and is_managed_by_layer_wise_optimizer(weight)
    grad = torch.arange(48, dtype=torch.float32).view_as(weight)
    optimizer = SimpleNamespace(
        pg_collection=None,
        tp_mode="duplicated",
        scaled_orthogonalize_fn=lambda x, tp, dim: x / x.norm(),
    )
    result = TensorParallelMuon.orthogonalize(optimizer, weight, grad)
    torch.testing.assert_close(result, grad / grad.norm(dim=(1, 2), keepdim=True))
    with pytest.raises(ValueError, match="unsharded FP32"):
        TensorParallelMuon.orthogonalize(optimizer, weight, grad.bfloat16())
