# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Build standalone MoK weight descriptors from ordered BF16 or MXFP8 expert tensors."""

import torch


def _grouped_members(grouped):
    """Split a grouped payload and its already-swizzled scales into zero-copy expert views."""
    if isinstance(grouped, torch.Tensor):
        return grouped.unbind(0)
    row, row_scale, col, col_scale, native_columnwise = grouped
    if not native_columnwise:
        raise ValueError("MoK virtual experts require native-columnwise MXFP8 weights")
    count = row.shape[0]
    return tuple(
        (r, rs, c, cs, True)
        for r, rs, c, cs in zip(
            row.unbind(), row_scale.chunk(count), col.unbind(), col_scale.chunk(count), strict=True
        )
    )


def _weight_descriptor(members):
    """Point a single MoK descriptor table at native DDP payloads and the shared replica pool."""
    from mok import functional, ops

    first = members[0]
    if isinstance(first, torch.Tensor):
        return functional.SplitRoutedWeight(
            data=first, storage_table=ops.make_routed_weight_storage_table_bf16(list(members))
        )
    row, row_scales, col, col_scales, _ = zip(*members, strict=True)
    return functional.SplitRoutedWeight(
        data=row[0],
        storage_table=ops.make_routed_weight_storage_table_mxfp8(list(row)),
        scale=row_scales[0],
        scale_storage_table=ops.make_routed_scale_storage_table(list(row_scales)),
        scale_tensors=row_scales,
        transposed_data=col[0],
        transposed_storage_table=ops.make_routed_weight_storage_table_mxfp8(list(col)),
        transposed_scale=col_scales[0],
        transposed_scale_storage_table=ops.make_routed_scale_storage_table(list(col_scales)),
        transposed_scale_tensors=col_scales,
        native_columnwise=True,
    )
