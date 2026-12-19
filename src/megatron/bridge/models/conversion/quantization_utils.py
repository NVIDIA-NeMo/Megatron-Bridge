# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import glob
import json
import logging
import math
import os
import re
from collections.abc import Callable, Mapping

import torch
import torch.nn.functional as F


logger = logging.getLogger(__name__)


FP8_BLOCK_SIZE = 128
FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
FP8_E4M3_MAX = 448.0
FP4_E2M1_MAX = 6.0
MXFP4_BLOCK_SIZE = 32

_FP4_E2M1_TABLE_VALUES = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def is_fp8_tensor(tensor: torch.Tensor) -> bool:
    """Return whether *tensor* uses one of PyTorch's FP8 dtypes."""
    return tensor.dtype in FP8_DTYPES


def is_float8_e8m0_dtype(dtype: torch.dtype) -> bool:
    """Return whether *dtype* is PyTorch's E8M0 scale dtype."""
    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    return e8m0_dtype is not None and dtype == e8m0_dtype


def scale_from_amax(amax: torch.Tensor, max_quantized_value: float, scale_dtype: torch.dtype) -> torch.Tensor:
    """Build positive quantization scales in the same scale family as ``scale_dtype``."""
    scale = torch.where(amax > 0, amax / max_quantized_value, torch.ones_like(amax))
    if is_float8_e8m0_dtype(scale_dtype):
        scale = scale.clamp(min=2.0**-127, max=2.0**127)
        return torch.exp2(torch.ceil(torch.log2(scale)))
    return scale


def dequantize_fp8_blockwise(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: int = FP8_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize FP8 weights with one scale per 2D block.

    DeepSeek-V3 and MiniMax-M2 store linear weights as FP8 tensors with a
    separate ``*_scale_inv`` tensor. Each scale applies to one 128x128 weight
    block by default.
    """
    M, N = weight.shape
    w = weight.float()
    out = torch.empty_like(w)
    sM, sN = scale_inv.shape
    for bi in range(sM):
        for bj in range(sN):
            r0, r1 = bi * block_size, min((bi + 1) * block_size, M)
            c0, c1 = bj * block_size, min((bj + 1) * block_size, N)
            out[r0:r1, c0:c1] = w[r0:r1, c0:c1] * scale_inv[bi, bj]
    return out.to(dtype)


def maybe_dequantize_fp8_blockwise(
    weight: torch.Tensor,
    scale_inv: torch.Tensor | None = None,
    *,
    block_size: int = FP8_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize FP8 block-scaled weights, falling back to a plain cast."""
    if not is_fp8_tensor(weight):
        return weight
    if weight.ndim == 2 and scale_inv is not None:
        return dequantize_fp8_blockwise(weight, scale_inv, block_size=block_size, dtype=dtype)
    return weight.float().to(dtype)


def maybe_dequantize_fp8(
    weight: torch.Tensor,
    scale_inv: torch.Tensor | None = None,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize FP8 weights with a scalar or broadcastable scale tensor."""
    if not is_fp8_tensor(weight):
        return weight
    if scale_inv is None:
        return weight.to(dtype)
    return weight.to(dtype) * scale_inv.to(dtype)


def fp8_weight_block_size(hf_config: object) -> tuple[int, int] | None:
    """Return the ``quantization_config.weight_block_size`` an HF config declares, if any."""
    quantization_config = getattr(hf_config, "quantization_config", None)
    if hasattr(quantization_config, "to_dict"):
        quantization_config = quantization_config.to_dict()
    if not isinstance(quantization_config, Mapping) or quantization_config.get("weight_block_size") is None:
        return None
    rows, cols = quantization_config["weight_block_size"]
    return int(rows), int(cols)


def dequantize_fp8_scale_inv(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    *,
    block_size: tuple[int, int] | None = None,
    name: str = "",
) -> torch.Tensor:
    """Dequantize FP8 codes with their ``*_scale_inv`` companion into float32.

    Fine-grained FP8 checkpoints (``quant_method: "fp8"``, as in DeepSeek-V3 and Qwen3 FP8) store
    one scale per ``block_size`` block of the last two weight dimensions, with partial blocks at
    the edges (``ceil``-shaped grids), or a single scale for the whole tensor. The weight is
    ``weight.float() * scale_inv`` broadcast over each block. Leading dimensions, such as stacked
    experts, must match between the weight and its scale grid.

    Args:
        weight: FP8 tensor with at least two dimensions.
        scale_inv: Scale grid, or a tensor holding one scale.
        block_size: ``(rows, cols)`` of one block; defaults to ``FP8_BLOCK_SIZE`` squared.
        name: Tensor name for error messages.

    Raises:
        ValueError: If the scale grid does not match the weight shape and block size.
    """
    if scale_inv.numel() == 1:
        return weight.float() * scale_inv.float().reshape(())
    label = name or "<unnamed>"
    if weight.ndim < 2:
        raise ValueError(
            f"Cannot dequantize FP8 tensor {label} of shape {tuple(weight.shape)} with a scale_inv of shape "
            f"{tuple(scale_inv.shape)}: block scales need at least two weight dimensions."
        )
    rows, cols = block_size or (FP8_BLOCK_SIZE, FP8_BLOCK_SIZE)
    *leading, m, n = weight.shape
    expected = (*leading, math.ceil(m / rows), math.ceil(n / cols))
    if tuple(scale_inv.shape) != expected:
        raise ValueError(
            f"Cannot dequantize FP8 tensor {label} of shape {tuple(weight.shape)}: its scale_inv "
            f"has shape {tuple(scale_inv.shape)}, but {rows}x{cols} blocks need {expected}."
        )
    # Scale one row of blocks at a time so the only full-size temporary is the float32 result.
    out = weight.float()
    row_scales = scale_inv.float().repeat_interleave(cols, dim=-1)[..., :n]
    for i in range(expected[-2]):
        out[..., i * rows : (i + 1) * rows, :] *= row_scales[..., i : i + 1, :]
    return out


def dequantize_fp8_scale_inv_weights(
    hf_param: str | Mapping[str, str],
    hf_weights: torch.Tensor | Mapping[str, torch.Tensor],
    hf_state_dict: Mapping[str, torch.Tensor],
    *,
    block_size: tuple[int, int] | None = None,
) -> torch.Tensor | Mapping[str, torch.Tensor]:
    """Dequantize loaded FP8 tensors that have a ``<name>_scale_inv`` companion in the checkpoint.

    ``hf_weights`` is what a bridge's ``maybe_modify_loaded_hf_weight`` returned for ``hf_param``.
    Tensors that are not FP8 or have no companion are returned unchanged, and so is ``hf_weights``
    when nothing needs dequantizing.
    """

    def dequantize(name: str, tensor: torch.Tensor) -> torch.Tensor:
        scale_inv = hf_state_dict.get(f"{name}_scale_inv") if is_fp8_tensor(tensor) else None
        if scale_inv is None:
            return tensor
        return dequantize_fp8_scale_inv(tensor, scale_inv, block_size=block_size, name=name)

    if isinstance(hf_weights, torch.Tensor):
        return dequantize(hf_param, hf_weights) if isinstance(hf_param, str) else hf_weights
    if not isinstance(hf_param, Mapping) or not any(
        isinstance(tensor, torch.Tensor) and is_fp8_tensor(tensor) for tensor in hf_weights.values()
    ):
        return hf_weights
    return {
        key: dequantize(hf_param[key], tensor) if key in hf_param and isinstance(tensor, torch.Tensor) else tensor
        for key, tensor in hf_weights.items()
    }


def dequantize_fp8_e4m3fn_with_scale(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = FP8_BLOCK_SIZE,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize FP8 E4M3 weights with a companion scale tensor.

    Supports three common HF checkpoint scale layouts:
    1-D per-row or row-block scales, 2-D per-row K tiles, and 2-D block scales.
    """
    weight_f32 = weight.to(torch.float32)
    scale_f32 = scale.to(torch.float32)
    if scale_f32.dim() == 1:
        if scale_f32.shape[0] == weight_f32.shape[0]:
            scale_exp = scale_f32.unsqueeze(1)
        else:
            scale_exp = scale_f32.repeat_interleave(block_size)[: weight_f32.shape[0]].unsqueeze(1)
        scale_exp = scale_exp.expand_as(weight_f32)
    elif scale_f32.dim() != 2:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(f"Unsupported FP8 scale rank{label}: scale={tuple(scale.shape)}")
    elif scale_f32.shape[0] == weight_f32.shape[0]:
        tile_k = weight_f32.shape[1] // scale_f32.shape[1]
        scale_exp = scale_f32.repeat_interleave(tile_k, dim=1)[:, : weight_f32.shape[1]]
    else:
        scale_exp = scale_f32.repeat_interleave(block_size, dim=0)[: weight_f32.shape[0]]
        scale_exp = scale_exp.repeat_interleave(block_size, dim=1)[:, : weight_f32.shape[1]]
    if scale_exp.shape != weight_f32.shape:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"FP8 dequant shape mismatch{label}: "
            f"weight={tuple(weight_f32.shape)} scale={tuple(scale.shape)} "
            f"scale_exp={tuple(scale_exp.shape)}"
        )
    return (weight_f32 * scale_exp).to(dtype)


def _quantize_fp8_2d_blocks(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = FP8_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = weight.shape
    scale_rows, scale_cols = source_scale.shape
    expected_shape = (
        (rows + block_size - 1) // block_size,
        (cols + block_size - 1) // block_size,
    )
    if (scale_rows, scale_cols) != expected_shape:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"Unsupported FP8 scale geometry{label}: "
            f"weight={tuple(weight.shape)} scale={tuple(source_scale.shape)} expected={expected_shape}"
        )

    weight_f32 = weight.to(torch.float32)
    pad_rows = scale_rows * block_size - rows
    pad_cols = scale_cols * block_size - cols
    if pad_rows or pad_cols:
        weight_f32 = F.pad(weight_f32, (0, pad_cols, 0, pad_rows))

    blocks = weight_f32.view(scale_rows, block_size, scale_cols, block_size).transpose(1, 2)
    scale_f32 = scale_from_amax(blocks.abs().amax(dim=(-1, -2)), FP8_E4M3_MAX, source_scale.dtype)
    q_blocks = (blocks / scale_f32[:, :, None, None]).to(torch.float8_e4m3fn)
    q_weight = q_blocks.transpose(1, 2).reshape(scale_rows * block_size, scale_cols * block_size)[:rows, :cols]
    return q_weight.contiguous(), scale_f32.to(dtype=source_scale.dtype)


def _quantize_fp8_per_row_tiles(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = weight.shape
    scale_rows, scale_cols = source_scale.shape
    if scale_rows != rows or scale_cols <= 0 or cols % scale_cols != 0:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"Unsupported per-row FP8 scale geometry{label}: "
            f"weight={tuple(weight.shape)} scale={tuple(source_scale.shape)}"
        )

    tile_cols = cols // scale_cols
    grouped = weight.to(torch.float32).reshape(rows, scale_cols, tile_cols)
    scale_f32 = scale_from_amax(grouped.abs().amax(dim=-1), FP8_E4M3_MAX, source_scale.dtype)
    q_weight = (grouped / scale_f32[:, :, None]).to(torch.float8_e4m3fn).reshape(rows, cols)
    return q_weight.contiguous(), scale_f32.to(dtype=source_scale.dtype)


def _quantize_fp8_1d_scale(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = FP8_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, _ = weight.shape
    scale_len = source_scale.numel()
    weight_f32 = weight.to(torch.float32)

    if scale_len == rows:
        scale_f32 = scale_from_amax(weight_f32.abs().amax(dim=1), FP8_E4M3_MAX, source_scale.dtype)
        q_weight = (weight_f32 / scale_f32[:, None]).to(torch.float8_e4m3fn)
        return q_weight.contiguous(), scale_f32.to(dtype=source_scale.dtype)

    expected_len = (rows + block_size - 1) // block_size
    if scale_len != expected_len:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"Unsupported 1-D FP8 scale geometry{label}: "
            f"weight={tuple(weight.shape)} scale={tuple(source_scale.shape)} expected_len={expected_len}"
        )

    q_weight = torch.empty_like(weight_f32, dtype=torch.float8_e4m3fn)
    scale_f32 = torch.empty(scale_len, dtype=torch.float32, device=weight.device)
    for block_idx in range(scale_len):
        row_start = block_idx * block_size
        row_end = min(row_start + block_size, rows)
        block = weight_f32[row_start:row_end]
        block_scale = scale_from_amax(block.abs().amax().reshape(()), FP8_E4M3_MAX, source_scale.dtype)
        q_weight[row_start:row_end] = (block / block_scale).to(torch.float8_e4m3fn)
        scale_f32[block_idx] = block_scale
    return q_weight.contiguous(), scale_f32.to(dtype=source_scale.dtype)


def quantize_fp8_e4m3fn_like_scale(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = FP8_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight to FP8 E4M3 using ``source_scale`` geometry and dtype."""
    if weight.ndim != 2:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(f"FP8 quantized export expects a 2-D weight{label}, got {weight.ndim}D")

    if source_scale.ndim == 1:
        return _quantize_fp8_1d_scale(weight, source_scale, name=name, block_size=block_size)

    if source_scale.ndim != 2:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(f"Unsupported FP8 scale rank{label}: scale={tuple(source_scale.shape)}")

    if source_scale.shape[0] == weight.shape[0]:
        return _quantize_fp8_per_row_tiles(weight, source_scale, name=name)

    return _quantize_fp8_2d_blocks(weight, source_scale, name=name, block_size=block_size)


def dequantize_mxfp4(
    blocks: torch.Tensor,
    scales: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
    rows_per_chunk: int = 32768 * 1024,
) -> torch.Tensor:
    """Dequantize GPT-OSS MXFP4 block/scales tensors."""
    assert blocks.shape[:-1] == scales.shape, f"{blocks.shape=} does not match {scales.shape=}"
    scales = scales.to(torch.int32) - 127
    lut = torch.tensor(_FP4_E2M1_TABLE_VALUES, dtype=dtype, device=blocks.device)

    *prefix_shape, G, B = blocks.shape
    rows_total = math.prod(prefix_shape) * G

    blocks = blocks.reshape(rows_total, B)
    scales = scales.reshape(rows_total, 1)

    out = torch.empty(rows_total, B * 2, dtype=dtype, device=blocks.device)

    for r0 in range(0, rows_total, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, rows_total)

        blk = blocks[r0:r1]
        exp = scales[r0:r1]

        idx_lo = (blk & 0x0F).to(torch.long)
        idx_hi = (blk >> 4).to(torch.long)

        sub = out[r0:r1]
        sub[:, 0::2] = lut[idx_lo]
        sub[:, 1::2] = lut[idx_hi]

        torch.ldexp(sub, exp, out=sub)
        del idx_lo, idx_hi, blk, exp

    return out.reshape(*prefix_shape, G, B * 2).view(*prefix_shape, G * B * 2)


def dequantize_mxfp4_e2m1_packed(
    weight_packed: torch.Tensor,
    scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device | None = None,
    rows_per_chunk: int = 32768 * 1024,
) -> torch.Tensor:
    """Dequantize MXFP4 E2M1 weights packed two values per byte.

    ``scale`` is expected to be one scale per row and per K tile. ``uint8``
    E8M0 tensors use exponent bias 127 and are decoded to powers of two.

    By default this dequantizes on whatever device ``weight_packed`` is
    already on. Pass ``device`` to move the (compact) packed input there
    first and dequantize on that device instead, e.g. the current CUDA
    device when running under a distributed GPU backend; callers decide
    when that's appropriate, this function does not infer it from
    ``torch.distributed`` state.

    Processes ``rows_per_chunk`` rows at a time so peak memory stays
    bounded regardless of tensor size: unpacking to indices, the LUT
    gather, and the scale multiply otherwise each materialize a
    full-size fp32 tensor at once (on top of the bf16 output), which for
    a single large expert weight can multiply into a large transient
    footprint.
    """
    target_device = weight_packed.device if device is None else torch.device(device)
    weight_packed = weight_packed.to(target_device)
    scale = scale.to(target_device)

    rows_total, packed_cols = weight_packed.shape
    logical_cols = packed_cols * 2
    if scale.dim() != 2 or scale.shape[0] != rows_total or logical_cols % scale.shape[1] != 0:
        raise RuntimeError(
            f"Unsupported MXFP4 scale geometry: "
            f"weight={tuple(weight_packed.shape)} logical={(rows_total, logical_cols)} scale={tuple(scale.shape)}"
        )
    block_size = logical_cols // scale.shape[1]

    table = torch.tensor(_FP4_E2M1_TABLE_VALUES, dtype=torch.float32, device=target_device)
    out = torch.empty(rows_total, logical_cols, dtype=dtype, device=target_device)

    for r0 in range(0, rows_total, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, rows_total)

        w_u8 = weight_packed[r0:r1].view(torch.uint8)
        idx_lo = (w_u8 & 0xF).to(torch.int64)
        idx_hi = (w_u8 >> 4).to(torch.int64)

        logical_chunk = torch.empty(r1 - r0, logical_cols, dtype=torch.float32, device=target_device)
        logical_chunk[:, 0::2] = table[idx_lo]
        logical_chunk[:, 1::2] = table[idx_hi]
        del idx_lo, idx_hi, w_u8

        scale_slice = scale[r0:r1]
        if scale_slice.dtype == torch.uint8:
            scale_chunk = torch.ldexp(
                torch.ones_like(scale_slice, dtype=torch.float32),
                scale_slice.to(torch.int32) - 127,
            )
        else:
            scale_chunk = scale_slice.to(torch.float32)
        scale_exp = scale_chunk.repeat_interleave(block_size, dim=1)

        logical_chunk.mul_(scale_exp)
        out[r0:r1] = logical_chunk.to(dtype)
        del logical_chunk, scale_chunk, scale_exp

    return out


def is_mxfp4_e2m1_scale_geometry(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    block_size: int = MXFP4_BLOCK_SIZE,
) -> bool:
    """Return whether ``source_scale`` describes packed MXFP4 E2M1 K tiles."""
    return (
        weight.ndim == 2
        and source_scale.ndim == 2
        and source_scale.shape[0] == weight.shape[0]
        and source_scale.shape[1] * block_size == weight.shape[1]
    )


def quantize_mxfp4_e2m1_like_scale(
    weight: torch.Tensor,
    source_scale: torch.Tensor,
    *,
    name: str = "",
    block_size: int = MXFP4_BLOCK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2-D weight to packed MXFP4 E2M1 using source scale geometry."""
    if weight.ndim != 2:
        label = f" for {name!r}" if name else ""
        raise RuntimeError(f"MXFP4 quantized export expects a 2-D weight{label}, got {weight.ndim}D")

    rows, cols = weight.shape
    if cols % 2 != 0 or cols % block_size != 0 or source_scale.shape != (rows, cols // block_size):
        label = f" for {name!r}" if name else ""
        raise RuntimeError(
            f"Unsupported MXFP4 geometry{label}: weight={tuple(weight.shape)} scale={tuple(source_scale.shape)}"
        )

    weight_f32 = weight.to(torch.float32)
    packed = torch.empty((rows, cols // 2), dtype=torch.uint8, device=weight.device)
    scale_f32 = torch.empty(tuple(source_scale.shape), dtype=torch.float32, device=weight.device)
    boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device=weight.device)

    max_chunk_elements = 16_000_000
    rows_per_chunk = max(1, min(rows, max_chunk_elements // max(cols, 1)))
    scale_cols = source_scale.shape[1]
    for row_start in range(0, rows, rows_per_chunk):
        row_end = min(row_start + rows_per_chunk, rows)
        chunk = weight_f32[row_start:row_end].reshape(-1, scale_cols, block_size)
        chunk_amax = chunk.abs().amax(dim=-1)
        if source_scale.dtype == torch.uint8:
            unrounded_scale = torch.where(
                chunk_amax > 0,
                chunk_amax / FP4_E2M1_MAX,
                torch.ones_like(chunk_amax),
            )
            chunk_scale = torch.exp2(torch.ceil(torch.log2(unrounded_scale)).clamp(min=-127, max=127))
        else:
            chunk_scale = scale_from_amax(chunk_amax, FP4_E2M1_MAX, source_scale.dtype)
        scale_f32[row_start:row_end] = chunk_scale

        normalized = chunk / chunk_scale[:, :, None]
        codes = torch.bucketize(normalized.abs(), boundaries).to(torch.uint8)
        codes = (codes | ((normalized < 0).to(torch.uint8) * 8)).reshape(row_end - row_start, cols)

        lo = codes[:, 0::2].to(torch.int16)
        hi = codes[:, 1::2].to(torch.int16)
        packed[row_start:row_end] = (lo | (hi << 4)).to(torch.uint8)

    if source_scale.dtype == torch.uint8:
        output_scale = (torch.log2(scale_f32).round() + 127).clamp(min=0, max=254).to(torch.uint8)
    else:
        output_scale = scale_f32.to(dtype=source_scale.dtype)
    return packed.contiguous().view(torch.int8), output_scale


def maybe_dequantize_hf_quantized_weight(
    hf_param: str | dict[str, str],
    hf_state_dict: Mapping[str, torch.Tensor],
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor | dict[str, torch.Tensor]:
    """Load and dequantize HF ``*.weight`` tensors that carry sibling ``*.scale`` tensors."""
    if isinstance(hf_param, dict):
        return {k: maybe_dequantize_hf_quantized_weight(v, hf_state_dict, dtype=dtype) for k, v in hf_param.items()}

    weight = hf_state_dict[hf_param]

    if weight.dtype == torch.int8:
        scale_key = hf_param[: -len(".weight")] + ".scale" if hf_param.endswith(".weight") else None
        if scale_key is None or scale_key not in hf_state_dict:
            return weight.to(dtype)
        return dequantize_mxfp4_e2m1_packed(weight, hf_state_dict[scale_key], dtype=dtype)

    if weight.dtype != torch.float8_e4m3fn:
        return weight

    if not hf_param.endswith(".weight"):
        return weight.to(dtype)

    scale_key = hf_param[: -len(".weight")] + ".scale"
    if scale_key not in hf_state_dict:
        return weight.to(dtype)

    return dequantize_fp8_e4m3fn_with_scale(weight, hf_state_dict[scale_key], name=hf_param, dtype=dtype)


def requantize_hf_weight_scale_pairs(
    converted_weights_dict: Mapping[str, torch.Tensor],
    hf_state_dict: Mapping[str, torch.Tensor],
    *,
    use_mxfp4: Callable[[str, torch.Tensor, torch.Tensor], bool] | None = None,
) -> dict[str, torch.Tensor]:
    """Recreate quantized HF ``*.weight``/``*.scale`` pairs using source scale layout.

    ``use_mxfp4`` lets model bridges opt specific parameters into packed MXFP4
    output. Other scaled weights are emitted as FP8 E4M3.
    """
    result: dict[str, torch.Tensor] = {}
    for hf_param, weight in converted_weights_dict.items():
        if not hf_param.endswith(".weight"):
            if hf_param.endswith(".scale"):
                weight_key = hf_param[: -len(".scale")] + ".weight"
                if weight_key in converted_weights_dict:
                    continue
            result[hf_param] = weight
            continue

        scale_key = hf_param[: -len(".weight")] + ".scale"
        if scale_key not in hf_state_dict:
            result[hf_param] = weight
            continue

        source_scale = hf_state_dict[scale_key]
        if use_mxfp4 is not None and use_mxfp4(hf_param, weight, source_scale):
            q_weight, q_scale = quantize_mxfp4_e2m1_like_scale(weight, source_scale, name=hf_param)
        else:
            q_weight, q_scale = quantize_fp8_e4m3fn_like_scale(weight, source_scale, name=hf_param)

        result[hf_param] = q_weight
        result[scale_key] = q_scale
    return result


def dequantize_int4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_shape: torch.Tensor,
    group_size: int = 32,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Dequantize Kimi INT4 packed weights to bfloat16.

    The checkpoint stores eight offset-binary INT4 values in each int32 slot and
    carries per-group scales beside the packed tensor.
    """
    del weight_shape, group_size

    local_out, local_packed_in = weight_packed.shape
    local_in = local_packed_in * 8

    target_device = weight_packed.device if device is None else torch.device(device)
    use_cuda = target_device.type == "cuda" and torch.cuda.is_available()

    if use_cuda:
        weight_packed = weight_packed.to(target_device)
        weight_scale = weight_scale.to(target_device)

    shifts = torch.arange(8, device=weight_packed.device) * 4

    packed_unsqueezed = weight_packed.unsqueeze(-1)
    unpacked = ((packed_unsqueezed >> shifts) & 0xF).float()
    unpacked = unpacked.reshape(local_out, local_in)

    unpacked = unpacked - 8

    scale = weight_scale.float()
    if scale.ndim == 1:
        local_num_groups = scale.numel() // local_out
        scale = scale.view(local_out, local_num_groups)
    else:
        scale = scale.view(local_out, -1)

    local_num_groups = scale.shape[1]
    elements_per_group = local_in // local_num_groups

    scale_expanded = scale.repeat_interleave(elements_per_group, dim=1)

    if scale_expanded.shape[1] < local_in:
        scale_expanded = torch.nn.functional.pad(
            scale_expanded, (0, local_in - scale_expanded.shape[1]), value=scale_expanded[:, -1:].mean()
        )
    scale_expanded = scale_expanded[:, :local_in]
    result = unpacked * scale_expanded

    return result.to(torch.bfloat16)


def quantize_to_int4(
    weight: torch.Tensor,
    group_size: int = 32,
    scale_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize bfloat16/float16 weights to Kimi INT4 packed format."""
    out_features, in_features = weight.shape
    weight_shape = torch.tensor([out_features, in_features], dtype=torch.int32, device=weight.device)

    w = weight.float()

    num_groups = (in_features + group_size - 1) // group_size
    w_grouped = w.view(out_features, num_groups, -1)

    group_max = w_grouped.abs().amax(dim=-1)
    scale = group_max / 7.0
    scale = scale.clamp(min=1e-10)

    scale_expanded = scale.unsqueeze(-1).expand_as(w_grouped)
    w_q = (w_grouped / scale_expanded).round().clamp(-8, 7)

    w_q = w_q.view(out_features, -1)[:, :in_features]
    w_q = (w_q + 8).to(torch.uint8)

    assert in_features % 8 == 0, f"in_features must be divisible by 8, got {in_features}"

    w_q_grouped = w_q.view(out_features, in_features // 8, 8).to(torch.int32)

    packed = torch.zeros(out_features, in_features // 8, dtype=torch.int32, device=weight.device)
    for i in range(8):
        packed |= (w_q_grouped[:, :, i] & 0xF) << (i * 4)

    weight_packed = packed
    weight_scale = scale.to(scale_dtype)

    return weight_packed, weight_scale, weight_shape


# ---------------------------------------------------------------------------
# NVFP4 in the ModelOpt checkpoint layout (``hf_quant_config.json``: ``quant_algo: NVFP4``, ``group_size: 16``)
#
# Two fp4 e2m1 values per ``uint8`` byte (the even column in the low nibble, the following odd column in the high
# nibble), one ``float8_e4m3fn`` scale per 16 contiguous columns (``weight_scale``) and one ``float32`` scale per
# tensor (``weight_scale_2``): a value decodes as ``e2m1 * e4m3 * fp32``. In-model storage keeps the per-tensor
# scale once per output row, so a fused gate/up projection carries the two tensor scales of its halves exactly.
# ---------------------------------------------------------------------------

# TODO(#7199): Reuse ModelOpt NVFP4QTensor codec and export-format utilities through the
# optional ModelOpt dependency, keeping Bridge mappings here instead of duplicating format
# logic. Account for ModelOpt scale layouts, including swizzled and per-expert scales.
NVFP4_BLOCK_SIZE = 16
# Smallest positive e4m3 value (a subnormal, 2^-9): the smallest block scale the format can store. Zero blocks get
# this scale and all-zero codes, which decodes to exactly zero.
NVFP4_E4M3_MIN_SUBNORMAL = 2.0**-9
# Midpoints between consecutive positive e2m1 magnitudes (0, 0.5, 1, 1.5, 2, 3, 4, 6), used to round to nearest.
_FP4_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
# Elements per dequantization chunk: bounds the fp32 transients (index, values, scaled product) to about 1.5 GiB
# regardless of the tensor size, so a large expert shard never materializes a full-size fp32 copy.
NVFP4_DEQUANT_CHUNK_ELEMS = 2**27

_FP4_BYTE_TABLES: dict[tuple[str, int | None], torch.Tensor] = {}


def _fp4_byte_table(device: torch.device) -> torch.Tensor:
    """Return the per-device ``[256, 2]`` bf16 table ``byte -> (value(low nibble), value(high nibble))``.

    One gather over this table decodes both e2m1 values of a byte; the e2m1 grid is exact in bf16.
    """
    key = (device.type, device.index)
    table = _FP4_BYTE_TABLES.get(key)
    if table is None:
        values = torch.tensor(_FP4_E2M1_TABLE_VALUES, dtype=torch.float32)
        codes = torch.arange(256)
        table = torch.stack([values[codes & 0x0F], values[(codes >> 4) & 0x0F]], dim=-1)
        table = table.to(device=device, dtype=torch.bfloat16)
        _FP4_BYTE_TABLES[key] = table
    return table


def _check_nvfp4_last_dim(k: int) -> None:
    """Reject contraction dims that are not a whole number of 16-column blocks."""
    if k % NVFP4_BLOCK_SIZE != 0:
        raise ValueError(f"last dim {k} must be divisible by {NVFP4_BLOCK_SIZE} for NVFP4 block quantization")


def dequantize_nvfp4(
    packed: torch.Tensor,
    block_scales: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    dtype: torch.dtype,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Unpack NVFP4 codes and apply the per-16-column e4m3 block scale and the per-row scale.

    Each value decodes as ``e2m1 * float(e4m3 block scale) * row scale`` with fp32 intermediates and a single final
    rounding to ``dtype``; the work runs in row chunks of ``NVFP4_DEQUANT_CHUNK_ELEMS`` elements to bound the
    transients.

    Args:
        packed: ``uint8`` (or ``int8``) tensor of shape ``[..., K // 2]`` holding two e2m1 values per byte (the even
            column in the low nibble).
        block_scales: ``float8_e4m3fn`` tensor of shape ``[..., K // 16]``.
        global_scale: ``float32`` tensor of shape ``[...]`` (one value per row of ``packed``), broadcast over the
            row's blocks.
        dtype: Output dtype.
        out: Optional preallocated output of shape ``[..., K]`` and dtype ``dtype`` (a view into a larger tensor is
            fine); the decode then runs without allocating the result.

    Returns:
        Dequantized tensor of shape ``[..., K]`` in ``dtype`` (``out`` when given).
    """
    packed_u8 = packed.contiguous().view(torch.uint8)
    lead_shape = tuple(packed_u8.shape[:-1])
    k = packed_u8.shape[-1] * 2
    _check_nvfp4_last_dim(k)
    n_blocks = k // NVFP4_BLOCK_SIZE
    if tuple(block_scales.shape) != (*lead_shape, n_blocks):
        raise ValueError(f"scales shape {tuple(block_scales.shape)} does not match packed {tuple(packed_u8.shape)}")
    if tuple(global_scale.shape) != lead_shape:
        raise ValueError(f"global_scale shape {tuple(global_scale.shape)} must equal the row shape {lead_shape}")
    if out is None:
        out = torch.empty((*lead_shape, k), dtype=dtype, device=packed_u8.device)
    elif tuple(out.shape) != (*lead_shape, k) or out.dtype != dtype:
        raise ValueError(
            f"out has shape {tuple(out.shape)} and dtype {out.dtype}; expected {(*lead_shape, k)} and {dtype}"
        )
    rows = packed_u8.reshape(-1, k // 2)
    scale_rows = block_scales.reshape(-1, n_blocks)
    global_rows = global_scale.reshape(-1)
    out_rows = out.view(-1, k)
    table = _fp4_byte_table(packed_u8.device)
    step = max(1, NVFP4_DEQUANT_CHUNK_ELEMS // k)
    for r0 in range(0, rows.shape[0], step):
        chunk = rows[r0 : r0 + step]
        # One gather yields both e2m1 values per byte, interleaved (low, high) so the column order is preserved.
        pairs = torch.index_select(table, 0, chunk.reshape(-1).to(torch.int32))  # [n * K // 2, 2]
        fp4_vals = pairs.view(chunk.shape[0], n_blocks, NVFP4_BLOCK_SIZE).to(torch.float32)  # exact: |v| <= 6
        # Block scale times row scale, an fp32 intermediate (the e2m1 values are exact in fp32).
        scale = scale_rows[r0 : r0 + step].to(torch.float32) * global_rows[r0 : r0 + step].unsqueeze(-1)
        out_rows[r0 : r0 + step].copy_((fp4_vals * scale.unsqueeze(-1)).view(chunk.shape[0], k))
    return out


# TODO(#7199): Reuse ModelOpt quantization/calibration rather than treating this per-row
# helper or quantize_nvfp4_modelopt as exact reproductions of a ModelOpt export.
def quantize_nvfp4(
    weight: torch.Tensor, *, global_scale: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize along the last dim to the packed NVFP4 layout that :func:`dequantize_nvfp4` reads.

    Follows the ModelOpt convention ``global = amax / (6 * 448)``, ``block_scale = e4m3(amax(block) / 6 / global)``
    and ``code = round_to_e2m1(w / (block_scale * global))``, with one global scale per row unless ``global_scale``
    is given (see :func:`quantize_nvfp4_modelopt` for the per-tensor checkpoint convention). Checkpoints written by
    ModelOpt calibrate their block scales differently, so re-quantizing a decoded tensor does not reproduce their
    codes; this quantizer serves tests and bf16-to-packed conversion in the same layout.

    Args:
        weight: Floating-point tensor of shape ``[..., K]`` with ``K`` divisible by 16.
        global_scale: Optional ``float32`` tensor broadcastable to ``weight.shape[:-1]`` with the row scales to use
            instead of the per-row amax rule.

    Returns:
        Tuple of (``uint8`` packed codes ``[..., K // 2]``, ``float8_e4m3fn`` block scales ``[..., K // 16]``,
        ``float32`` row scales ``[...]``).
    """
    k = weight.shape[-1]
    _check_nvfp4_last_dim(k)
    w = weight.to(torch.float32)
    row_shape = tuple(w.shape[:-1])
    blocks = w.reshape(*row_shape, k // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    if global_scale is None:
        row_amax = w.abs().amax(dim=-1)  # [...]
        global_scale = torch.where(row_amax > 0, row_amax / (FP4_E2M1_MAX * FP8_E4M3_MAX), torch.ones_like(row_amax))
    else:
        global_scale = (
            torch.as_tensor(global_scale, dtype=torch.float32, device=w.device).expand(row_shape).contiguous()
        )
    block_amax = blocks.abs().amax(dim=-1)  # [..., K // 16]
    block_scale = block_amax / FP4_E2M1_MAX / global_scale.unsqueeze(-1)
    block_scale = block_scale.clamp(min=NVFP4_E4M3_MIN_SUBNORMAL, max=FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    scale = block_scale.to(torch.float32) * global_scale.unsqueeze(-1)  # exact decode scale, [..., K // 16]
    scaled = blocks / scale.unsqueeze(-1)  # nominally in [-6, 6]; block-scale rounding can push |x| slightly past 6
    midpoints = torch.tensor(_FP4_E2M1_MIDPOINTS, dtype=torch.float32, device=w.device)
    magnitude = torch.bucketize(scaled.abs().clamp(max=FP4_E2M1_MAX), midpoints).to(torch.uint8)
    codes = torch.where(scaled < 0, magnitude | 8, magnitude).reshape(*row_shape, k)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)  # low nibble = even column
    return packed.contiguous(), block_scale.contiguous(), global_scale.contiguous()


def quantize_nvfp4_modelopt(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2-D ``[out, in]`` matrix with one tensor scale, as a ModelOpt NVFP4 checkpoint stores it.

    Returns:
        Tuple of (``weight``: ``uint8`` ``[out, in // 2]``, ``weight_scale``: ``float8_e4m3fn`` ``[out, in // 16]``,
        ``weight_scale_2``: 0-dim ``float32``). :func:`dequantize_nvfp4` takes ``weight_scale_2`` expanded to one
        value per row.
    """
    amax = weight.to(torch.float32).abs().amax()
    tensor_scale = torch.where(amax > 0, amax / (FP4_E2M1_MAX * FP8_E4M3_MAX), torch.ones_like(amax))
    packed, block_scale, _ = quantize_nvfp4(weight, global_scale=tensor_scale)
    return packed, block_scale, tensor_scale.reshape(())


_NVFP4_EXPERT_TENSOR = re.compile(
    r"\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)\.(weight|weight_scale|weight_scale_2)$"
)
_NVFP4_EXPERT_TENSOR_DTYPES = {"weight": ("U8", "I8"), "weight_scale": ("F8_E4M3",), "weight_scale_2": ("F32",)}


def is_nvfp4_expert_tensor_name(key: str, *, suffix: str | None = None) -> bool:
    """Return whether ``key`` names a routed-expert ModelOpt tensor (``...experts.{E}.{proj}.{suffix}``).

    Args:
        key: HF tensor name.
        suffix: Restrict the match to ``weight``, ``weight_scale`` or ``weight_scale_2``; any of them when ``None``.
    """
    match = _NVFP4_EXPERT_TENSOR.search(key)
    return match is not None and (suffix is None or match.group(1) == suffix)


def read_nvfp4_quant_config(checkpoint_dir: str) -> tuple[str | None, int | None]:
    """Return ``(quant_algo, group_size)`` of a checkpoint directory, or ``(None, None)`` without metadata.

    ModelOpt writes ``hf_quant_config.json`` (``quantization.quant_algo`` / ``group_size``); some exports mirror it
    in ``config.json``'s ``quantization_config``. Bridge's HF config loader drops ``quantization_config`` before the
    config is saved again, so the files are read directly.
    """
    hf_quant = os.path.join(checkpoint_dir, "hf_quant_config.json")
    config_json = os.path.join(checkpoint_dir, "config.json")
    if os.path.exists(hf_quant):
        with open(hf_quant) as f:
            q = json.load(f).get("quantization", {})
        group_size = q.get("group_size")
        return q.get("quant_algo"), (int(group_size) if group_size is not None else None)
    if os.path.exists(config_json):
        with open(config_json) as f:
            q = json.load(f).get("quantization_config") or {}
        groups = q.get("config_groups") or {}
        sizes = {g.get("weights", {}).get("group_size") for g in groups.values() if isinstance(g, dict)}
        # TODO(#7199): Handle mixed or missing config-group sizes explicitly rather than
        # falling back to a top-level value that can hide unsupported group sizes.
        group_size = sizes.pop() if len(sizes) == 1 else q.get("group_size")
        return q.get("quant_algo"), (int(group_size) if group_size is not None else None)
    return None, None


def is_nvfp4_export(checkpoint_dir: str) -> bool:
    """Return whether a checkpoint directory declares ModelOpt NVFP4 quantization (any group size)."""
    quant_algo, _ = read_nvfp4_quant_config(checkpoint_dir)
    return quant_algo is not None and str(quant_algo).upper() == "NVFP4"


def validate_nvfp4_export(checkpoint_dir: str) -> None:
    """Check a checkpoint's quantization metadata and routed-expert tensor layout before its packed experts load.

    The packed expert storage implements NVFP4 with 16-column blocks and experts-only quantization (dense
    projections, attention, router, norms and embeddings stay in floating point and load through the ordinary
    mappings). The safetensors headers of a local checkpoint are checked against the per-expert layout the mappings
    read: every routed-expert projection must carry ``weight`` (``U8`` or ``I8`` codes, ``[out, in / 2]``),
    ``weight_scale`` (``F8_E4M3``, ``[out, in / 16]``) and a scalar ``F32`` ``weight_scale_2``. The weight import
    enforces shapes only and copies with dtype conversion, so a wrongly typed export would otherwise load silently.

    Args:
        checkpoint_dir: Local HF checkpoint directory. A directory without safetensors files skips the header check.

    Raises:
        ValueError: If the metadata names another algorithm or block size, or an expert tensor has another dtype or
            an inconsistent shape, or no routed-expert tensors are found.
    """
    quant_algo, group_size = read_nvfp4_quant_config(checkpoint_dir)
    if quant_algo is None and group_size is None:
        logger.warning(
            "%s has no hf_quant_config.json / quantization_config: cannot verify it is an NVFP4 (group 16) export",
            checkpoint_dir,
        )
    else:
        if str(quant_algo).upper() != "NVFP4":
            raise ValueError(
                f"{checkpoint_dir}: expert_weight_format='nvfp4' needs a ModelOpt NVFP4 checkpoint, found "
                f"quant_algo={quant_algo!r}"
            )
        if group_size is not None and group_size != NVFP4_BLOCK_SIZE:
            raise ValueError(
                f"{checkpoint_dir}: NVFP4 group_size={group_size} is not supported; the packed storage uses "
                f"{NVFP4_BLOCK_SIZE}-column blocks"
            )
    _validate_nvfp4_expert_tensor_headers(checkpoint_dir)


def _read_safetensors_header(file_name: str) -> dict:
    """Parse the JSON header of one safetensors file without reading its tensors."""
    with open(file_name, "rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        return json.loads(stream.read(header_size))


def _validate_nvfp4_expert_tensor_headers(checkpoint_dir: str) -> None:
    """Check the dtype and shape of every routed-expert tensor in the checkpoint's safetensors headers."""
    # TODO(#7199): Reuse ModelOpt format metadata/reader where available and explicitly
    # validate supported layouts. Cover fused gate_up names, alternate expert names, and
    # per-channel/per-expert scales instead of assuming separate projections and scalar
    # weight_scale_2 with fixed code/scale dtypes.
    files = sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors")))
    if not files:
        return
    # "<...>.experts.{E}.{proj}" -> {suffix: shape}
    projections: dict[str, dict[str, list[int]]] = {}
    for file_name in files:
        for key, entry in _read_safetensors_header(file_name).items():
            match = _NVFP4_EXPERT_TENSOR.search(key)
            if match is None:
                continue
            suffix = match.group(1)
            dtype = entry.get("dtype")
            if dtype not in _NVFP4_EXPERT_TENSOR_DTYPES[suffix]:
                raise ValueError(
                    f"{key}: expected dtype {' or '.join(_NVFP4_EXPERT_TENSOR_DTYPES[suffix])} for a ModelOpt NVFP4 "
                    f"expert {suffix}, found {dtype!r}; expert_weight_format='nvfp4' needs an experts-only NVFP4 "
                    "export"
                )
            projections.setdefault(key[: -len(suffix) - 1], {})[suffix] = list(entry.get("shape", []))
    if not projections:
        raise ValueError(
            f"{checkpoint_dir}: no routed-expert weight / weight_scale / weight_scale_2 tensors found; "
            "expert_weight_format='nvfp4' needs an experts-only ModelOpt NVFP4 export"
        )
    for name, shapes in projections.items():
        missing = [suffix for suffix in _NVFP4_EXPERT_TENSOR_DTYPES if suffix not in shapes]
        if missing:
            raise ValueError(f"{name}: missing {missing} in the checkpoint (ModelOpt NVFP4 layout)")
        weight, scales, tensor_scale = shapes["weight"], shapes["weight_scale"], shapes["weight_scale_2"]
        if (
            len(weight) != 2
            or len(scales) != 2
            or scales[0] != weight[0]
            or scales[1] * NVFP4_BLOCK_SIZE != weight[1] * 2
        ):
            raise ValueError(
                f"{name}: weight_scale shape {scales} does not match packed weight shape {weight} "
                f"(one float8_e4m3fn scale per {NVFP4_BLOCK_SIZE} columns)"
            )
        if math.prod(tensor_scale) != 1:
            raise ValueError(f"{name}: weight_scale_2 must be a scalar, found shape {tensor_scale}")
    # One geometry for every routed expert: equal gate and up projections (they are fused row-wise), a down
    # projection that inverts them, and the same shapes in every expert of every layer.
    experts: dict[str, dict[str, list[int]]] = {}
    for name, shapes in projections.items():
        expert, _, projection = name.rpartition(".")
        experts.setdefault(expert, {})[projection] = shapes["weight"]
    geometry = None
    for expert, weights in sorted(experts.items()):
        missing = [projection for projection in ("gate_proj", "up_proj", "down_proj") if projection not in weights]
        if missing:
            raise ValueError(f"{expert}: missing projections {missing} in the checkpoint (ModelOpt NVFP4 layout)")
        gate, up, down = weights["gate_proj"], weights["up_proj"], weights["down_proj"]
        if gate != up:
            raise ValueError(
                f"{expert}: gate_proj.weight {gate} and up_proj.weight {up} differ; the fused linear_fc1 needs "
                "equal gate and up projections"
            )
        if down != [gate[1] * 2, gate[0] // 2]:
            raise ValueError(
                f"{expert}: down_proj.weight {down} does not invert gate_proj.weight {gate} "
                f"(expected {[gate[1] * 2, gate[0] // 2]}: [hidden, inter / 2] packed codes for [inter, hidden / 2])"
            )
        if geometry is None:
            geometry = (gate, down)
        elif (gate, down) != geometry:
            raise ValueError(
                f"{expert}: projection shapes {gate} / {down} differ from {geometry[0]} / {geometry[1]} of the first "
                "expert; all routed experts share one geometry"
            )
