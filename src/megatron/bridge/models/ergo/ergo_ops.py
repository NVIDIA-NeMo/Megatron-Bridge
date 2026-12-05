# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Matched Triton forward + custom autograd backward kernels for Ergo-1.

Every forward kernel reproduces ``vllm/models/ergo/ops.py``'s exact FP32/BF16
cast order and rounding points:
  1. ``qk_norm_rope`` / ``qk_norm_nope``: FP32 per-head RMSNorm -> cast BF16 ->
     FP32 interleaved-pair (2i, 2i+1) GPT-J RoPE -> cast BF16.
  2. ``expert_rmsnorm_scale`` / ``expert_rmsnorm_weighted_sum``: FP32 per-expert
     RMSNorm -> cast BF16 -> FP32 routing-weight product / sum.
  3. ``residual_norm``: optional shared-expert FP32 RMSNorm -> cast BF16 -> BF16
     branch add -> FP32 sandwich post-norm -> FP32 variance-preserving gated
     residual ``sigmoid(s)*branch + sqrt(1 - sigmoid(s)^2)*residual`` -> FP32
     next-layer pre-norm -> cast BF16.
  4. ``mxfp8_e4m3_quantize_dequantize`` / ``mxfp8_act_ste`` / ``fp8_kv_ste``:
     SM100 (1, 32) UE8M0 static expert weight DQ and optional activation/KV
     fake-quant switches with identity STE.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

MXFP8_BLOCK_SIZE = 32
MXFP8_VALUE_DTYPE = torch.float8_e4m3fn
MXFP8_SCALE_DTYPE = torch.uint8


# ---------------------------------------------------------------------------
# 0. SM100 MXFP8 (1, 32) UE8M0 quantize/dequantize & optional STE switches
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _get_flashinfer_mxfp8_quantize():
    if not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 10:
        return None
    try:
        from flashinfer import mxfp8_quantize

        return mxfp8_quantize
    except Exception:
        return None


def mxfp8_e4m3_quantize_torch(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact PyTorch reference of vLLM's ``_mxfp8_e4m3_quantize_torch`` (row-major 1x32 UE8M0)."""
    if x.shape[-1] % MXFP8_BLOCK_SIZE != 0:
        raise ValueError(f"Last dim {x.shape[-1]} must be divisible by {MXFP8_BLOCK_SIZE}.")
    orig_shape = x.shape
    num_blocks = orig_shape[-1] // MXFP8_BLOCK_SIZE
    x_fp32 = x.to(torch.float32)
    x_blocked = x_fp32.reshape(*orig_shape[:-1], num_blocks, MXFP8_BLOCK_SIZE)

    amax = x_blocked.abs().amax(dim=-1).clamp(min=torch.finfo(torch.float32).tiny)
    fp8_max = torch.finfo(MXFP8_VALUE_DTYPE).max
    scale_biased = (torch.ceil(torch.log2(amax / fp8_max)) + 127.0).clamp(0.0, 254.0)
    scales_uint8 = scale_biased.to(MXFP8_SCALE_DTYPE)

    descale = torch.exp2(scale_biased - 127.0)
    x_fp8 = (x_blocked / descale.unsqueeze(-1)).reshape(orig_shape).to(MXFP8_VALUE_DTYPE)
    return x_fp8, scales_uint8


def dequant_mxfp8_to_bf16(x_fp8: torch.Tensor, scales_uint8: torch.Tensor) -> torch.Tensor:
    """Exact match for vLLM's ``dequant_mxfp8_to_bf16``."""
    orig_shape = x_fp8.shape
    num_blocks = orig_shape[-1] // MXFP8_BLOCK_SIZE
    x_blocked = x_fp8.to(torch.float32).reshape(*orig_shape[:-1], num_blocks, MXFP8_BLOCK_SIZE)
    descale = torch.exp2(scales_uint8.to(torch.float32) - 127.0)
    return (x_blocked * descale.unsqueeze(-1)).reshape(orig_shape).to(torch.bfloat16)


@torch.no_grad()
def mxfp8_e4m3_quantize_dequantize(x: torch.Tensor) -> torch.Tensor:
    """Quantize ``x`` along ``dim=-1`` with SM100 1x32 UE8M0 E4M3 and dequantize to BF16.

    Uses FlashInfer's SM100 CuTe-DSL ``mxfp8_quantize`` when running on a Blackwell
    GPU (matching vLLM's SM100 path bit-for-bit) and falls back to the exact IEEE-754
    reference on CPU or non-SM100 devices.
    """
    orig_shape = x.shape
    x_bf16 = x.to(torch.bfloat16).contiguous()
    fi_quant = _get_flashinfer_mxfp8_quantize() if x_bf16.is_cuda else None
    if fi_quant is not None:
        flat_2d = x_bf16.reshape(-1, orig_shape[-1])
        if flat_2d.numel() == 0:
            return x_bf16.clone()
        x_q, x_s = fi_quant(flat_2d, is_sf_swizzled_layout=False, alignment=32, backend="cute-dsl")
        x_s = x_s.reshape(flat_2d.size(0), -1)
        return dequant_mxfp8_to_bf16(x_q, x_s).reshape(orig_shape)
    x_q, x_s = mxfp8_e4m3_quantize_torch(x_bf16)
    return dequant_mxfp8_to_bf16(x_q, x_s)


class _MXFP8ActSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return mxfp8_e4m3_quantize_dequantize(x).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def mxfp8_act_ste(x: torch.Tensor) -> torch.Tensor:
    """Apply SM100 (1, 32) UE8M0 MXFP8 activation fake-quantization with identity STE."""
    return _MXFP8ActSTE.apply(x)


class _FP8KVSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x.to(torch.float8_e4m3fn).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def fp8_kv_ste(x: torch.Tensor) -> torch.Tensor:
    """Apply Global-layer FP8 E4M3 (scale=1.0) KV fake-quantization with identity STE."""
    return _FP8KVSTE.apply(x)


# ---------------------------------------------------------------------------
# 1. Matched Q/K RMSNorm + Interleaved GPT-J RoPE (local) and Q/K NoPE (global)
# ---------------------------------------------------------------------------


def build_ergo_cos_sin_cache(
    max_position: int,
    head_dim: int,
    rope_theta: float = 1_000_000.0,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    """Build vLLM-identical FP32 ``[max_position, head_dim]`` ``[cos | sin]`` cache."""
    exponent = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / float(head_dim)
    inv_freq = 1.0 / (float(rope_theta) ** exponent)
    positions = torch.arange(max_position, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).contiguous()


@triton.jit(do_not_specialize=["num_tokens"])
def _qk_norm_rope_fwd_kernel(
    q_in_ptr,
    q_in_stride_t,
    k_in_ptr,
    k_in_stride_t,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    q_out_ptr,
    k_out_ptr,
    num_tokens,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    head = tl.program_id(1)
    is_q = head < NUM_Q_HEADS
    half: tl.constexpr = HEAD_DIM // 2
    pairs = tl.arange(0, half)[None, :]
    tokens = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    mask = token_mask[:, None]
    tok64 = tokens.to(tl.int64)[:, None]

    k_head = head - NUM_Q_HEADS
    q_row = q_in_ptr + tok64 * q_in_stride_t + head * HEAD_DIM + 2 * pairs
    k_row = k_in_ptr + tok64 * k_in_stride_t + k_head * HEAD_DIM + 2 * pairs
    src_ptr = tl.where(is_q, q_row, k_row)

    x0 = tl.load(src_ptr, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(src_ptr + 1, mask=mask, other=0.0).to(tl.float32)
    w_ptr = tl.where(is_q, q_weight_ptr, k_weight_ptr) + 2 * pairs
    w0 = tl.load(w_ptr).to(tl.float32)
    w1 = tl.load(w_ptr + 1).to(tl.float32)

    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rms = tl.sqrt(sum_sq / HEAD_DIM + eps)[:, None]
    out_ty = q_out_ptr.dtype.element_ty
    n0 = (x0 / rms * w0).to(out_ty).to(tl.float32)
    n1 = (x1 / rms * w1).to(out_ty).to(tl.float32)

    pos = tl.load(positions_ptr + tokens, mask=token_mask, other=0)
    cs = cos_sin_ptr + pos.to(tl.int64)[:, None] * cos_sin_stride + pairs
    cos = tl.load(cs, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(cs + half, mask=mask, other=0.0).to(tl.float32)

    r0 = n0 * cos - n1 * sin
    r1 = n1 * cos + n0 * sin

    q_dst = q_out_ptr + (tok64 * NUM_Q_HEADS + head) * HEAD_DIM + 2 * pairs
    k_dst = k_out_ptr + (tok64 * NUM_KV_HEADS + k_head) * HEAD_DIM + 2 * pairs
    tl.store(q_dst, r0.to(out_ty), mask=mask & is_q)
    tl.store(q_dst + 1, r1.to(out_ty), mask=mask & is_q)
    tl.store(k_dst, r0.to(out_ty), mask=mask & ~is_q)
    tl.store(k_dst + 1, r1.to(out_ty), mask=mask & ~is_q)


@triton.jit(do_not_specialize=["num_tokens"])
def _qk_norm_rope_bwd_kernel(
    q_in_ptr,
    q_in_stride_t,
    k_in_ptr,
    k_in_stride_t,
    dq_out_ptr,
    dk_out_ptr,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    dq_in_ptr,
    dk_in_ptr,
    dw_partial_ptr,
    num_tokens,
    eps,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    head = tl.program_id(1)
    is_q = head < NUM_Q_HEADS
    k_head = head - NUM_Q_HEADS
    half: tl.constexpr = HEAD_DIM // 2
    pairs = tl.arange(0, half)[None, :]
    tokens = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = tokens < num_tokens
    mask = token_mask[:, None]
    tok64 = tokens.to(tl.int64)[:, None]

    q_row = q_in_ptr + tok64 * q_in_stride_t + head * HEAD_DIM + 2 * pairs
    k_row = k_in_ptr + tok64 * k_in_stride_t + k_head * HEAD_DIM + 2 * pairs
    src_ptr = tl.where(is_q, q_row, k_row)
    x0 = tl.load(src_ptr, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(src_ptr + 1, mask=mask, other=0.0).to(tl.float32)

    dq_out_row = dq_out_ptr + (tok64 * NUM_Q_HEADS + head) * HEAD_DIM + 2 * pairs
    dk_out_row = dk_out_ptr + (tok64 * NUM_KV_HEADS + k_head) * HEAD_DIM + 2 * pairs
    dout_ptr = tl.where(is_q, dq_out_row, dk_out_row)
    dy0 = tl.load(dout_ptr, mask=mask, other=0.0).to(tl.float32)
    dy1 = tl.load(dout_ptr + 1, mask=mask, other=0.0).to(tl.float32)

    pos = tl.load(positions_ptr + tokens, mask=token_mask, other=0)
    cs = cos_sin_ptr + pos.to(tl.int64)[:, None] * cos_sin_stride + pairs
    cos = tl.load(cs, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(cs + half, mask=mask, other=0.0).to(tl.float32)

    # Inverse interleaved RoPE rotation (STE across BF16 casts)
    dn0 = dy0 * cos + dy1 * sin
    dn1 = dy1 * cos - dy0 * sin

    w_ptr = tl.where(is_q, q_weight_ptr, k_weight_ptr) + 2 * pairs
    w0 = tl.load(w_ptr).to(tl.float32)
    w1 = tl.load(w_ptr + 1).to(tl.float32)

    sum_sq = tl.sum(x0 * x0, axis=1) + tl.sum(x1 * x1, axis=1)
    rstd = tl.rsqrt(sum_sq / HEAD_DIM + eps)[:, None]

    dw0 = tl.sum(tl.where(mask, dn0 * x0 * rstd, 0.0), axis=0)
    dw1 = tl.sum(tl.where(mask, dn1 * x1 * rstd, 0.0), axis=0)
    total_heads = NUM_Q_HEADS + NUM_KV_HEADS
    dw_base = dw_partial_ptr + (pid_t.to(tl.int64) * total_heads + head) * HEAD_DIM
    tl.store(dw_base + 2 * tl.arange(0, half), dw0)
    tl.store(dw_base + 2 * tl.arange(0, half) + 1, dw1)

    u0 = dn0 * w0
    u1 = dn1 * w1
    dot = (tl.sum(u0 * x0, axis=1) + tl.sum(u1 * x1, axis=1)) / HEAD_DIM
    c = (rstd * rstd * dot[:, None])
    dx0 = rstd * (u0 - x0 * c)
    dx1 = rstd * (u1 - x1 * c)

    in_ty = dq_in_ptr.dtype.element_ty
    dq_dst = dq_in_ptr + (tok64 * NUM_Q_HEADS + head) * HEAD_DIM + 2 * pairs
    dk_dst = dk_in_ptr + (tok64 * NUM_KV_HEADS + k_head) * HEAD_DIM + 2 * pairs
    tl.store(dq_dst, dx0.to(in_ty), mask=mask & is_q)
    tl.store(dq_dst + 1, dx1.to(in_ty), mask=mask & is_q)
    tl.store(dk_dst, dx0.to(in_ty), mask=mask & ~is_q)
    tl.store(dk_dst + 1, dx1.to(in_ty), mask=mask & ~is_q)


class _QKNormRoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        head_dim = q_weight.shape[0]
        q_flat = q.contiguous().view(-1, q.shape[-2] * head_dim)
        k_flat = k.contiguous().view(-1, k.shape[-2] * head_dim)
        num_tokens = q_flat.shape[0]
        num_q_heads = q.shape[-2]
        num_kv_heads = k.shape[-2]
        pos_flat = positions.contiguous().view(-1)

        q_out = torch.empty_like(q_flat)
        k_out = torch.empty_like(k_flat)
        if num_tokens > 0:
            block_t = 16
            grid = (triton.cdiv(num_tokens, block_t), num_q_heads + num_kv_heads)
            _qk_norm_rope_fwd_kernel[grid](
                q_flat,
                q_flat.stride(0),
                k_flat,
                k_flat.stride(0),
                pos_flat,
                q_weight,
                k_weight,
                cos_sin_cache,
                cos_sin_cache.stride(0),
                q_out,
                k_out,
                num_tokens,
                eps,
                NUM_Q_HEADS=num_q_heads,
                NUM_KV_HEADS=num_kv_heads,
                HEAD_DIM=head_dim,
                BLOCK_T=block_t,
                num_warps=4,
            )

        ctx.save_for_backward(q_flat, k_flat, pos_flat, q_weight, k_weight, cos_sin_cache)
        ctx.eps = eps
        ctx.q_shape = q.shape
        ctx.k_shape = k.shape
        ctx.num_q_heads = num_q_heads
        ctx.num_kv_heads = num_kv_heads
        return q_out.view(q.shape), k_out.view(k.shape)

    @staticmethod
    def backward(ctx, grad_q: torch.Tensor, grad_k: torch.Tensor):
        q_flat, k_flat, pos_flat, q_weight, k_weight, cos_sin_cache = ctx.saved_tensors
        head_dim = q_weight.shape[0]
        num_tokens = q_flat.shape[0]
        num_q_heads = ctx.num_q_heads
        num_kv_heads = ctx.num_kv_heads

        dq_flat = torch.empty_like(q_flat)
        dk_flat = torch.empty_like(k_flat)
        if num_tokens == 0:
            return (
                dq_flat.view(ctx.q_shape),
                dk_flat.view(ctx.k_shape),
                None,
                torch.zeros_like(q_weight),
                torch.zeros_like(k_weight),
                None,
                None,
            )

        block_t = 16
        num_t_blocks = triton.cdiv(num_tokens, block_t)
        total_heads = num_q_heads + num_kv_heads
        dw_partial = torch.empty(
            (num_t_blocks, total_heads, head_dim),
            device=q_flat.device,
            dtype=torch.float32,
        )
        gq_flat = grad_q.contiguous().view(num_tokens, num_q_heads * head_dim)
        gk_flat = grad_k.contiguous().view(num_tokens, num_kv_heads * head_dim)

        grid = (num_t_blocks, total_heads)
        _qk_norm_rope_bwd_kernel[grid](
            q_flat,
            q_flat.stride(0),
            k_flat,
            k_flat.stride(0),
            gq_flat,
            gk_flat,
            pos_flat,
            q_weight,
            k_weight,
            cos_sin_cache,
            cos_sin_cache.stride(0),
            dq_flat,
            dk_flat,
            dw_partial,
            num_tokens,
            ctx.eps,
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            BLOCK_T=block_t,
            num_warps=4,
        )
        dw_heads = dw_partial.sum(dim=0)
        dq_weight = dw_heads[:num_q_heads].sum(dim=0).to(q_weight.dtype)
        dk_weight = dw_heads[num_q_heads:].sum(dim=0).to(k_weight.dtype)
        return (
            dq_flat.view(ctx.q_shape),
            dk_flat.view(ctx.k_shape),
            None,
            dq_weight,
            dk_weight,
            None,
            None,
        )


def qk_norm_rope_split_torch(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch differentiable reference for ``qk_norm_rope_split``."""
    out_dtype = q.dtype
    head_dim = q_weight.shape[0]
    half = head_dim // 2

    def _norm_and_rope(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        w_f = w.float()
        rms = torch.sqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
        # Match forward cast point: BF16 after RMSNorm, with STE in backward
        normed_fp32 = x_f / rms * w_f
        normed_q = normed_fp32.to(out_dtype).float()
        normed = normed_fp32 + (normed_q - normed_fp32).detach()

        pos_flat = positions.contiguous().view(-1).long()
        cs = cos_sin_cache.index_select(0, pos_flat).float()
        cos = cs[:, :half].view(*x.shape[:-2], 1, half)
        sin = cs[:, half:].view(*x.shape[:-2], 1, half)

        n0 = normed[..., 0::2]
        n1 = normed[..., 1::2]
        r0 = n0 * cos - n1 * sin
        r1 = n1 * cos + n0 * sin
        rot = torch.stack((r0, r1), dim=-1).reshape_as(normed)
        rot_q = rot.to(out_dtype)
        return rot_q

    return _norm_and_rope(q, q_weight), _norm_and_rope(k, k_weight)


def qk_norm_rope_split(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    *,
    use_torch_ref: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable matched Triton Q/K RMSNorm + interleaved GPT-J RoPE on split Q, K."""
    if use_torch_ref or not q.is_cuda:
        return qk_norm_rope_split_torch(q, k, positions, q_weight, k_weight, eps, cos_sin_cache)
    return _QKNormRoPEFunction.apply(q, k, positions, q_weight, k_weight, cos_sin_cache, eps)


def qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    *,
    use_torch_ref: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact vLLM-signature wrapper over ``qk_norm_rope_split``."""
    head_dim = q_weight.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim
    q = qkv[:, :q_size].view(-1, num_q_heads, head_dim)
    k = qkv[:, q_size : q_size + kv_size].view(-1, num_kv_heads, head_dim)
    q_out, k_out = qk_norm_rope_split(
        q, k, positions, q_weight, k_weight, eps, cos_sin_cache, use_torch_ref=use_torch_ref
    )
    return q_out.reshape(-1, q_size), k_out.reshape(-1, kv_size)


@triton.jit
def _rms_norm_rows_fwd_kernel(
    x_ptr,
    x_stride,
    w_ptr,
    y_ptr,
    y_stride,
    dim,
    eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim
    x = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / dim + eps)
    y = (x * rstd * w).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + row * y_stride + cols, y, mask=mask)


@triton.jit
def _rms_norm_rows_bwd_kernel(
    x_ptr,
    x_stride,
    dy_ptr,
    dy_stride,
    w_ptr,
    dx_ptr,
    dx_stride,
    dw_partial_ptr,
    num_rows,
    dim,
    eps,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < dim
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros([BLOCK], dtype=tl.float32)
    row_start = pid * ROWS_PER_PROG
    for i in range(ROWS_PER_PROG):
        row = row_start + i
        if row < num_rows:
            r64 = row.to(tl.int64)
            x = tl.load(x_ptr + r64 * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + r64 * dy_stride + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / dim + eps)
            dw_acc += dy * x * rstd
            u = dy * w
            dot = tl.sum(u * x, axis=0) / dim
            dx = rstd * (u - x * (rstd * rstd * dot))
            tl.store(dx_ptr + r64 * dx_stride + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dw_partial_ptr + pid.to(tl.int64) * dim + cols, dw_acc, mask=mask)


class _RMSNormRowsFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        dim = weight.shape[0]
        x_2d = x.contiguous().view(-1, dim)
        num_rows = x_2d.shape[0]
        y_2d = torch.empty((num_rows, dim), device=x.device, dtype=out_dtype)
        if num_rows > 0:
            block = triton.next_power_of_2(dim)
            num_warps = 4 if block <= 512 else (8 if block <= 2048 else 16)
            _rms_norm_rows_fwd_kernel[(num_rows,)](
                x_2d,
                x_2d.stride(0),
                weight,
                y_2d,
                y_2d.stride(0),
                dim,
                eps,
                BLOCK=block,
                num_warps=num_warps,
            )
        ctx.save_for_backward(x_2d, weight)
        ctx.eps = eps
        ctx.orig_shape = x.shape
        return y_2d.view(x.shape)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        dim = weight.shape[0]
        num_rows = x_2d.shape[0]
        dx_2d = torch.empty_like(x_2d)
        if num_rows == 0:
            return dx_2d.view(ctx.orig_shape), torch.zeros_like(weight), None, None
        dy_2d = grad_y.contiguous().view(num_rows, dim)
        rows_per_prog = 8
        num_progs = triton.cdiv(num_rows, rows_per_prog)
        dw_partial = torch.empty((num_progs, dim), device=x_2d.device, dtype=torch.float32)
        block = triton.next_power_of_2(dim)
        num_warps = 4 if block <= 512 else (8 if block <= 2048 else 16)
        _rms_norm_rows_bwd_kernel[(num_progs,)](
            x_2d,
            x_2d.stride(0),
            dy_2d,
            dy_2d.stride(0),
            weight,
            dx_2d,
            dx_2d.stride(0),
            dw_partial,
            num_rows,
            dim,
            ctx.eps,
            ROWS_PER_PROG=rows_per_prog,
            BLOCK=block,
            num_warps=num_warps,
        )
        dw = dw_partial.sum(dim=0).to(weight.dtype)
        return dx_2d.view(ctx.orig_shape), dw, None, None


def rms_norm_to_dtype_torch(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """Exact pure-PyTorch differentiable reference for ``rms_norm_to_dtype``."""
    x_f = x.float()
    rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
    return (x_f * rstd * weight.float()).to(out_dtype)


def rms_norm_to_dtype(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
    *,
    use_torch_ref: bool = False,
) -> torch.Tensor:
    """Differentiable Triton row-wise FP32 RMSNorm cast to ``out_dtype``."""
    if use_torch_ref or not x.is_cuda:
        return rms_norm_to_dtype_torch(x, weight, eps, out_dtype)
    return _RMSNormRowsFunction.apply(x, weight, eps, out_dtype)


def qk_norm_nope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    *,
    use_torch_ref: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Global NoPE layer per-head FP32 RMSNorm -> BF16 cast."""
    return (
        rms_norm_to_dtype(q, q_weight, eps, q.dtype, use_torch_ref=use_torch_ref),
        rms_norm_to_dtype(k, k_weight, eps, k.dtype, use_torch_ref=use_torch_ref),
    )


# ---------------------------------------------------------------------------
# 2. Matched Per-Expert RMSNorm + Routing Weight Product/Sum
# ---------------------------------------------------------------------------


@triton.jit
def _expert_rmsnorm_scale_fwd_kernel(
    rows_ptr,
    rows_stride,
    expert_ids_ptr,
    probs_ptr,
    scales_ptr,
    scales_stride,
    out_ptr,
    out_stride,
    hidden_size,
    eps,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    expert = tl.load(expert_ids_ptr + row).to(tl.int64)
    prob = tl.load(probs_ptr + row).to(tl.float32)
    x = tl.load(rows_ptr + row * rows_stride + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
    scale = tl.load(scales_ptr + expert * scales_stride + cols, mask=mask, other=0.0).to(tl.float32)
    normed = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
    weighted = normed * prob
    tl.store(out_ptr + row * out_stride + cols, weighted.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _expert_rmsnorm_scale_bwd_kernel(
    rows_ptr,
    rows_stride,
    dout_ptr,
    dout_stride,
    expert_ids_ptr,
    probs_ptr,
    scales_ptr,
    scales_stride,
    drows_ptr,
    drows_stride,
    dprobs_ptr,
    dscales_ptr,
    dscales_stride,
    hidden_size,
    eps,
    COMPUTE_DSCALES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    expert = tl.load(expert_ids_ptr + row).to(tl.int64)
    prob = tl.load(probs_ptr + row).to(tl.float32)
    x = tl.load(rows_ptr + row * rows_stride + cols, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + row * dout_stride + cols, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scales_ptr + expert * scales_stride + cols, mask=mask, other=0.0).to(tl.float32)

    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
    normed = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)

    dprob = tl.sum(dout * normed, axis=0)
    tl.store(dprobs_ptr + row, dprob)

    dn = dout * prob
    if COMPUTE_DSCALES:
        ds = dn * x * rstd
        tl.atomic_add(dscales_ptr + expert * dscales_stride + cols, ds, mask=mask)

    u = dn * scale
    dot = tl.sum(u * x, axis=0) / hidden_size
    dx = rstd * (u - x * (rstd * rstd * dot))
    tl.store(drows_ptr + row * drows_stride + cols, dx.to(drows_ptr.dtype.element_ty), mask=mask)


class _ExpertRMSNormScaleFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        rows: torch.Tensor,
        expert_ids: torch.Tensor,
        scales: torch.Tensor,
        probs: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        rows_c = rows.contiguous()
        probs_flat = probs.contiguous().view(-1)
        expert_ids_c = expert_ids.contiguous().view(-1)
        num_rows, hidden_size = rows_c.shape
        out = torch.empty((num_rows, hidden_size), device=rows.device, dtype=out_dtype)
        if num_rows > 0:
            block = triton.next_power_of_2(hidden_size)
            _expert_rmsnorm_scale_fwd_kernel[(num_rows,)](
                rows_c,
                rows_c.stride(0),
                expert_ids_c,
                probs_flat,
                scales,
                scales.stride(0),
                out,
                out.stride(0),
                hidden_size,
                eps,
                BLOCK=block,
                num_warps=8,
            )
        ctx.save_for_backward(rows_c, expert_ids_c, scales, probs_flat)
        ctx.eps = eps
        ctx.probs_shape = probs.shape
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows_c, expert_ids_c, scales, probs_flat = ctx.saved_tensors
        num_rows, hidden_size = rows_c.shape
        need_dscales = ctx.needs_input_grad[2]
        drows = torch.empty_like(rows_c)
        dprobs = torch.empty_like(probs_flat, dtype=torch.float32)
        dscales = torch.zeros_like(scales, dtype=torch.float32) if need_dscales else scales
        if num_rows > 0:
            dout_c = grad_out.contiguous()
            block = triton.next_power_of_2(hidden_size)
            _expert_rmsnorm_scale_bwd_kernel[(num_rows,)](
                rows_c,
                rows_c.stride(0),
                dout_c,
                dout_c.stride(0),
                expert_ids_c,
                probs_flat,
                scales,
                scales.stride(0),
                drows,
                drows.stride(0),
                dprobs,
                dscales,
                dscales.stride(0),
                hidden_size,
                ctx.eps,
                COMPUTE_DSCALES=need_dscales,
                BLOCK=block,
                num_warps=8,
            )
        return (
            drows,
            None,
            dscales.to(scales.dtype) if need_dscales else None,
            dprobs.to(probs_flat.dtype).view(ctx.probs_shape),
            None,
            None,
        )


def build_permuted_expert_ids(tokens_per_expert: torch.Tensor | list[int], total_rows: int, device: torch.device) -> torch.Tensor:
    """Device-only construction of ``[total_rows]`` local expert indices from ``tokens_per_expert``."""
    if total_rows == 0:
        return torch.empty((0,), device=device, dtype=torch.int32)
    if not isinstance(tokens_per_expert, torch.Tensor):
        tpe = torch.tensor(tokens_per_expert, device=device, dtype=torch.int64)
    else:
        tpe = tokens_per_expert.to(device=device, dtype=torch.int64)
    ends = torch.cumsum(tpe, dim=0)
    row_idx = torch.arange(total_rows, device=device, dtype=torch.int64)
    return torch.searchsorted(ends, row_idx, right=True).clamp(max=max(tpe.numel() - 1, 0)).to(torch.int32)


def expert_rmsnorm_scale_torch(
    rows: torch.Tensor,
    tokens_per_expert: torch.Tensor | list[int],
    scales: torch.Tensor,
    probs: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact pure-PyTorch differentiable reference for ``expert_rmsnorm_scale``."""
    if rows.shape[0] == 0:
        return torch.empty_like(rows, dtype=out_dtype)
    expert_ids = build_permuted_expert_ids(tokens_per_expert, rows.shape[0], rows.device).long()
    x_f = rows.float()
    rstd = torch.rsqrt(x_f.square().mean(dim=-1, keepdim=True) + eps)
    scale_rows = scales.float().index_select(0, expert_ids)
    normed_fp32 = x_f * rstd * scale_rows
    normed_q = normed_fp32.to(torch.bfloat16).float()
    normed = normed_fp32 + (normed_q - normed_fp32).detach()
    weighted = normed * probs.float().view(-1, 1)
    return weighted.to(out_dtype)


def expert_rmsnorm_scale(
    rows: torch.Tensor,
    tokens_per_expert: torch.Tensor | list[int],
    scales: torch.Tensor,
    probs: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype = torch.float32,
    *,
    use_torch_ref: bool = False,
) -> torch.Tensor:
    """Apply per-expert FP32 RMSNorm -> BF16 cast -> FP32 prob product on permuted expert segments.

    Note: In the Triton backward kernel, ``drows`` and ``dprobs`` are fully deterministic;
    ``dscales`` accumulates via FP32 ``tl.atomic_add`` only when ``scales.requires_grad=True``
    (skipped when ``scales`` is frozen, as under LoRA training).
    """
    if use_torch_ref or not rows.is_cuda:
        return expert_rmsnorm_scale_torch(rows, tokens_per_expert, scales, probs, eps, out_dtype=out_dtype)
    expert_ids = build_permuted_expert_ids(tokens_per_expert, rows.shape[0], rows.device)
    return _ExpertRMSNormScaleFunction.apply(rows, expert_ids, scales, probs, eps, out_dtype)


@triton.jit
def _expert_rmsnorm_weighted_sum_fwd_kernel(
    rows_ptr,
    rows_stride,
    permuted_idx_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    weights_ptr,
    scales_ptr,
    scales_stride,
    out_ptr,
    out_stride,
    hidden_size,
    eps,
    TOP_K: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for slot in range(TOP_K):
        row = tl.load(permuted_idx_ptr + token * TOP_K + slot)
        if row >= 0:
            expert = tl.load(topk_ids_ptr + token * TOP_K + slot)
            if HAS_EXPERT_MAP:
                expert = tl.load(expert_map_ptr + expert)
            expert = expert.to(tl.int64)
            x = tl.load(rows_ptr + row.to(tl.int64) * rows_stride + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
            scale = tl.load(scales_ptr + expert * scales_stride + cols, mask=mask, other=0.0).to(tl.float32)
            normed = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
            weight = tl.load(weights_ptr + token * TOP_K + slot).to(tl.float32)
            acc += normed * weight
    tl.store(out_ptr + token * out_stride + cols, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _expert_rmsnorm_weighted_sum_bwd_kernel(
    rows_ptr,
    rows_stride,
    dout_ptr,
    dout_stride,
    permuted_idx_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    weights_ptr,
    scales_ptr,
    scales_stride,
    drows_ptr,
    drows_stride,
    dweights_ptr,
    dscales_ptr,
    dscales_stride,
    hidden_size,
    eps,
    TOP_K: tl.constexpr,
    HAS_EXPERT_MAP: tl.constexpr,
    COMPUTE_DSCALES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    dout = tl.load(dout_ptr + token * dout_stride + cols, mask=mask, other=0.0).to(tl.float32)
    for slot in range(TOP_K):
        off = token * TOP_K + slot
        row = tl.load(permuted_idx_ptr + off)
        if row >= 0:
            expert = tl.load(topk_ids_ptr + off)
            if HAS_EXPERT_MAP:
                expert = tl.load(expert_map_ptr + expert)
            expert = expert.to(tl.int64)
            r64 = row.to(tl.int64)
            x = tl.load(rows_ptr + r64 * rows_stride + cols, mask=mask, other=0.0).to(tl.float32)
            scale = tl.load(scales_ptr + expert * scales_stride + cols, mask=mask, other=0.0).to(tl.float32)
            weight = tl.load(weights_ptr + off).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(x * x, axis=0) / hidden_size + eps)
            normed = (x * rstd * scale).to(tl.bfloat16).to(tl.float32)
            dw = tl.sum(dout * normed, axis=0)
            tl.store(dweights_ptr + off, dw)
            dn = dout * weight
            if COMPUTE_DSCALES:
                tl.atomic_add(dscales_ptr + expert * dscales_stride + cols, dn * x * rstd, mask=mask)
            u = dn * scale
            dot = tl.sum(u * x, axis=0) / hidden_size
            dx = rstd * (u - x * (rstd * rstd * dot))
            tl.store(drows_ptr + r64 * drows_stride + cols, dx.to(drows_ptr.dtype.element_ty), mask=mask)
        else:
            tl.store(dweights_ptr + off, 0.0)


class _ExpertRMSNormWeightedSumFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        rows: torch.Tensor,
        permuted_idx: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: Optional[torch.Tensor],
        weights: torch.Tensor,
        scales: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        rows_c = rows.contiguous()
        perm_c = permuted_idx.contiguous()
        topk_c = topk_ids.contiguous()
        weights_c = weights.contiguous()
        num_tokens, top_k = perm_c.shape
        hidden_size = rows_c.shape[-1]
        out = torch.zeros((num_tokens, hidden_size), device=rows.device, dtype=rows.dtype)
        if num_tokens > 0:
            block = triton.next_power_of_2(hidden_size)
            _expert_rmsnorm_weighted_sum_fwd_kernel[(num_tokens,)](
                rows_c,
                rows_c.stride(0),
                perm_c,
                topk_c,
                topk_c if expert_map is None else expert_map,
                weights_c,
                scales,
                scales.stride(0),
                out,
                out.stride(0),
                hidden_size,
                eps,
                TOP_K=top_k,
                HAS_EXPERT_MAP=expert_map is not None,
                BLOCK=block,
                num_warps=8,
            )
        ctx.save_for_backward(
            rows_c,
            perm_c,
            topk_c,
            torch.empty(0, device=rows.device) if expert_map is None else expert_map,
            weights_c,
            scales,
        )
        ctx.has_expert_map = expert_map is not None
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        rows_c, perm_c, topk_c, expert_map_saved, weights_c, scales = ctx.saved_tensors
        expert_map = expert_map_saved if ctx.has_expert_map else None
        num_tokens, top_k = perm_c.shape
        hidden_size = rows_c.shape[-1]
        need_dscales = ctx.needs_input_grad[5]
        drows = torch.zeros_like(rows_c)
        dweights = torch.zeros_like(weights_c, dtype=torch.float32)
        dscales = torch.zeros_like(scales, dtype=torch.float32) if need_dscales else scales
        if num_tokens > 0:
            dout_c = grad_out.contiguous()
            block = triton.next_power_of_2(hidden_size)
            _expert_rmsnorm_weighted_sum_bwd_kernel[(num_tokens,)](
                rows_c,
                rows_c.stride(0),
                dout_c,
                dout_c.stride(0),
                perm_c,
                topk_c,
                topk_c if expert_map is None else expert_map,
                weights_c,
                scales,
                scales.stride(0),
                drows,
                drows.stride(0),
                dweights,
                dscales,
                dscales.stride(0),
                hidden_size,
                ctx.eps,
                TOP_K=top_k,
                HAS_EXPERT_MAP=expert_map is not None,
                COMPUTE_DSCALES=need_dscales,
                BLOCK=block,
                num_warps=8,
            )
        return (
            drows,
            None,
            None,
            None,
            dweights.to(weights_c.dtype),
            dscales.to(scales.dtype) if need_dscales else None,
            None,
        )


def expert_rmsnorm_weighted_sum_torch(
    rows: torch.Tensor,
    permuted_idx: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    weights: torch.Tensor,
    scales: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact pure-PyTorch differentiable reference for ``expert_rmsnorm_weighted_sum``."""
    num_tokens = permuted_idx.shape[0]
    hidden_size = rows.shape[-1]
    if num_tokens == 0:
        return torch.zeros((0, hidden_size), device=rows.device, dtype=rows.dtype)
    perm_long = permuted_idx.long()
    is_local = perm_long >= 0
    slots = topk_ids.long().clamp(min=0)
    if expert_map is not None:
        slots = expert_map.long()[slots].clamp(min=0)
    routes = rows[perm_long.clamp(min=0)].float()
    rstd = torch.rsqrt(routes.square().mean(dim=-1, keepdim=True) + eps)
    normed_fp32 = routes * rstd * scales.float()[slots]
    normed_q = normed_fp32.to(torch.bfloat16).float()
    normed = normed_fp32 + (normed_q - normed_fp32).detach()
    normed = normed.masked_fill(~is_local[..., None], 0.0)
    w = weights.float().masked_fill(~is_local, 0.0)
    return (normed * w[..., None]).sum(dim=1).to(rows.dtype)


def expert_rmsnorm_weighted_sum(
    rows: torch.Tensor,
    permuted_idx: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    weights: torch.Tensor,
    scales: torch.Tensor,
    eps: float,
    *,
    use_torch_ref: bool = False,
) -> torch.Tensor:
    """Differentiable route-major matched Triton ``expert_rmsnorm_weighted_sum``."""
    if use_torch_ref or not rows.is_cuda:
        return expert_rmsnorm_weighted_sum_torch(rows, permuted_idx, topk_ids, expert_map, weights, scales, eps)
    return _ExpertRMSNormWeightedSumFunction.apply(rows, permuted_idx, topk_ids, expert_map, weights, scales, eps)


# ---------------------------------------------------------------------------
# 3. Matched Sublayer Boundary Fused Residual + Sandwich/Next RMSNorm
# ---------------------------------------------------------------------------


def compute_ergo_residual_coefficients(scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Match ``ErgoResidual.process_weights_after_loading`` bit-for-bit in FP32 (autograd-safe)."""
    s = scale.float()
    sig = torch.sigmoid(s)
    # Guard untaken branches of torch.where so backward never sees d/dx sqrt(0) * 0 = NaN for large s.
    is_small = s < 1.0
    s_lo = torch.where(is_small, s, torch.zeros_like(s))
    s_hi = torch.where(is_small, torch.ones_like(s), s)
    sig_lo = torch.sigmoid(s_lo)
    sig_hi = torch.sigmoid(s_hi)
    res_coef = torch.where(
        is_small,
        torch.sqrt(1.0 - sig_lo * sig_lo),
        sig_hi * torch.sqrt(2.0 * torch.exp(-s_hi) + torch.exp(-2.0 * s_hi)),
    )
    return sig, res_coef


@triton.jit
def _residual_norm_fwd_kernel(
    branch_ptr,
    shared_ptr,
    shared_scale_ptr,
    post_weight_ptr,
    branch_coef_ptr,
    residual_coef_ptr,
    residual_ptr,
    next_weight_ptr,
    residual_out_ptr,
    next_input_ptr,
    hidden_size,
    eps,
    HAS_SHARED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    offs = row * hidden_size + cols
    branch = tl.load(branch_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SHARED:
        shared = tl.load(shared_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        shared_scale = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        rms = tl.sqrt(tl.sum(shared * shared, axis=0) / hidden_size + eps)
        shared = (shared / rms * shared_scale).to(tl.bfloat16).to(tl.float32)
        branch = (branch + shared).to(tl.bfloat16).to(tl.float32)
    post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_size + eps)
    branch = branch * rstd * post_weight
    residual = tl.load(residual_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    residual = branch_coef * branch + residual_coef * residual
    tl.store(residual_out_ptr + offs, residual, mask=mask)
    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    rstd_next = tl.rsqrt(tl.sum(residual * residual, axis=0) / hidden_size + eps)
    tl.store(
        next_input_ptr + offs,
        (residual * rstd_next * next_weight).to(next_input_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _residual_norm_bwd_kernel(
    branch_ptr,
    shared_ptr,
    shared_scale_ptr,
    post_weight_ptr,
    scale_param_ptr,
    branch_coef_ptr,
    residual_coef_ptr,
    residual_in_ptr,
    residual_out_ptr,
    next_weight_ptr,
    dres_out_ptr,
    dnext_in_ptr,
    dbranch_ptr,
    dshared_ptr,
    dres_in_ptr,
    dpost_w_part_ptr,
    dscale_part_ptr,
    dnext_w_part_ptr,
    dshared_s_part_ptr,
    num_rows,
    hidden_size,
    eps,
    HAS_SHARED: tl.constexpr,
    ROWS_PER_PROG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size

    post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    scale_s = tl.load(scale_param_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_SHARED:
        shared_scale = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        shared_scale = tl.zeros([BLOCK], dtype=tl.float32)

    # Numerically stable derivatives of branch_coef=sigmoid(s) and residual_coef=sqrt(1-sigmoid(s)^2):
    #   dp/ds = p * (1 - p)
    #   dq/ds = -p^2 * sqrt((1 - p) / (1 + p)) = -p^2 / sqrt(1 + 2 * exp(s))
    one_minus_p = tl.sigmoid(-scale_s)
    dp_ds = branch_coef * one_minus_p
    inv_sqrt_1_plus_2es = tl.where(
        scale_s < 20.0,
        tl.rsqrt(1.0 + 2.0 * tl.exp(scale_s)),
        tl.exp(-0.5 * scale_s) * 0.7071067811865475,
    )
    dq_ds = -(branch_coef * branch_coef) * inv_sqrt_1_plus_2es

    acc_dpost_w = tl.zeros([BLOCK], dtype=tl.float32)
    acc_dscale = tl.zeros([BLOCK], dtype=tl.float32)
    acc_dnext_w = tl.zeros([BLOCK], dtype=tl.float32)
    acc_dshared_s = tl.zeros([BLOCK], dtype=tl.float32)

    row_start = pid * ROWS_PER_PROG
    for i in range(ROWS_PER_PROG):
        row = row_start + i
        if row < num_rows:
            offs = row.to(tl.int64) * hidden_size + cols
            res_out = tl.load(residual_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dres_out = tl.load(dres_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dnext = tl.load(dnext_in_ptr + offs, mask=mask, other=0.0).to(tl.float32)

            # 1) Backprop next_input = bf16(res_out * rstd_next * next_weight)
            rstd_next = tl.rsqrt(tl.sum(res_out * res_out, axis=0) / hidden_size + eps)
            acc_dnext_w += dnext * res_out * rstd_next
            u_next = dnext * next_weight
            dot_next = tl.sum(u_next * res_out, axis=0) / hidden_size
            d_res_total = dres_out + rstd_next * (u_next - res_out * (rstd_next * rstd_next * dot_next))

            # Reconstruct forward branch & shared intermediates
            branch_raw = tl.load(branch_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SHARED:
                sh_raw = tl.load(shared_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                rstd_sh = tl.rsqrt(tl.sum(sh_raw * sh_raw, axis=0) / hidden_size + eps)
                sh_norm = (sh_raw * rstd_sh * shared_scale).to(tl.bfloat16).to(tl.float32)
                b_comb = (branch_raw + sh_norm).to(tl.bfloat16).to(tl.float32)
            else:
                sh_raw = tl.zeros([BLOCK], dtype=tl.float32)
                rstd_sh = 0.0
                b_comb = branch_raw

            rstd_post = tl.rsqrt(tl.sum(b_comb * b_comb, axis=0) / hidden_size + eps)
            b_post = b_comb * rstd_post * post_weight
            res_in = tl.load(residual_in_ptr + offs, mask=mask, other=0.0).to(tl.float32)

            # 2) Backprop res_out = branch_coef * b_post + residual_coef * res_in
            tl.store(dres_in_ptr + offs, d_res_total * residual_coef, mask=mask)
            acc_dscale += d_res_total * (dp_ds * b_post + dq_ds * res_in)
            d_b_post = d_res_total * branch_coef

            # 3) Backprop b_post = b_comb * rstd_post * post_weight
            acc_dpost_w += d_b_post * b_comb * rstd_post
            u_post = d_b_post * post_weight
            dot_post = tl.sum(u_post * b_comb, axis=0) / hidden_size
            d_b_comb = rstd_post * (u_post - b_comb * (rstd_post * rstd_post * dot_post))

            tl.store(dbranch_ptr + offs, d_b_comb.to(dbranch_ptr.dtype.element_ty), mask=mask)

            # 4) Backprop shared RMSNorm if present
            if HAS_SHARED:
                acc_dshared_s += d_b_comb * sh_raw * rstd_sh
                u_sh = d_b_comb * shared_scale
                dot_sh = tl.sum(u_sh * sh_raw, axis=0) / hidden_size
                d_sh = rstd_sh * (u_sh - sh_raw * (rstd_sh * rstd_sh * dot_sh))
                tl.store(dshared_ptr + offs, d_sh.to(dshared_ptr.dtype.element_ty), mask=mask)

    part_offs = pid.to(tl.int64) * hidden_size + cols
    tl.store(dpost_w_part_ptr + part_offs, acc_dpost_w, mask=mask)
    tl.store(dscale_part_ptr + part_offs, acc_dscale, mask=mask)
    tl.store(dnext_w_part_ptr + part_offs, acc_dnext_w, mask=mask)
    if HAS_SHARED:
        tl.store(dshared_s_part_ptr + part_offs, acc_dshared_s, mask=mask)


class _ResidualNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        branch: torch.Tensor,
        residual: torch.Tensor,
        post_weight: torch.Tensor,
        residual_scale_param: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        shared: Optional[torch.Tensor],
        shared_scale: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = branch.shape
        hidden_size = orig_shape[-1]
        branch_2d = branch.contiguous().view(-1, hidden_size)
        residual_2d = residual.float().contiguous().view(-1, hidden_size)
        shared_2d = None if shared is None else shared.contiguous().view(-1, hidden_size)
        num_rows = branch_2d.shape[0]

        branch_coef, residual_coef = compute_ergo_residual_coefficients(residual_scale_param)
        residual_out = torch.empty_like(residual_2d, dtype=torch.float32)
        next_input = torch.empty_like(branch_2d)

        if num_rows > 0:
            block = triton.next_power_of_2(hidden_size)
            _residual_norm_fwd_kernel[(num_rows,)](
                branch_2d,
                branch_2d if shared_2d is None else shared_2d,
                post_weight if shared_scale is None else shared_scale,
                post_weight,
                branch_coef,
                residual_coef,
                residual_2d,
                next_weight,
                residual_out,
                next_input,
                hidden_size,
                eps,
                HAS_SHARED=shared_2d is not None,
                BLOCK=block,
                num_warps=16,
            )

        ctx.has_shared = shared_2d is not None
        ctx.eps = eps
        ctx.orig_shape = orig_shape
        ctx.residual_dtype = residual.dtype
        empty = torch.empty(0, device=branch.device)
        ctx.save_for_backward(
            branch_2d,
            empty if shared_2d is None else shared_2d,
            empty if shared_scale is None else shared_scale,
            post_weight,
            residual_scale_param,
            branch_coef,
            residual_coef,
            residual_2d,
            residual_out,
            next_weight,
        )
        return residual_out.view(orig_shape), next_input.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_residual_out: Optional[torch.Tensor], grad_next_input: Optional[torch.Tensor]):
        (
            branch_2d,
            shared_saved,
            shared_scale_saved,
            post_weight,
            scale_param,
            branch_coef,
            residual_coef,
            residual_in_2d,
            residual_out_2d,
            next_weight,
        ) = ctx.saved_tensors
        has_shared = ctx.has_shared
        num_rows, hidden_size = branch_2d.shape

        dbranch = torch.empty_like(branch_2d)
        dres_in = torch.empty_like(residual_in_2d, dtype=torch.float32)
        dshared = torch.empty_like(shared_saved) if has_shared else None

        if num_rows == 0:
            return (
                dbranch.view(ctx.orig_shape),
                dres_in.to(ctx.residual_dtype).view(ctx.orig_shape),
                torch.zeros_like(post_weight),
                torch.zeros_like(scale_param),
                torch.zeros_like(next_weight),
                None,
                dshared.view(ctx.orig_shape) if has_shared else None,
                torch.zeros_like(shared_scale_saved) if has_shared else None,
            )

        dres_out_2d = (
            torch.zeros_like(residual_out_2d)
            if grad_residual_out is None
            else grad_residual_out.float().contiguous().view(num_rows, hidden_size)
        )
        dnext_2d = (
            torch.zeros_like(branch_2d)
            if grad_next_input is None
            else grad_next_input.contiguous().view(num_rows, hidden_size)
        )

        rows_per_prog = 8
        num_progs = triton.cdiv(num_rows, rows_per_prog)
        dpost_part = torch.empty((num_progs, hidden_size), device=branch_2d.device, dtype=torch.float32)
        dscale_part = torch.empty((num_progs, hidden_size), device=branch_2d.device, dtype=torch.float32)
        dnext_w_part = torch.empty((num_progs, hidden_size), device=branch_2d.device, dtype=torch.float32)
        dshared_s_part = (
            torch.empty((num_progs, hidden_size), device=branch_2d.device, dtype=torch.float32)
            if has_shared
            else dpost_part
        )

        block = triton.next_power_of_2(hidden_size)
        _residual_norm_bwd_kernel[(num_progs,)](
            branch_2d,
            branch_2d if not has_shared else shared_saved,
            post_weight if not has_shared else shared_scale_saved,
            post_weight,
            scale_param,
            branch_coef,
            residual_coef,
            residual_in_2d,
            residual_out_2d,
            next_weight,
            dres_out_2d,
            dnext_2d,
            dbranch,
            dbranch if not has_shared else dshared,
            dres_in,
            dpost_part,
            dscale_part,
            dnext_w_part,
            dshared_s_part,
            num_rows,
            hidden_size,
            ctx.eps,
            HAS_SHARED=has_shared,
            ROWS_PER_PROG=rows_per_prog,
            BLOCK=block,
            num_warps=16,
        )

        return (
            dbranch.view(ctx.orig_shape),
            dres_in.to(ctx.residual_dtype).view(ctx.orig_shape),
            dpost_part.sum(dim=0).to(post_weight.dtype),
            dscale_part.sum(dim=0).to(scale_param.dtype),
            dnext_w_part.sum(dim=0).to(next_weight.dtype),
            None,
            dshared.view(ctx.orig_shape) if has_shared else None,
            dshared_s_part.sum(dim=0).to(shared_scale_saved.dtype) if has_shared else None,
        )


def residual_norm_torch(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    residual_scale_param: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: Optional[torch.Tensor] = None,
    shared_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch differentiable reference for ``residual_norm``."""
    out_dtype = branch.dtype
    b = branch.float()
    if shared is not None:
        assert shared_scale is not None
        sh = shared.float()
        rms_sh = torch.sqrt(sh.square().mean(dim=-1, keepdim=True) + eps)
        sh_norm_fp32 = sh / rms_sh * shared_scale.float()
        sh_norm_q = sh_norm_fp32.to(torch.bfloat16).float()
        sh_norm = sh_norm_fp32 + (sh_norm_q - sh_norm_fp32).detach()
        b_sum_fp32 = b + sh_norm
        b_sum_q = b_sum_fp32.to(torch.bfloat16).float()
        b = b_sum_fp32 + (b_sum_q - b_sum_fp32).detach()

    rstd_post = torch.rsqrt(b.square().mean(dim=-1, keepdim=True) + eps)
    b_post = b * rstd_post * post_weight.float()
    branch_coef, residual_coef = compute_ergo_residual_coefficients(residual_scale_param)
    res_out = branch_coef * b_post + residual_coef * residual.float()
    rstd_next = torch.rsqrt(res_out.square().mean(dim=-1, keepdim=True) + eps)
    next_in = (res_out * rstd_next * next_weight.float()).to(out_dtype)
    return res_out, next_in


def residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    residual_scale_param: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: Optional[torch.Tensor] = None,
    shared_scale: Optional[torch.Tensor] = None,
    *,
    use_torch_ref: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable matched Triton ``residual_norm`` (returns FP32 residual, BF16 next_input)."""
    if use_torch_ref or not branch.is_cuda:
        return residual_norm_torch(
            branch, residual, post_weight, residual_scale_param, next_weight, eps, shared=shared, shared_scale=shared_scale
        )
    return _ResidualNormFunction.apply(
        branch,
        residual,
        post_weight,
        residual_scale_param,
        next_weight,
        eps,
        shared,
        shared_scale,
    )
