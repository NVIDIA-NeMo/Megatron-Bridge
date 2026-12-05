# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo model modules on top of Megatron-Core ``GPTModel``.

Preserves Ergo-1's exact numerical and parameter contracts:
  * FP32 residual stream across all decoder layers, rounded to BF16 only at projection inputs;
  * FP32 token embeddings, RMSNorm weights, residual gate scales, router gate/bias, and
    per-expert / shared-expert output RMSNorm scales (all marked ``keep_in_fp32`` so they
    survive ``Float16Module`` and round-trip losslessly);
  * Matched Triton ``qk_norm_rope`` on local SWA layers and ``qk_norm_nope`` (+ optional
    ``fp8_kv_ste``) on global NoPE layers;
  * Unweighted ``ReLU^2`` + ``linear_fc2`` + matched Triton ``expert_rmsnorm_scale`` before
    cross-EP token combine;
  * Matched Triton ``residual_norm`` at every attention and FFN sublayer boundary;
  * R3 (Rollout Routing Replay) context hook keyed by 0-indexed absolute ``layer_id``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import threading
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core import parallel_state, tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedStateDict, ShardedTensor
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelGroupedLinear,
    TEColumnParallelLinear,
    TEDotProductAttention,
    TERowParallelGroupedLinear,
    TERowParallelLinear,
)
from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules, TEGroupedMLP
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.router_replay import RouterReplayAction
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    make_sharded_tensors_for_checkpoint,
)
from megatron.core.typed_torch import apply_module
from megatron.core.utils import get_tensor_model_parallel_group_if_none

from megatron.bridge.models.ergo.ergo_config import ErgoTransformerConfig, validate_ergo_config
from megatron.bridge.models.ergo.ergo_ops import (
    build_ergo_cos_sin_cache,
    expert_rmsnorm_scale,
    fp8_kv_ste,
    mxfp8_act_ste,
    qk_norm_nope,
    qk_norm_rope_split,
    residual_norm,
    rms_norm_to_dtype,
)

if TYPE_CHECKING:
    from megatron.core.packed_seq_params import PackedSeqParams


# ---------------------------------------------------------------------------
# R3 (Rollout Routing Replay) thread-local context
# ---------------------------------------------------------------------------

_R3_TLS = threading.local()
_R3_UNSET_LAYER_SENTINEL = -2


@contextlib.contextmanager
def ergo_r3_routing_replay_context(
    routed_experts: Optional[torch.Tensor | dict[int, torch.Tensor]],
):
    """Replay rollout expert IDs in ``ErgoTopKRouter``.

    Args:
        routed_experts: Either a ``[num_local_tokens, num_layers, top_k]`` int tensor
            indexed by 0-based ``layer_id`` (layer 0 dense slot ignored, MoE layers
            read ``routed_experts[:, layer_id, :]``) or a ``dict[layer_id, Tensor]``
            mapping 0-based ``layer_id`` to ``[num_local_tokens, top_k]``.
    """
    prev = getattr(_R3_TLS, "routed_experts", None)
    _R3_TLS.routed_experts = routed_experts
    try:
        yield
    finally:
        _R3_TLS.routed_experts = prev


def _pack_active_r3_for_checkpoint(num_layers: int, device: torch.device) -> Optional[torch.Tensor]:
    """Convert active ``ergo_r3_routing_replay_context`` into a checkpointable int tensor."""
    active = getattr(_R3_TLS, "routed_experts", None)
    if active is None:
        return None
    if isinstance(active, torch.Tensor):
        return active.detach().to(device=device)
    if isinstance(active, dict):
        if not active:
            return None
        sample = next(iter(active.values()))
        max_lid = max(int(k) for k in active.keys())
        total_layers = max(num_layers, max_lid + 1)
        packed = torch.full(
            (sample.shape[0], total_layers, sample.shape[1]),
            _R3_UNSET_LAYER_SENTINEL,
            device=device,
            dtype=torch.int64,
        )
        for lid, ids in active.items():
            packed[:, int(lid), :] = ids.detach().to(device=device, dtype=torch.int64)
        return packed
    raise TypeError(f"Unsupported R3 routed_experts type: {type(active).__name__}")


def _unpack_ergo_rotary_carrier(
    rotary_pos_emb: Any,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Unpack Ergo's ``(position_ids, r3_tensor)`` checkpoint carrier from ``rotary_pos_emb``."""
    if not isinstance(rotary_pos_emb, (tuple, list)) or len(rotary_pos_emb) != 2:
        return None, None
    pos_slot, r3_slot = rotary_pos_emb
    if isinstance(pos_slot, torch.Tensor) and pos_slot.is_floating_point():
        return None, None
    if isinstance(r3_slot, torch.Tensor) and r3_slot.is_floating_point():
        return None, None
    return pos_slot, r3_slot


def install_ergo_preprocess_hook(model: nn.Module) -> None:
    """Bind ``position_ids`` and active R3 replay tensors into ``rotary_pos_emb`` 2-tuple carrier.

    Megatron-Core's ``checkpointed_forward`` unpacks 2-tuple ``rotary_pos_emb`` into
    per-invocation ``CheckpointFunction`` saved tensors and re-packs them on backward
    recomputation, making both SBH ``position_ids`` and multi-microbatch R3 routing replay
    100% activation-checkpoint safe in any backward order (FIFO, LIFO, or 1F1B).
    """
    orig_preprocess = getattr(model, "_preprocess", None)
    if orig_preprocess is None or getattr(orig_preprocess, "_ergo_hook_installed", False):
        return
    num_layers = int(getattr(getattr(model, "config", None), "num_layers", 0) or 0)

    @functools.wraps(orig_preprocess)
    def _ergo_preprocess(*args: Any, **kwargs: Any):
        preproc_output = orig_preprocess(*args, **kwargs)
        pos_ids = kwargs.get("position_ids", args[1] if len(args) > 1 else None)
        packed = kwargs.get("packed_seq_params", args[4] if len(args) > 4 else None)
        decoder_input = preproc_output[0]
        device = decoder_input.device if isinstance(decoder_input, torch.Tensor) else torch.device("cpu")

        if packed is not None and getattr(packed, "qkv_format", None) == "thd":
            pos_carrier = None
        elif isinstance(pos_ids, torch.Tensor):
            pos_carrier = pos_ids.detach().to(device=device, dtype=torch.int64)
        else:
            pos_carrier = None

        r3_carrier = _pack_active_r3_for_checkpoint(num_layers=num_layers, device=device)
        carrier = (pos_carrier, r3_carrier) if (pos_carrier is not None or r3_carrier is not None) else None

        out_list = list(preproc_output)
        out_list[1] = carrier
        return tuple(out_list)

    _ergo_preprocess._ergo_hook_installed = True  # type: ignore[attr-defined]
    model._preprocess = _ergo_preprocess  # type: ignore[method-assign]


def get_active_r3_layer_topk_ids(layer_id: int) -> Optional[torch.Tensor]:
    """Return ``[num_local_tokens, top_k]`` replay expert IDs for 0-based ``layer_id``, if active."""
    active = getattr(_R3_TLS, "routed_experts", None)
    if active is None:
        return None
    if isinstance(active, dict):
        return active.get(layer_id)
    if isinstance(active, torch.Tensor):
        if active.ndim != 3 or layer_id >= active.shape[1]:
            raise ValueError(
                f"Expected 3D R3 routed_experts [T, num_layers, top_k] covering layer_id={layer_id}, "
                f"got shape {tuple(active.shape)}."
            )
        layer_slice = active[:, layer_id, :]
        if layer_slice.numel() > 0 and bool((layer_slice == _R3_UNSET_LAYER_SENTINEL).all().item()):
            return None
        return layer_slice
    raise TypeError(f"Unsupported R3 routed_experts type: {type(active).__name__}")


# ---------------------------------------------------------------------------
# FP32 Norms, Residual Scales, Embedding, and Output Layer
# ---------------------------------------------------------------------------


def ergo_squared_relu(x: torch.Tensor) -> torch.Tensor:
    """Match vLLM ``_relu2``: ``F.relu(x.float()).square().to(x.dtype)``."""
    return F.relu(x.float()).square().to(x.dtype)


class ErgoRMSNorm(MegatronModule):
    """FP32-weight RMSNorm returning BF16 activations via matched Triton ``rms_norm_to_dtype``."""

    def __init__(
        self,
        config: ErgoTransformerConfig,
        hidden_size: int,
        eps: float = 1e-12,
        **kwargs: Any,
    ) -> None:
        super().__init__(config=config)
        self.hidden_size = hidden_size
        self.eps = eps
        device = (
            torch.device("cpu")
            if config.use_cpu_initialization or not torch.cuda.is_available()
            else torch.cuda.current_device()
        )
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32, device=device))
        setattr(self.weight, "sequence_parallel", bool(config.sequence_parallel and hidden_size == config.hidden_size))
        mark_keep_in_fp32(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm_to_dtype(
            x,
            self.weight,
            self.eps,
            torch.bfloat16,
            use_torch_ref=getattr(self.config, "ergo_use_torch_ops", False),
        )

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: Tuple[Tuple[int, int, int], ...] = (),
        metadata: Optional[dict] = None,
    ) -> ShardedStateDict:
        state_dict = self.state_dict(prefix="", keep_vars=True)
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        return make_sharded_tensors_for_checkpoint(
            state_dict,
            prefix,
            {},
            sharded_offsets,
            tp_group=get_tensor_model_parallel_group_if_none(None),
            dp_cp_group=metadata["dp_cp_group"],
        )


class ErgoResidual(MegatronModule):
    """FP32 variance-preserving residual gate parameter ``scale`` (``[hidden_size]``)."""

    def __init__(self, config: ErgoTransformerConfig, hidden_size: int) -> None:
        super().__init__(config=config)
        device = (
            torch.device("cpu")
            if config.use_cpu_initialization or not torch.cuda.is_available()
            else torch.cuda.current_device()
        )
        self.scale = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32, device=device))
        setattr(self.scale, "sequence_parallel", bool(config.sequence_parallel))
        mark_keep_in_fp32(self.scale)

    def sharded_state_dict(
        self,
        prefix: str = "",
        sharded_offsets: Tuple[Tuple[int, int, int], ...] = (),
        metadata: Optional[dict] = None,
    ) -> ShardedStateDict:
        state_dict = self.state_dict(prefix="", keep_vars=True)
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        return make_sharded_tensors_for_checkpoint(
            state_dict,
            prefix,
            {},
            sharded_offsets,
            tp_group=get_tensor_model_parallel_group_if_none(None),
            dp_cp_group=metadata["dp_cp_group"],
        )


def mark_ergo_embedding_fp32(embedding: LanguageModelEmbedding) -> None:
    """Keep ``tok_embeddings.weight`` in FP32 and emit FP32 residual stream states."""
    weight = embedding.word_embeddings.weight
    weight.data = weight.data.to(dtype=torch.float32)
    mark_keep_in_fp32(weight)

    orig_forward = embedding.forward

    @functools.wraps(orig_forward)
    def _fp32_embedding_forward(*args: Any, **kwargs: Any) -> torch.Tensor:
        out = orig_forward(*args, **kwargs)
        return out.float()

    embedding.forward = _fp32_embedding_forward  # type: ignore[method-assign]


class ErgoOutputLayer(tensor_parallel.ColumnParallelLinear):
    """BF16 ``output_layer`` accumulating ``bf16 @ bf16.T`` directly into FP32 logits."""

    def forward(
        self,
        input_: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        runtime_gather_output: Optional[bool] = None,
        output_dtype: Optional[torch.dtype] = None,
        *args: Any,
        **kwargs: Any,
    ):
        w = weight if weight is not None else self.weight
        inp = input_.to(w.dtype)
        # On CUDA, pass out_dtype=torch.float32 into cuBLASLt / TE general_gemm so
        # bf16 @ bf16.T accumulates directly into FP32 logits without BF16 logit rounding.
        gemm_out_dtype = output_dtype
        if gemm_out_dtype is None and inp.is_cuda:
            gemm_out_dtype = torch.float32
        out, bias = super().forward(
            inp,
            weight=weight,
            runtime_gather_output=runtime_gather_output,
            output_dtype=gemm_out_dtype,
            *args,
            **kwargs,
        )
        return out.float(), bias


# ---------------------------------------------------------------------------
# Ergo Attention: Local SWA + Matched Triton Q/K Norm + GPT-J RoPE vs Global NoPE
# ---------------------------------------------------------------------------


def _compute_token_positions(
    seq_len_dim: int,
    batch_size: int,
    *,
    sequence_parallel: bool,
    tp_group: Optional[torch.distributed.ProcessGroup],
    cp_group: Optional[torch.distributed.ProcessGroup],
    packed_seq_params: Optional["PackedSeqParams"],
    position_ids: Optional[torch.Tensor],
    sequence_len_offset: Optional[int | torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Compute flat ``[num_local_tokens]`` int64 positions and an upper bound on max position."""
    del sequence_parallel, tp_group
    cp_size = cp_group.size() if cp_group is not None else 1
    if cp_size > 1:
        raise NotImplementedError("Ergo qk_norm_rope_split requires context_parallel_size == 1.")

    if packed_seq_params is not None and packed_seq_params.qkv_format == "thd":
        cu = (
            packed_seq_params.cu_seqlens_q_padded
            if packed_seq_params.cu_seqlens_q_padded is not None
            else packed_seq_params.cu_seqlens_q
        ).to(device=device, dtype=torch.int64)
        total_tokens = seq_len_dim * batch_size
        tok = torch.arange(total_tokens, device=device, dtype=torch.int64)
        seq_idx = (torch.searchsorted(cu, tok, right=True) - 1).clamp(min=0, max=max(cu.numel() - 2, 0))
        pos = tok - cu[seq_idx]
        return pos, total_tokens

    if position_ids is not None:
        # position_ids is [b, s_full]; after linear_qkv, query is [s_full, b, np, hn].
        pos_sb = position_ids.to(device=device, dtype=torch.int64).transpose(0, 1).contiguous()
        if pos_sb.shape[0] == seq_len_dim and pos_sb.shape[1] == batch_size:
            max_pos = int(pos_sb.max().item()) + 1 if pos_sb.numel() > 0 else seq_len_dim
            return pos_sb.reshape(-1), max_pos

    pos_s = torch.arange(seq_len_dim, device=device, dtype=torch.int64)
    pos_sb = pos_s.unsqueeze(1).expand(seq_len_dim, batch_size)
    max_pos = seq_len_dim
    if sequence_len_offset is not None:
        if isinstance(sequence_len_offset, torch.Tensor):
            off = sequence_len_offset.to(device=device, dtype=torch.int64)
            if off.ndim == 0:
                pos_sb = pos_sb + off
                max_pos = seq_len_dim + int(off.item())
            else:
                pos_sb = pos_sb + off.view(1, -1)
                max_pos = seq_len_dim + int(off.max().item())
        else:
            pos_sb = pos_sb + int(sequence_len_offset)
            max_pos = seq_len_dim + int(sequence_len_offset)
    return pos_sb.reshape(-1), max_pos


class ErgoSelfAttention(SelfAttention):
    """Ergo SelfAttention running matched Triton ``qk_norm_rope_split`` / ``qk_norm_nope``."""

    _cos_sin_cache_map: dict[tuple[torch.device, int, float], torch.Tensor] = {}

    def __init__(self, config: ErgoTransformerConfig, submodules: SelfAttentionSubmodules, layer_number: int, **kwargs: Any) -> None:
        layer_id = layer_number - 1
        every_n = config.ergo_global_attention_every_n_layers
        is_local_layer = (layer_id + 1) % every_n != 0
        init_config = config
        if not is_local_layer and config.ergo_global_attention_scale is not None:
            head_dim = config.kv_channels or (config.hidden_size // config.num_attention_heads)
            init_config = dataclasses.replace(
                config,
                softmax_scale=(head_dim**-0.5) * float(config.ergo_global_attention_scale),
            )
        super().__init__(config=init_config, submodules=submodules, layer_number=layer_number, **kwargs)
        self.layer_id = layer_id
        self.is_local_layer = is_local_layer
        self._current_packed_seq_params: Optional["PackedSeqParams"] = None
        self._current_position_ids: Optional[torch.Tensor] = None
        self._current_sequence_len_offset: Optional[int | torch.Tensor] = None

    def _get_cos_sin_cache(self, max_needed_pos: int, device: torch.device) -> torch.Tensor:
        theta = float(getattr(self.config, "ergo_rope_theta", getattr(self.config, "rotary_base", 1_000_000.0)))
        head_dim = self.hidden_size_per_attention_head
        # Lazily size cache to power-of-2 >= max(4096, max_needed_pos), avoiding 512MB static table on short sequences.
        target_len = 4096
        while target_len < max_needed_pos:
            target_len *= 2
        max_pos_cfg = int(
            getattr(self.config, "ergo_max_position_embeddings", getattr(self.config, "max_position_embeddings", 1048576))
        )
        target_len = min(target_len, max(max_pos_cfg, max_needed_pos))
        key = (device, head_dim, theta)
        cached = self._cos_sin_cache_map.get(key)
        if cached is None or cached.shape[0] < target_len:
            cached = build_ergo_cos_sin_cache(target_len, head_dim, rope_theta=theta, device=device)
            self._cos_sin_cache_map[key] = cached
        return cached

    def get_query_key_value_tensors(
        self,
        hidden_states: torch.Tensor,
        key_value_states: Optional[torch.Tensor] = None,
        split_qkv: bool = True,
        output_gate: bool = False,
    ):
        assert split_qkv and not output_gate, "ErgoSelfAttention requires split_qkv=True and output_gate=False."
        mixed_qkv, _ = apply_module(self.linear_qkv)(hidden_states)

        new_tensor_shape = mixed_qkv.size()[:-1] + (
            self.num_query_groups_per_partition,
            (
                (self.num_attention_heads_per_partition // self.num_query_groups_per_partition + 2)
                * self.hidden_size_per_attention_head
            ),
        )
        mixed_qkv = mixed_qkv.view(*new_tensor_shape)

        split_arg_list = [
            (
                self.num_attention_heads_per_partition
                // self.num_query_groups_per_partition
                * self.hidden_size_per_attention_head
            ),
            self.hidden_size_per_attention_head,
            self.hidden_size_per_attention_head,
        ]
        query, key, value = torch.split(mixed_qkv, split_arg_list, dim=-1)
        leading = query.shape[:-2]
        query = query.reshape(*leading, -1, self.hidden_size_per_attention_head)
        key = key.reshape(*leading, -1, self.hidden_size_per_attention_head)
        value = value.reshape(*leading, -1, self.hidden_size_per_attention_head)

        eps = self.config.layernorm_epsilon
        use_torch_ref = getattr(self.config, "ergo_use_torch_ops", False)
        if self.is_local_layer:
            if query.ndim == 4:
                sq, b = query.size(0), query.size(1)
            else:
                sq, b = query.size(0), 1
            positions, max_needed_pos = _compute_token_positions(
                sq,
                b,
                sequence_parallel=self.config.sequence_parallel,
                tp_group=self.pg_collection.tp,
                cp_group=self.pg_collection.cp,
                packed_seq_params=self._current_packed_seq_params,
                position_ids=self._current_position_ids,
                sequence_len_offset=self._current_sequence_len_offset,
                device=query.device,
            )
            cos_sin = self._get_cos_sin_cache(max_needed_pos=max_needed_pos + 16, device=query.device)
            query, key = qk_norm_rope_split(
                query,
                key,
                positions,
                self.q_layernorm.weight,
                self.k_layernorm.weight,
                eps,
                cos_sin,
                use_torch_ref=use_torch_ref,
            )
        else:
            query, key = qk_norm_nope(
                query,
                key,
                self.q_layernorm.weight,
                self.k_layernorm.weight,
                eps,
                use_torch_ref=use_torch_ref,
            )
            if self.config.ergo_emulate_fp8_global_kv:
                key = fp8_kv_ste(key)
                value = fp8_kv_ste(value)

        return query, key, value

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        key_value_states: Optional[torch.Tensor] = None,
        inference_context: Any = None,
        rotary_pos_emb: Any = None,
        rotary_pos_cos: Optional[torch.Tensor] = None,
        rotary_pos_sin: Optional[torch.Tensor] = None,
        rotary_pos_cos_sin: Optional[torch.Tensor] = None,
        attention_bias: Optional[torch.Tensor] = None,
        packed_seq_params: Optional["PackedSeqParams"] = None,
        sequence_len_offset: Optional[int | torch.Tensor] = None,
        *,
        inference_params: Any = None,
        packed_sequence_cp_metadata: Any = None,
        position_ids: Optional[torch.Tensor] = None,
    ):
        # RoPE is fused inside get_query_key_value_tensors via qk_norm_rope_split;
        # suppress all MCore rotary arguments so super().forward never double-rotates.
        del rotary_pos_emb, rotary_pos_cos, rotary_pos_sin, rotary_pos_cos_sin
        self._current_packed_seq_params = packed_seq_params
        self._current_position_ids = position_ids
        self._current_sequence_len_offset = sequence_len_offset
        try:
            return super().forward(
                hidden_states,
                attention_mask,
                key_value_states=key_value_states,
                inference_context=inference_context,
                rotary_pos_emb=None,
                rotary_pos_cos=None,
                rotary_pos_sin=None,
                rotary_pos_cos_sin=None,
                attention_bias=attention_bias,
                packed_seq_params=packed_seq_params,
                sequence_len_offset=sequence_len_offset,
                inference_params=inference_params,
                packed_sequence_cp_metadata=packed_sequence_cp_metadata,
            )
        finally:
            self._current_packed_seq_params = None
            self._current_position_ids = None
            self._current_sequence_len_offset = None


# ---------------------------------------------------------------------------
# Ergo MoE Router (FP32 params + BF16-rounded FP32 GEMM + R3 Replay) & Experts
# ---------------------------------------------------------------------------


class _ErgoRouterGatingLinear(torch.autograd.Function):
    """Match vLLM ``torch.mm(x_bf16, gate_kernel_bf16.t(), out_dtype=torch.float32)``."""

    @staticmethod
    def forward(ctx, inp: torch.Tensor, weight_fp32: torch.Tensor) -> torch.Tensor:
        inp_bf16 = inp.to(torch.bfloat16)
        w_bf16 = weight_fp32.to(torch.bfloat16)
        ctx.save_for_backward(inp_bf16, w_bf16)
        ctx.inp_dtype = inp.dtype
        ctx.w_dtype = weight_fp32.dtype
        orig_shape = inp.shape
        with torch.autocast(device_type=inp.device.type, enabled=False):
            if inp.is_cuda:
                out = torch.mm(inp_bf16.view(-1, orig_shape[-1]), w_bf16.t(), out_dtype=torch.float32)
            else:
                out = torch.mm(inp_bf16.float().view(-1, orig_shape[-1]), w_bf16.float().t())
        return out.view(*orig_shape[:-1], -1)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        inp_bf16, w_bf16 = ctx.saved_tensors
        g_fp32 = grad_out.float().contiguous().view(-1, grad_out.shape[-1])
        x_fp32 = inp_bf16.float().view(-1, inp_bf16.shape[-1])
        with torch.autocast(device_type=inp_bf16.device.type, enabled=False):
            d_inp = torch.mm(g_fp32, w_bf16.float()).to(ctx.inp_dtype).view_as(inp_bf16)
            d_w = torch.mm(g_fp32.t(), x_fp32).to(ctx.w_dtype) if ctx.needs_input_grad[1] else None
        return d_inp, d_w


class ErgoTopKRouter(TopKRouter):
    """Ergo sigmoid top-k router with FP32 parameters, BF16-rounded FP32 GEMM, and R3 replay."""

    def __init__(self, config: ErgoTransformerConfig, *args: Any, **kwargs: Any) -> None:
        super().__init__(config, *args, **kwargs)
        self.frozen_expert_bias = True
        if hasattr(self, "expert_bias") and self.expert_bias is not None:
            if not isinstance(self.expert_bias, nn.Parameter):
                bias_data = self.expert_bias.data.to(dtype=torch.float32)
                if "expert_bias" in self._buffers:
                    del self._buffers["expert_bias"]
                self.expert_bias = nn.Parameter(bias_data, requires_grad=False)
            else:
                self.expert_bias.data = self.expert_bias.data.to(dtype=torch.float32)
                self.expert_bias.requires_grad_(False)
            setattr(self.expert_bias, "sequence_parallel", bool(config.sequence_parallel))
            mark_keep_in_fp32(self.expert_bias)

    def reset_parameters(self) -> None:
        super().reset_parameters()
        self.weight.data = self.weight.data.to(dtype=torch.float32)
        setattr(self.weight, "sequence_parallel", bool(self.config.sequence_parallel))
        mark_keep_in_fp32(self.weight)
        if getattr(self, "expert_bias", None) is not None and isinstance(self.expert_bias, torch.Tensor):
            self.expert_bias.data = self.expert_bias.data.to(dtype=torch.float32)
            mark_keep_in_fp32(self.expert_bias)

    def gating(self, input: torch.Tensor) -> torch.Tensor:
        if self.weight.device != input.device:
            self.weight.data = self.weight.data.to(device=input.device)
        if getattr(self, "expert_bias", None) is not None and self.expert_bias.device != input.device:
            self.expert_bias.data = self.expert_bias.data.to(device=input.device)
        return _ErgoRouterGatingLinear.apply(input, self.weight)

    def routing(
        self,
        logits: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del input_ids, kwargs
        layer_id = (self.layer_number or 1) - 1
        seq_shape = logits.shape[:-1]
        num_experts = logits.shape[-1]
        flat_logits = logits.view(-1, num_experts).float()
        num_tokens = flat_logits.shape[0]

        scores = torch.sigmoid(flat_logits)
        replay_ids = get_active_r3_layer_topk_ids(layer_id)
        mcore_rr = getattr(self, "router_replay", None)
        mcore_action = getattr(mcore_rr, "router_replay_action", None) if mcore_rr is not None else None
        if replay_ids is None and mcore_rr is not None:
            if mcore_action == RouterReplayAction.REPLAY_FORWARD:
                replay_ids = (
                    mcore_rr.call_topk_idx if mcore_rr.call_topk_idx is not None else mcore_rr.target_topk_idx
                )
            elif mcore_action == RouterReplayAction.REPLAY_BACKWARD:
                if mcore_rr.call_topk_idx is not None:
                    replay_ids = mcore_rr.call_topk_idx
                elif mcore_rr.replay_backward_list:
                    replay_ids = mcore_rr.replay_backward_list.pop(0)

        if replay_ids is not None:
            if replay_ids.shape[0] != num_tokens or replay_ids.shape[1] != self.topk:
                raise ValueError(
                    f"R3 replay_ids shape {tuple(replay_ids.shape)} does not match "
                    f"(num_tokens={num_tokens}, topk={self.topk}) at layer_id={layer_id}."
                )
            topk_idx = replay_ids.to(device=flat_logits.device, dtype=torch.int64)
            valid = topk_idx >= 0
            safe_idx = topk_idx.clamp(min=0, max=num_experts - 1)
            selected = torch.gather(scores, dim=1, index=safe_idx).masked_fill(~valid, 0.0)
        else:
            bias = self.expert_bias.float() if getattr(self, "expert_bias", None) is not None else 0.0
            _, topk_idx = torch.topk(scores + bias, k=self.topk, dim=1)
            if mcore_rr is not None and mcore_action == RouterReplayAction.RECORD:
                mcore_rr.record_indices(topk_idx)
            valid = torch.ones_like(topk_idx, dtype=torch.bool)
            safe_idx = topk_idx
            selected = torch.gather(scores, dim=1, index=safe_idx)

        denom = selected.sum(dim=1, keepdim=True).clamp(min=1e-20)
        scale = float(self.config.moe_router_topk_scaling_factor or 1.0)
        topk_probs = (selected / denom) * scale
        if padding_mask is not None:
            pad_flat = padding_mask.reshape(-1, 1).bool()
            topk_probs = topk_probs.masked_fill(pad_flat, 0.0)
            valid = valid & (~pad_flat)

        # Use out-of-place scatter_add so invalid (-1 -> clamped 0) slots add 0.0 / 0
        # and can never clobber a legitimate selection of expert 0 in the same row.
        probs = torch.zeros(
            (num_tokens, num_experts), device=flat_logits.device, dtype=torch.float32
        ).scatter_add(1, safe_idx, topk_probs.masked_fill(~valid, 0.0))

        routing_counts = torch.zeros(
            (num_tokens, num_experts), device=flat_logits.device, dtype=torch.int32
        ).scatter_add(1, safe_idx, valid.to(torch.int32))
        routing_map = routing_counts > 0
        return probs, routing_map


class ErgoTEGroupedMLP(TEGroupedMLP):
    """Ergo routed experts: unweighted ReLU^2 -> FC2 -> per-expert FP32 RMSNorm * probs."""

    def __init__(
        self,
        num_local_experts: int,
        config: ErgoTransformerConfig,
        submodules: GroupedMLPSubmodules,
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(
            num_local_experts=num_local_experts,
            config=config,
            submodules=submodules,
            pg_collection=pg_collection,
            name=name,
        )
        device = (
            torch.device("cpu")
            if config.use_cpu_initialization or not torch.cuda.is_available()
            else torch.cuda.current_device()
        )
        self.expert_output_norm_scale = nn.Parameter(
            torch.ones((num_local_experts, config.hidden_size), dtype=torch.float32, device=device)
        )
        setattr(self.expert_output_norm_scale, "allreduce", False)
        mark_keep_in_fp32(self.expert_output_norm_scale)

    def forward(
        self,
        permuted_local_hidden_states: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        permuted_probs: torch.Tensor,
        output_buffer: Optional[torch.Tensor] = None,
        grad_input_buffer: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        assert output_buffer is None and grad_input_buffer is None

        orig_tpe = tokens_per_expert
        orig_probs = permuted_probs
        unpadded_tpe = None

        if self._use_grouped_tensor:
            tpe_list = tokens_per_expert.tolist() if isinstance(tokens_per_expert, torch.Tensor) else list(tokens_per_expert)
            unpadded_tpe = tpe_list
            permuted_local_hidden_states, padded_tpe_list = self.quantization_padding(
                permuted_local_hidden_states, tpe_list
            )
            tokens_per_expert = torch.tensor(
                padded_tpe_list, dtype=torch.int64, device=permuted_local_hidden_states.device
            )
        elif isinstance(tokens_per_expert, torch.Tensor):
            tokens_per_expert = tokens_per_expert.tolist()

        fc1_in = (
            mxfp8_act_ste(permuted_local_hidden_states)
            if self.config.ergo_emulate_mxfp8_expert_act
            else permuted_local_hidden_states
        )
        fc1_out, bias_fc1 = apply_module(self.linear_fc1)(fc1_in, tokens_per_expert)
        if bias_fc1 is not None:
            fc1_out = fc1_out + bias_fc1

        # Unweighted ReLU^2! Multiplying permuted_probs before linear_fc2 would be cancelled by
        # scale-invariant per-expert RMSNorm after linear_fc2.
        act_out = ergo_squared_relu(fc1_out)
        fc2_in = mxfp8_act_ste(act_out) if self.config.ergo_emulate_mxfp8_expert_act else act_out

        fc2_out, bias_fc2 = apply_module(self.linear_fc2)(fc2_in, tokens_per_expert)
        if bias_fc2 is not None:
            fc2_out = self._apply_bias(fc2_out, bias_fc2, tokens_per_expert, torch.ones_like(fc2_out[:, :1]))

        if unpadded_tpe is not None:
            fc2_out = self.quantization_unpadding(fc2_out, unpadded_tpe)

        weighted_normed = expert_rmsnorm_scale(
            fc2_out,
            orig_tpe,
            self.expert_output_norm_scale,
            orig_probs,
            self.config.layernorm_epsilon,
            out_dtype=torch.float32,
            use_torch_ref=getattr(self.config, "ergo_use_torch_ops", False),
        )
        return weighted_normed, None

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        sharded_sd = super().sharded_state_dict(prefix=prefix, sharded_offsets=sharded_offsets, metadata=metadata)
        # expert_output_norm_scale [num_local_experts, hidden_size] is EP-sharded along its
        # axis 0 and replicated across expt_tp (self.tp_group) and expt_dp (self.dp_group).
        ep_size = self.ep_group.size() if self.ep_group is not None else 1
        ep_rank = self.ep_group.rank() if self.ep_group is not None else 0
        expt_tp_rank = self.tp_group.rank() if self.tp_group is not None else 0
        expt_dp_rank = self.dp_group.rank() if getattr(self, "dp_group", None) is not None else 0
        prepend_axis_num = len(sharded_offsets)
        ep_axis = prepend_axis_num
        norm_key = f"{prefix}expert_output_norm_scale"
        sharded_sd[norm_key] = ShardedTensor.from_rank_offsets(
            norm_key,
            self.expert_output_norm_scale,
            *sharded_offsets,
            (ep_axis, ep_rank, ep_size),
            replica_id=(0, expt_tp_rank, expt_dp_rank),
            prepend_axis_num=prepend_axis_num,
        )
        return sharded_sd


class ErgoMoELayer(MoELayer):
    """Ergo MoE layer keeping shared-expert output separate so ``residual_norm`` applies its norm."""

    def __init__(
        self,
        config: ErgoTransformerConfig,
        submodules: Optional[MoESubmodules] = None,
        layer_number: Optional[int] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            pg_collection=pg_collection,
            **kwargs,
        )
        device = (
            torch.device("cpu")
            if config.use_cpu_initialization or not torch.cuda.is_available()
            else torch.cuda.current_device()
        )
        self.shared_expert_output_norm_scale = nn.Parameter(
            torch.ones(config.hidden_size, dtype=torch.float32, device=device)
        )
        setattr(self.shared_expert_output_norm_scale, "sequence_parallel", bool(config.sequence_parallel))
        mark_keep_in_fp32(self.shared_expert_output_norm_scale)
        self._last_shared_output: Optional[torch.Tensor] = None

    def pop_shared_output(self) -> Optional[torch.Tensor]:
        out = self._last_shared_output
        self._last_shared_output = None
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
    ):
        probs, routing_map = self.route(hidden_states, padding_mask=padding_mask, input_ids=input_ids)

        shared_out = None
        if self.use_shared_expert and self.shared_experts is not None:
            raw_shared = apply_module(self.shared_experts)(hidden_states)
            shared_out = raw_shared[0] if isinstance(raw_shared, tuple) else raw_shared
            shared_out = shared_out.to(torch.bfloat16)

        # Dispatch -> ErgoTEGroupedMLP (returns FP32 weighted normed rows) -> Combine (sums in FP32)
        dispatched_input, probs_dispatched = self.token_dispatcher.dispatch_preprocess(
            hidden_states, routing_map, probs
        )
        dispatched_input, probs_dispatched = self.token_dispatcher.token_dispatch(
            dispatched_input, probs_dispatched
        )
        dispatched_input, tokens_per_expert, permuted_probs = self.token_dispatcher.dispatch_postprocess(
            dispatched_input, probs_dispatched
        )

        expert_output, _ = apply_module(self.experts)(
            dispatched_input, tokens_per_expert, permuted_probs
        )

        combined = self.token_dispatcher.combine_preprocess(expert_output)
        combined = self.token_dispatcher.token_combine(combined)
        # Note: token_dispatcher.shared_experts is NOT set because moe_shared_expert_overlap=False,
        # so combine_postprocess returns pure FP32 routed sum!
        routed_fp32 = self.token_dispatcher.combine_postprocess(combined)
        routed_bf16 = routed_fp32.to(torch.bfloat16)

        self._last_shared_output = shared_out
        return routed_bf16, None


# ---------------------------------------------------------------------------
# Ergo Transformer Layer & Layer Spec
# ---------------------------------------------------------------------------


class ErgoTransformerLayer(TransformerLayer):
    """Ergo decoder layer maintaining an FP32 residual stream via matched Triton ``residual_norm``."""

    def __init__(
        self,
        config: ErgoTransformerConfig,
        submodules: TransformerLayerSubmodules,
        layer_number: int = 1,
        hidden_dropout: Optional[float] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            config=config,
            submodules=submodules,
            layer_number=layer_number,
            hidden_dropout=hidden_dropout,
            pg_collection=pg_collection,
            **kwargs,
        )
        self.post_attention_norm = ErgoRMSNorm(config, config.hidden_size, eps=config.layernorm_epsilon)
        self.post_attention_residual = ErgoResidual(config, config.hidden_size)
        self.post_ffn_norm = ErgoRMSNorm(config, config.hidden_size, eps=config.layernorm_epsilon)
        self.post_ffn_residual = ErgoResidual(config, config.hidden_size)
        self.register_buffer(
            "_dummy_ones_weight",
            torch.ones(config.hidden_size, dtype=torch.float32),
            persistent=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        rotary_pos_cos: Optional[torch.Tensor] = None,
        rotary_pos_sin: Optional[torch.Tensor] = None,
        rotary_pos_cos_sin: Optional[torch.Tensor] = None,
        attention_bias: Optional[torch.Tensor] = None,
        inference_context: Any = None,
        packed_seq_params: Optional["PackedSeqParams"] = None,
        sequence_len_offset: Optional[torch.Tensor] = None,
        *,
        inference_params: Any = None,
        padding_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ):
        del context_mask
        carrier_pos_ids, carrier_r3 = _unpack_ergo_rotary_carrier(rotary_pos_emb)
        effective_pos_ids = position_ids if position_ids is not None else carrier_pos_ids
        residual = hidden_states.float()
        attn_input = apply_module(self.input_layernorm)(residual)

        attn_out, attn_bias = self.self_attention(
            attn_input,
            attention_mask=attention_mask,
            inference_context=inference_context,
            rotary_pos_emb=rotary_pos_emb,
            rotary_pos_cos=rotary_pos_cos,
            rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin,
            attention_bias=attention_bias,
            packed_seq_params=packed_seq_params,
            sequence_len_offset=sequence_len_offset,
            inference_params=inference_params,
            position_ids=effective_pos_ids,
        )
        if attn_bias is not None:
            attn_out = attn_out + attn_bias

        eps = self.config.layernorm_epsilon
        use_torch_ref = getattr(self.config, "ergo_use_torch_ops", False)
        residual, ffn_input = residual_norm(
            attn_out,
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.scale,
            self.pre_mlp_layernorm.weight,
            eps,
            use_torch_ref=use_torch_ref,
        )

        if isinstance(self.mlp, ErgoMoELayer):
            r3_ctx = (
                ergo_r3_routing_replay_context(carrier_r3)
                if carrier_r3 is not None
                else contextlib.nullcontext()
            )
            with r3_ctx:
                ffn_out, ffn_bias = self.mlp(ffn_input, padding_mask=padding_mask, input_ids=input_ids)
            shared_out = self.mlp.pop_shared_output()
            shared_scale = self.mlp.shared_expert_output_norm_scale if shared_out is not None else None
        else:
            ffn_out, ffn_bias = self.mlp(ffn_input)
            shared_out = None
            shared_scale = None
        if ffn_bias is not None:
            ffn_out = ffn_out + ffn_bias

        if self._dummy_ones_weight.device != residual.device:
            self._dummy_ones_weight = self._dummy_ones_weight.to(device=residual.device)

        residual, _ = residual_norm(
            ffn_out,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.scale,
            self._dummy_ones_weight,
            eps,
            shared=shared_out,
            shared_scale=shared_scale,
            use_torch_ref=use_torch_ref,
        )
        return residual, context


def _build_ergo_single_layer_spec(config: ErgoTransformerConfig, is_moe: bool) -> ModuleSpec:
    attn_spec = ModuleSpec(
        module=ErgoSelfAttention,
        params={"attn_mask_type": AttnMaskType.causal},
        submodules=SelfAttentionSubmodules(
            linear_qkv=TEColumnParallelLinear,
            core_attention=TEDotProductAttention,
            linear_proj=TERowParallelLinear,
            q_layernorm=ErgoRMSNorm,
            k_layernorm=ErgoRMSNorm,
        ),
    )

    if not is_moe:
        mlp_spec = functools.partial(
            MLP.as_mlp_submodule,
            submodules=MLPSubmodules(
                linear_fc1=TEColumnParallelLinear,
                linear_fc2=TERowParallelLinear,
            ),
            ffn_hidden_size=config.ffn_hidden_size,
        )
    else:
        experts_spec = ModuleSpec(
            module=ErgoTEGroupedMLP,
            submodules=GroupedMLPSubmodules(
                linear_fc1=TEColumnParallelGroupedLinear,
                linear_fc2=TERowParallelGroupedLinear,
            ),
        )
        shared_experts_spec = ModuleSpec(
            module=SharedExpertMLP,
            submodules=MLPSubmodules(
                linear_fc1=TEColumnParallelLinear,
                linear_fc2=TERowParallelLinear,
            ),
        )
        mlp_spec = ModuleSpec(
            module=ErgoMoELayer,
            submodules=MoESubmodules(
                router=ErgoTopKRouter,
                experts=experts_spec,
                shared_experts=shared_experts_spec,
            ),
        )

    return ModuleSpec(
        module=ErgoTransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=ErgoRMSNorm,
            self_attention=attn_spec,
            self_attn_bda=IdentityOp,
            pre_mlp_layernorm=ErgoRMSNorm,
            mlp=mlp_spec,
            mlp_bda=IdentityOp,
        ),
    )


def ergo_layer_spec(config: Any, vp_stage: Optional[int] = None) -> TransformerBlockSubmodules:
    """Build ``TransformerBlockSubmodules`` covering Ergo's dense L0 and MoE L1..N-1 layers."""
    del vp_stage
    transformer_config: ErgoTransformerConfig = getattr(config, "transformer", config)
    validate_ergo_config(transformer_config)

    num_layers = transformer_config.num_layers
    moe_freq = transformer_config.moe_layer_freq
    if isinstance(moe_freq, list):
        is_moe_list = [bool(v) for v in moe_freq]
    elif isinstance(moe_freq, int) and moe_freq > 0:
        is_moe_list = [(i % moe_freq == 0) and bool(transformer_config.num_moe_experts) for i in range(num_layers)]
    else:
        is_moe_list = [
            bool(transformer_config.num_moe_experts and i >= transformer_config.ergo_num_dense_blocks)
            for i in range(num_layers)
        ]

    layer_specs = [_build_ergo_single_layer_spec(transformer_config, is_moe=flag) for flag in is_moe_list]
    return TransformerBlockSubmodules(layer_specs=layer_specs, layer_norm=ErgoRMSNorm)
