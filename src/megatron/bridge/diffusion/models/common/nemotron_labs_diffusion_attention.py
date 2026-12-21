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

"""NemotronLabsDiffusionAttention for sbd_block_diff diffusion LM training with YARN RoPE."""

import inspect
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core import tensor_parallel
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.utils import divide
from torch import Tensor
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers import ROPE_INIT_FUNCTIONS, PretrainedConfig

from megatron.bridge.diffusion.common.dllm import compute_block_mask


# ---------------------------------------------------------------------------
# Compiled flex_attention kernel
# ---------------------------------------------------------------------------


_FLEX_SUPPORTS_GQA = "enable_gqa" in inspect.signature(flex_attention).parameters


@torch.compile(fullgraph=True, mode="max-autotune-no-cudagraphs", dynamic=False)
def fused_flex_attention(q, k, v, score_mod=None, block_mask=None, return_lse=False):
    """Run compiled FlexAttention with native GQA when supported by PyTorch."""
    if _FLEX_SUPPORTS_GQA:
        return flex_attention(
            q,
            k,
            v,
            score_mod=score_mod,
            block_mask=block_mask,
            return_lse=return_lse,
            enable_gqa=q.shape[1] != k.shape[1],
        )
    n_rep = q.shape[1] // k.shape[1]
    return flex_attention(
        q,
        repeat_kv(k, n_rep),
        repeat_kv(v, n_rep),
        score_mod=score_mod,
        block_mask=block_mask,
        return_lse=return_lse,
    )


# ---------------------------------------------------------------------------
# RoPE helpers
# ---------------------------------------------------------------------------


def rotate_half(x):
    """Rotate the last half of the hidden dimension for RoPE."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Apply rotary position embeddings to query and key tensors."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand KV heads to match query heads for GQA."""
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_kv_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


def _get_llama_4_attn_scale(position_ids: torch.Tensor, beta: float, max_position_embeddings: int) -> torch.Tensor:
    scaling = 1 + beta * torch.log(1 + torch.floor(position_ids / max_position_embeddings))
    return scaling.unsqueeze(-1)


# ---------------------------------------------------------------------------
# YARN-aware Rotary Embedding (supports default + yarn rope_type)
# ---------------------------------------------------------------------------


class Ministral3RotaryEmbedding(nn.Module):
    """RoPE with YARN support; resolved parameters are used without retaining the config."""

    inv_freq: torch.Tensor

    def __init__(self, config, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.rope_type = config.rope_parameters["rope_type"]
        rope_init_fn = self._compute_default_rope_parameters
        if self.rope_type != "default":
            rp = getattr(config, "rope_parameters", {})
            if not hasattr(config, "rope_theta") and "rope_theta" in rp:
                config.rope_theta = rp["rope_theta"]
            if not hasattr(config, "rope_scaling"):
                config.rope_scaling = {k: v for k, v in rp.items() if k != "rope_type"}
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(config, device)

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # Keep a non-buffer fp32 copy: model dtype casts convert buffers to bf16.
        self.original_inv_freq = inv_freq.detach().clone().to(dtype=torch.float32)

    @classmethod
    def from_megatron_config(cls, config: TransformerConfig) -> "Ministral3RotaryEmbedding":
        """Build RoPE from resolved native fields, without reading or mutating HF metadata."""
        if config.rope_type not in ("default", "yarn"):
            raise ValueError(f"Unsupported NemotronLabsDiffusion RoPE type: {config.rope_type}")
        rope = {"rope_type": config.rope_type, "rope_theta": config.rotary_base}
        if config.rope_type == "yarn":
            if config.yarn_rotary_scaling_factor <= 0 or config.yarn_original_max_position_embeddings <= 0:
                raise ValueError("YaRN factor and original context length must be positive")
            rope.update(
                factor=config.yarn_rotary_scaling_factor,
                original_max_position_embeddings=config.yarn_original_max_position_embeddings,
                beta_fast=config.yarn_beta_fast,
                beta_slow=config.yarn_beta_slow,
                mscale=config.yarn_mscale,
                mscale_all_dim=config.yarn_mscale_all_dim,
                attention_factor=config.yarn_attention_factor,
                truncate=config.yarn_correction_range_round_to_int,
            )
        # Transformers implements the frequency calculation. This private adapter
        # is derived from native values; it is not the checkpoint's HF config.
        rotary_config = PretrainedConfig(
            rope_parameters=rope,
            rope_theta=config.rotary_base,
            max_position_embeddings=config.seq_length,
            hidden_size=config.hidden_size,
            num_attention_heads=config.num_attention_heads,
            head_dim=config.kv_channels,
        )
        return cls(rotary_config)

    @staticmethod
    def _compute_default_rope_parameters(config=None, device=None, seq_len=None):
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq = getattr(self, "original_inv_freq", self.inv_freq)
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = position_ids[..., None].float() * inv_freq.to(device=x.device, dtype=torch.float)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# ---------------------------------------------------------------------------
# NemotronLabsDiffusionAttention  (sbd_block_diff only)
# ---------------------------------------------------------------------------


@dataclass
class _PaddedBlockMaskEntry:
    padding_mask: Tensor
    version: int
    block_size: int
    half_seq_len: int
    block_mask: BlockMask


class PaddedBlockMaskCache:
    """Reuse the latest padding mask across layers and activation recomputation.

    Holding the padding view keeps its storage alive. Detached checkpoint inputs
    can reuse the entry, while new views or in-place mutations invalidate it.
    """

    def __init__(self) -> None:
        self._entry: _PaddedBlockMaskEntry | None = None

    def get(self, *, block_size: int, half_seq_len: int, padding_mask: Tensor) -> BlockMask:
        """Build a mask only when the padding view or its contents have changed."""
        # Inference tensors have no mutation counter, so they cannot be cached safely.
        version = None if torch.is_inference(padding_mask) else padding_mask._version
        entry = self._entry
        if (
            entry is not None
            and version == entry.version
            and block_size == entry.block_size
            and half_seq_len == entry.half_seq_len
            and padding_mask.is_set_to(entry.padding_mask)
        ):
            return entry.block_mask
        block_mask = compute_block_mask(
            block_size, half_seq_len, device=padding_mask.device, padding_mask=padding_mask
        )
        self._entry = (
            _PaddedBlockMaskEntry(padding_mask, version, block_size, half_seq_len, block_mask)
            if version is not None
            else None
        )
        return block_mask


class NemotronLabsDiffusionAttention(MegatronModule):
    """NemotronLabsDiffusionAttention for semi-block-diffusion (sbd_block_diff) training.

    The sequence is doubled to ``[xt | x0]`` where xt are noised tokens and x0
    are clean tokens.  RoPE is applied independently to each half.  Llama-4
    style query-key layer scaling is applied when configured.
    """

    def __init__(
        self,
        config: TransformerConfig,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        attention_dropout: float = None,
        softmax_scale: float = None,
        cp_comm_type: str = None,
        pg_collection: ProcessGroupCollection = None,
        rope_module: Ministral3RotaryEmbedding | None = None,
        block_mask_cache: PaddedBlockMaskCache | None = None,
    ):
        super().__init__(config=config)
        self.config = config

        assert config.context_parallel_size == 1, "Context parallelism is only supported by TEDotProductAttention!"

        self.layer_number = max(1, layer_number)

        projection_size = config.kv_channels * config.num_attention_heads

        if pg_collection is None:
            pg_collection = ProcessGroupCollection.use_mpu_process_groups(required_pgs=["tp"])
        else:
            assert hasattr(pg_collection, "tp"), (
                "NemotronLabsDiffusionAttention pg_collection must have tp process group"
            )

        world_size = pg_collection.tp.size()
        self.hidden_size_per_partition = divide(projection_size, world_size)
        self.hidden_size_per_attention_head = divide(projection_size, config.num_attention_heads)
        self.num_attention_heads_per_partition = divide(config.num_attention_heads, world_size)
        self.num_query_groups_per_partition = divide(config.num_query_groups, world_size)

        if softmax_scale is None:
            self.softmax_scale = 1.0 / math.sqrt(self.hidden_size_per_attention_head)
        else:
            self.softmax_scale = softmax_scale

        if config.apply_query_key_layer_scaling:
            self.softmax_scale /= self.layer_number

        self.attention_dropout = torch.nn.Dropout(
            config.attention_dropout if attention_dropout is None else attention_dropout
        )

        self.rope_embedding_module = (
            rope_module if rope_module is not None else Ministral3RotaryEmbedding.from_megatron_config(config)
        )

        self.beta = None
        self.max_position_embeddings = None
        if config.apply_llama4_style_query_key_layer_scaling:
            if config.llama4_scaling_beta is None or config.yarn_original_max_position_embeddings <= 0:
                raise ValueError("Llama-4 query scaling requires beta and a positive original context length")
            self.beta = config.llama4_scaling_beta
            self.max_position_embeddings = config.yarn_original_max_position_embeddings

        self.block_size = getattr(config, "block_size", 16)

        # AR attention does not use the doubled-sequence diffusion mask.
        # Build it only when the diffusion forward path is first used.
        self.mask = None
        self._mask_seq_length = None
        self._block_mask_cache = block_mask_cache if block_mask_cache is not None else PaddedBlockMaskCache()

        import torch._dynamo.config as dcfg

        dcfg.cache_size_limit = 512

        # Inference state
        self._inference_mode = False
        self._inference_causal = True
        self._cache_enabled = False
        self._kv_cache_k = None
        self._kv_cache_v = None
        self._kv_cache_seq_len = 0

    def set_inference_mode(self, enabled: bool):
        """Enable or disable inference mode. Clears cache on disable."""
        self._inference_mode = enabled
        if not enabled:
            self.clear_kv_cache()

    def set_inference_params(self, causal: bool, cache_enabled: bool):
        self._inference_causal = causal
        self._cache_enabled = cache_enabled

    def clear_kv_cache(self):
        self._kv_cache_k = None
        self._kv_cache_v = None
        self._kv_cache_seq_len = 0

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor = None,
        attn_mask_type: AttnMaskType = None,
        attention_bias: Tensor = None,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        assert packed_seq_params is None, "Packed sequence is not supported by NemotronLabsDiffusionAttention."

        if self._inference_mode:
            return self._inference_forward(query, key, value)

        # Position ids for each half of the doubled sequence
        if query.shape[0] % 2:
            raise ValueError("Diffusion attention requires equal noisy and clean halves")
        half_seq_len = query.shape[0] // 2
        position_ids = torch.arange(half_seq_len, device=query.device).unsqueeze(0)
        padding_mask = None
        if attention_mask is not None:
            if attention_mask.shape != (query.shape[1], 1, 1, query.shape[0]) or attention_mask.dtype != torch.bool:
                raise ValueError("Diffusion attention_mask must be a boolean [batch, 1, 1, sequence] padding mask")
            padding_mask = attention_mask[:, 0, 0]
            # Alignment slots must not shift the original clean token positions.
            leading_padding = padding_mask[:, half_seq_len:].long().cumprod(dim=-1).sum(dim=-1)
            position_ids = (position_ids - leading_padding[:, None]).clamp_min(0)
        cos, sin = self.rope_embedding_module(query, position_ids)

        # [sq, b, np, hn] -> [b, np, sq, hn]
        query = query.transpose(0, 1).transpose(1, 2)
        key = key.transpose(0, 1).transpose(1, 2)
        value = value.transpose(0, 1).transpose(1, 2)

        # Apply RoPE independently to each half (xt and x0)
        q1, q2 = query.chunk(2, dim=2)
        k1, k2 = key.chunk(2, dim=2)
        q1, k1 = apply_rotary_pos_emb(q1, k1, cos, sin)
        q2, k2 = apply_rotary_pos_emb(q2, k2, cos, sin)
        query = torch.cat([q1, q2], dim=2)
        key = torch.cat([k1, k2], dim=2)

        # Both halves use the same logical positions for query scaling.
        if self.beta is not None:
            positions = torch.cat([position_ids, position_ids], dim=1)
            scale = _get_llama_4_attn_scale(positions, self.beta, self.max_position_embeddings)
            query = query * scale.to(query.dtype).unsqueeze(1)

        if padding_mask is not None:
            block_mask = self._block_mask_cache.get(
                block_size=self.block_size, half_seq_len=half_seq_len, padding_mask=padding_mask
            )
        else:
            if self.mask is None or self._mask_seq_length != half_seq_len:
                self.mask = compute_block_mask(self.block_size, half_seq_len, device=query.device)
                self._mask_seq_length = half_seq_len
            block_mask = self.mask
        context = fused_flex_attention(query, key, value, block_mask=block_mask)

        # Dropout
        if not self.config.sequence_parallel:
            with tensor_parallel.get_cuda_rng_tracker().fork():
                context = self.attention_dropout(context)
        else:
            context = self.attention_dropout(context)

        # [b, np, sq, hn] -> [sq, b, hp]
        context = context.transpose(1, 2).transpose(0, 1)
        new_context_shape = context.size()[:-2] + (self.hidden_size_per_partition,)
        context = context.contiguous().view(*new_context_shape)

        return context

    def _inference_forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
    ) -> Tensor:
        """SDPA-based forward for inference with KV cache support.

        Args:
            query, key, value: [seq_len, batch, num_heads, head_dim]  (Megatron layout)

        The method:
          1. Computes position IDs accounting for cached tokens
          2. Applies RoPE (same module as training)
          3. Applies Llama-4 attention scaling
          4. Concatenates new K/V with cached K/V
          5. Applies GQA repeat_kv
          6. Runs SDPA with causal or bidirectional mask
          7. Optionally stores the new K/V in cache
        """
        sq = query.shape[0]

        # Transpose to [b, np, s, hn]
        query = query.transpose(0, 1).transpose(1, 2)
        key = key.transpose(0, 1).transpose(1, 2)
        value = value.transpose(0, 1).transpose(1, 2)

        # Position IDs: new tokens start after the cached tokens
        offset = self._kv_cache_seq_len
        q_position_ids = torch.arange(offset, offset + sq, device=query.device).unsqueeze(0)
        k_position_ids = torch.arange(offset, offset + sq, device=key.device).unsqueeze(0)

        cos, sin = self.rope_embedding_module(query, q_position_ids)
        cos_k, sin_k = self.rope_embedding_module(key, k_position_ids)

        # Apply RoPE to new Q and K
        cos_q = cos.unsqueeze(1)
        sin_q = sin.unsqueeze(1)
        cos_k = cos_k.unsqueeze(1)
        sin_k = sin_k.unsqueeze(1)
        query = (query * cos_q) + (rotate_half(query) * sin_q)
        key = (key * cos_k) + (rotate_half(key) * sin_k)

        # Llama-4 attention scaling on query
        if self.beta is not None:
            scale = _get_llama_4_attn_scale(q_position_ids.squeeze(0), self.beta, self.max_position_embeddings).to(
                query.dtype
            )
            query = query * scale  # broadcast [sq, 1] -> [b, np, sq, hn]

        # Concatenate with KV cache
        if self._kv_cache_k is not None:
            full_key = torch.cat([self._kv_cache_k, key], dim=2)
            full_value = torch.cat([self._kv_cache_v, value], dim=2)
        else:
            full_key = key
            full_value = value

        # Update cache if enabled
        if self._cache_enabled:
            self._kv_cache_k = full_key.detach()
            self._kv_cache_v = full_value.detach()
            self._kv_cache_seq_len = full_key.shape[2]

        # GQA: repeat KV heads to match query heads
        n_rep = self.num_attention_heads_per_partition // self.num_query_groups_per_partition
        full_key_expanded = repeat_kv(full_key, n_rep)
        full_value_expanded = repeat_kv(full_value, n_rep)

        sk = full_key_expanded.shape[2]

        # Build attention mask for SDPA
        if not self._inference_causal:
            # Bidirectional: no mask needed
            attn_mask = None
            is_causal = False
        elif sq == sk:
            # Full prefill: use SDPA's built-in causal
            attn_mask = None
            is_causal = True
        else:
            # Decode with KV cache: build explicit causal mask
            q_pos = torch.arange(offset, offset + sq, device=query.device)
            k_pos = torch.arange(sk, device=query.device)
            mask = q_pos[:, None] >= k_pos[None, :]  # [sq, sk]
            attn_mask = torch.zeros(sq, sk, dtype=query.dtype, device=query.device)
            attn_mask.masked_fill_(~mask, float("-inf"))
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, sq, sk]
            is_causal = False

        context = F.scaled_dot_product_attention(
            query,
            full_key_expanded,
            full_value_expanded,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=self.softmax_scale,
        )

        # Reshape back to Megatron layout: [sq, b, hp]
        context = context.transpose(1, 2).transpose(0, 1)  # [sq, b, np, hn]
        new_shape = context.size()[:-2] + (self.hidden_size_per_partition,)
        context = context.contiguous().view(*new_shape)
        return context
