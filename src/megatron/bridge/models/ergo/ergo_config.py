# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo model configuration: HF PretrainedConfig registration + BridgeGPTModelConfig."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from transformers import AutoConfig
from transformers.configuration_utils import PretrainedConfig

from megatron.bridge.models.gpt.model_config import BridgeGPTModelConfig
from megatron.bridge.models.transformer_config import TransformerConfig


class ErgoHFConfig(PretrainedConfig):
    """HuggingFace configuration for Ergo dense and MoE text models."""

    model_type = "ergo"

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 8192,
        intermediate_size: int = 4096,
        num_hidden_layers: int = 64,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        max_position_embeddings: int = 1048576,
        rope_theta: float = 1_000_000.0,
        rms_norm_eps: float = 1e-12,
        global_attention_every_n_layers: int = 4,
        local_attention_window: int = 512,
        global_attention_scale: float | None = None,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        num_dense_blocks: int = 1,
        first_dense_intermediate_size: int = 32768,
        moe_intermediate_size: int = 4096,
        shared_intermediate_size: int = 8192,
        moe_routed_scaling_factor: float = 2.8284271247461903,
        moe_routing_method: str = "sigmoid_topk",
        moe_load_balance_strategy: str = "deepseek",
        moe_expert_output_rms_norm: bool = True,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.local_attention_window = local_attention_window
        self.global_attention_scale = global_attention_scale
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_dense_blocks = num_dense_blocks
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        self.moe_routing_method = moe_routing_method
        self.moe_load_balance_strategy = moe_load_balance_strategy
        self.moe_expert_output_rms_norm = moe_expert_output_rms_norm
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def is_local_layer(self, layer_id: int) -> bool:
        return (layer_id + 1) % self.global_attention_every_n_layers != 0

    def is_moe_layer(self, layer_id: int) -> bool:
        return self.num_experts > 0 and layer_id >= self.num_dense_blocks


AutoConfig.register("ergo", ErgoHFConfig, exist_ok=True)


def validate_ergo_config(config: "ErgoTransformerConfig") -> None:
    """Validate Ergo architecture invariants on the Megatron TransformerConfig."""
    if not config.ergo_architecture:
        return
    if config.inference_fuse_tp_communication:
        raise ValueError("Ergo residual_norm is incompatible with inference_fuse_tp_communication.")
    if config.overlap_moe_expert_parallel_comm:
        raise ValueError("Ergo residual_norm and per-expert RMSNorm require standard MoE layer schedule.")
    if config.moe_shared_expert_overlap:
        raise ValueError("Ergo passes shared-expert output separately into residual_norm; keep moe_shared_expert_overlap=False.")
    if config.gated_linear_unit:
        raise ValueError("Ergo uses non-gated squared-ReLU FFNs (gated_linear_unit=False).")


@dataclass
class ErgoTransformerConfig(TransformerConfig):
    """Bridge ``TransformerConfig`` extended with Ergo architecture and precision flags."""

    ergo_architecture: bool = True
    ergo_global_attention_every_n_layers: int = 4
    ergo_local_attention_window: int = 512
    ergo_global_attention_scale: float | None = None
    ergo_num_dense_blocks: int = 1
    ergo_moe_expert_output_rms_norm: bool = True
    ergo_rope_theta: float = 1_000_000.0
    ergo_max_position_embeddings: int = 1048576

    # Load-time static MXFP8 DQ(mxfp8_e4m3_quantize(W_out_in)) on routed expert base weights:
    # False for lossless G2-C1 round-trip and BF16/BF16 Pass 1; True for formal SM100 parity & RL training.
    ergo_static_mxfp8_expert_dq: bool = False

    # Configurable single-switch activation / KV fake-quantization switches evaluated at theta0:
    ergo_emulate_mxfp8_expert_act: bool = False
    ergo_emulate_fp8_global_kv: bool = False

    # Pure-PyTorch reference toggle for matched Ergo ops (G2 verification / CPU fallback):
    ergo_use_torch_ops: bool = False

    def finalize(self) -> None:
        super().finalize()
        validate_ergo_config(self)


@dataclass(kw_only=True)
class ErgoModelConfig(BridgeGPTModelConfig):
    """Serializable Bridge model config for ``ErgoForCausalLM``."""

    builder: ClassVar[str] = "megatron.bridge.models.ergo.ErgoModelBuilder"
    transformer_config_class: ClassVar[type[TransformerConfig]] = ErgoTransformerConfig

    def finalize(self) -> None:
        if isinstance(self.transformer, ErgoTransformerConfig):
            if self.rotary_base is not None:
                self.transformer.ergo_rope_theta = float(self.rotary_base)
            if self.seq_length is not None and self.transformer.ergo_max_position_embeddings < int(self.seq_length):
                self.transformer.ergo_max_position_embeddings = int(self.seq_length)
        super().finalize()
