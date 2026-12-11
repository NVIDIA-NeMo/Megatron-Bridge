# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo model bridge, config, builder, provider, ops, and modules."""

from megatron.bridge.models.ergo.ergo_bridge import ErgoBridge
from megatron.bridge.models.ergo.ergo_builder import ErgoModelBuilder
from megatron.bridge.models.ergo.ergo_config import (
    ErgoHFConfig,
    ErgoModelConfig,
    ErgoTransformerConfig,
    validate_ergo_config,
)
from megatron.bridge.models.ergo.ergo_mappings import (
    ERGO_EXPERT_SLAB_RE,
    ErgoExpertNormScaleMapping,
    ErgoExpertSlabMapping,
    ErgoTransposedMapping,
)
from megatron.bridge.models.ergo.ergo_ops import (
    build_ergo_cos_sin_cache,
    compute_ergo_residual_coefficients,
    dequant_mxfp8_to_bf16,
    expert_rmsnorm_scale,
    expert_rmsnorm_weighted_sum,
    fp8_kv_ste,
    mxfp8_act_ste,
    mxfp8_e4m3_quantize_dequantize,
    mxfp8_e4m3_quantize_torch,
    qk_norm_nope,
    qk_norm_rope,
    qk_norm_rope_split,
    residual_norm,
    rms_norm_to_dtype,
)
from megatron.bridge.models.ergo.ergo_provider import ErgoModelProvider
from megatron.bridge.models.ergo.modeling_ergo import (
    ErgoMoELayer,
    ErgoOutputLayer,
    ErgoResidual,
    ErgoRMSNorm,
    ErgoSelfAttention,
    ErgoTEGroupedMLP,
    ErgoTopKRouter,
    ErgoTransformerLayer,
    ergo_layer_spec,
    ergo_r3_routing_replay_context,
    ergo_squared_relu,
    get_active_r3_layer_topk_ids,
    mark_ergo_embedding_fp32,
)

__all__ = [
    "ERGO_EXPERT_SLAB_RE",
    "ErgoBridge",
    "ErgoExpertNormScaleMapping",
    "ErgoExpertSlabMapping",
    "ErgoHFConfig",
    "ErgoMoELayer",
    "ErgoModelBuilder",
    "ErgoModelConfig",
    "ErgoModelProvider",
    "ErgoOutputLayer",
    "ErgoRMSNorm",
    "ErgoResidual",
    "ErgoSelfAttention",
    "ErgoTEGroupedMLP",
    "ErgoTopKRouter",
    "ErgoTransformerConfig",
    "ErgoTransformerLayer",
    "ErgoTransposedMapping",
    "build_ergo_cos_sin_cache",
    "compute_ergo_residual_coefficients",
    "dequant_mxfp8_to_bf16",
    "ergo_layer_spec",
    "ergo_r3_routing_replay_context",
    "ergo_squared_relu",
    "expert_rmsnorm_scale",
    "expert_rmsnorm_weighted_sum",
    "fp8_kv_ste",
    "get_active_r3_layer_topk_ids",
    "mark_ergo_embedding_fp32",
    "mxfp8_act_ste",
    "mxfp8_e4m3_quantize_dequantize",
    "mxfp8_e4m3_quantize_torch",
    "qk_norm_nope",
    "qk_norm_rope",
    "qk_norm_rope_split",
    "residual_norm",
    "rms_norm_to_dtype",
    "validate_ergo_config",
]
