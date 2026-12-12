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
"""The reduced model the functional tests run on: the Qwen3.5 text recipe on a small HF config, on 4 GPUs.

The model keeps every layer type of Qwen3.5-35B-A3B (Gated DeltaNet and full-attention layers, MoE with
a shared expert, one MTP layer) at 8 layers, hidden size 1024, 16 experts and a vocabulary of 8192. Its
weights are random and its data are seeded random tokens, so the tests need no checkpoint and no dataset.
"""

from __future__ import annotations

from typing import Any

from megatron.bridge.engine.recipes import (
    TrainingRecipe,
    apply_recipe_overrides,
    qwen35_text_35b_a3b_rl_16gpu_gb200_bf16,
)


SEQ_LENGTH = 2048
VOCAB_SIZE = 8192

# Limit for "the same gradients", relative to the largest gradient entry. Two engines in one process, and
# repeated calls on one engine, differ at rounding scale in the gradients of a few Gated DeltaNet
# convolution weights (engine TODO.md, open investigations): up to 3e-4 on this model. A lost or doubled
# call changes the gradients by order 1.
GRADIENT_LIMIT = 1e-3

HF_CONFIG = {
    "architectures": ["Qwen3_5MoeForCausalLM"],
    "model_type": "qwen3_5_moe_text",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_output_gate": True,
    "dtype": "bfloat16",
    "eos_token_id": 1,
    "full_attention_interval": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 1024,
    "initializer_range": 0.02,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 2,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 8,
    "linear_num_value_heads": 16,
    "linear_value_head_dim": 128,
    "max_position_embeddings": 262144,
    "mlp_only_layers": [],
    "moe_intermediate_size": 256,
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "num_attention_heads": 4,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "num_hidden_layers": 8,
    "num_key_value_heads": 2,
    "rms_norm_eps": 1e-06,
    "router_aux_loss_coef": 0.001,
    "shared_expert_intermediate_size": 256,
    "use_cache": True,
    "vocab_size": VOCAB_SIZE,
    "mamba_ssm_dtype": "float32",
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [11, 11, 10],
        "rope_type": "default",
        "rope_theta": 10000000,
        "partial_rotary_factor": 0.25,
    },
    "num_nextn_predict_layers": 1,
    "mtp_num_layers": 1,
    "tie_word_embeddings": False,
}

# One pytest run per layout: engines in one process must share the TP/PP/CP/EP sizes. Every layout has
# CP 2 and EP 2 on 4 GPUs, so "base" has 2 data-parallel replicas and the others 1.
LAYOUTS: dict[str, dict[str, Any]] = {
    "base": {},
    "pp2": {"model.pipeline_model_parallel_size": 2},
    "vpp2": {"model.pipeline_model_parallel_size": 2, "model.virtual_pipeline_model_parallel_size": 2},
    "tp2": {"model.tensor_model_parallel_size": 2, "model.sequence_parallel": True},
}

MXFP8 = {"mixed_precision": "bf16_with_mxfp8_mixed"}
OVERLAP_PARAM_GATHER = {"ddp.overlap_param_gather": True}


def reduced_recipe(
    layout: str,
    hf_path: str,
    *,
    pad_to_max_length: bool = False,
    mtp_detach_heads: bool = True,
    overrides: dict[str, Any] | None = None,
) -> TrainingRecipe:
    """The baseline recipe on the reduced HF config in ``hf_path``, with the layout's overrides."""
    recipe = qwen35_text_35b_a3b_rl_16gpu_gb200_bf16(
        hf_path=hf_path,
        seq_length=SEQ_LENGTH,
        pad_to_max_length=pad_to_max_length,
        mtp_detach_heads=mtp_detach_heads,
    )
    apply_recipe_overrides(
        recipe,
        {
            "model.context_parallel_size": 2,
            "model.expert_model_parallel_size": 2,
            # Pipeline stages exchange hidden states of different lengths when packs are not padded.
            "model.variable_seq_lengths": not pad_to_max_length,
            **LAYOUTS[layout],
            **(overrides or {}),
        },
    )
    # HybridEP needs the EP size to be a multiple of this; the recipe's value is for EP 16.
    recipe.env_vars["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"] = 2
    return recipe
