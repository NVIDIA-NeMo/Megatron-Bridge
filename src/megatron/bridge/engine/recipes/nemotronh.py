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
"""Nemotron-H TrainingEngine recipes.

The Nemotron 3.5 Lightning recipe runs the model with MXFP8 compute and MXFP8 weight storage on 16
GPUs for reinforcement-learning updates on rollouts: TP4/CP4/EP16, full activation recompute, a
detached five-step MTP head, rollout routing replay with a frozen router, and a precision-aware
distributed optimizer that keeps FP32 master weights. The learning-rate schedule and the Adam
hyperparameters of each step are the caller's (``AdamParams``).
"""

from __future__ import annotations

import torch
from megatron.core.quantization.quant_config import RecipeConfig
from transformers import AutoConfig

from megatron.bridge import AutoBridge
from megatron.bridge.engine.recipes.base import TrainingRecipe
from megatron.bridge.training.config import DistributedDataParallelConfig, OptimizerConfig, RNGConfig
from megatron.bridge.training.mixed_precision import MixedPrecisionConfig, bf16_with_mxfp8_mixed


_LIGHTNING_TP = 4
_LIGHTNING_CP = 4
# An MXFP8 block is 32 values. Each rank's share of a pack, after the CP split (two halves per rank)
# and the sequence-parallel TP split, has to be a whole number of blocks.
_LIGHTNING_PACK_MULTIPLE = 32 * 2 * _LIGHTNING_CP * _LIGHTNING_TP
_LIGHTNING_BF16_END_LAYERS = 4


def nemotron_3_5_lightning_text_rl_16gpu_mxfp8(
    *,
    hf_path: str,
    hf_revision: str | None = None,
    seq_length: int = 73728,
    pad_to_max_length: bool = False,
) -> TrainingRecipe:
    """Nemotron 3.5 Lightning text model, MXFP8, TP4/CP4/EP16 with a five-step detached MTP head, for 16 GPUs.

    Args:
        hf_path: HF model ID or local directory holding the Nemotron-H causal-LM config; also the layout
            ``export`` writes (config, tokenizer files, weight names).
        hf_revision: Matching HF revision, or ``None`` for a local directory.
        seq_length: Packed token budget per microbatch; a positive multiple of 1024 (one MXFP8 block of
            32 values per rank after the CP4 and TP4 splits).
        pad_to_max_length: Pad every pack to ``seq_length`` (one kernel shape) instead of to its content.

    Returns:
        The engine recipe. Pretrained weights are supplied to the engine through ``checkpoint_path``; a
        Megatron checkpoint keeps the optimizer's FP32 master weights at the checkpoint's precision.

    Raises:
        ValueError: If ``seq_length`` is not a positive multiple of 1024 or exceeds the model's
            ``max_position_embeddings``, or ``hf_path`` is not a Nemotron-H configuration.
    """
    if seq_length <= 0 or seq_length % _LIGHTNING_PACK_MULTIPLE:
        raise ValueError(
            f"seq_length must be positive and divisible by {_LIGHTNING_PACK_MULTIPLE} for MXFP8 with CP4 and TP4."
        )
    hf_config = AutoConfig.from_pretrained(hf_path, revision=hf_revision)
    if getattr(hf_config, "model_type", None) != "nemotron_h":
        raise ValueError("Expected a Nemotron-H configuration.")
    if seq_length > hf_config.max_position_embeddings:
        raise ValueError("seq_length exceeds the model's max_position_embeddings.")

    model = AutoBridge.from_hf_config(hf_config).get_model_config()
    model.seq_length = seq_length
    # ETP is set explicitly: left unset it follows TP and the expert grid would need 64 GPUs.
    model.tensor_model_parallel_size = _LIGHTNING_TP
    model.context_parallel_size = _LIGHTNING_CP
    model.pipeline_model_parallel_size = 1
    model.sequence_parallel = True
    model.expert_model_parallel_size = 16
    model.expert_tensor_parallel_size = 1
    # The loss receives FP32 logits; the model's default hands it the BF16 ones.
    model.logit_dtype = torch.float32
    # One MTP block, run five times; its loss never reaches the main model's gradients. The loss
    # weight (0.3) comes from the HF config via the bridge.
    model.mtp_num_layers = 5
    model.mtp_detach_heads = True
    # A detached head's loss stays a plain sum; the engine divides it by the head's own token count.
    model.mtp_normalize_loss_by_main_tokens = True
    # Routing is replayed from the rollout, so nothing balances the router's load during training.
    model.moe_router_load_balancing_type = "none"
    model.moe_shared_expert_overlap = False
    model.recompute_granularity = "full"
    model.recompute_method = "uniform"
    model.recompute_num_layers = 1
    model.gradient_accumulation_fusion = False
    model.cross_entropy_loss_fusion = True
    model.cross_entropy_fusion_impl = "native"
    model.bias_activation_fusion = False
    model.use_fused_weighted_squared_relu = True
    model.use_mamba_mem_eff_path = True
    model.quant_recipe = _lightning_mxfp8_quant_recipe()

    optimizer = OptimizerConfig(
        optimizer="adam",
        lr=4e-6,
        min_lr=4e-6,
        weight_decay=0.0,
        bf16=True,
        fp16=False,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_eps=1e-8,
        use_distributed_optimizer=True,
        clip_grad=1.0,
        overlap_param_gather=True,
        # FP32 master weights, gradients and Adam moments next to the MXFP8 and BF16 model weights.
        use_precision_aware_optimizer=True,
        store_param_remainders=True,
        main_params_dtype=torch.float32,
        main_grads_dtype=torch.float32,
        exp_avg_dtype=torch.float32,
        exp_avg_sq_dtype=torch.float32,
    )
    ddp = DistributedDataParallelConfig(
        check_for_nan_in_grad=True,
        use_distributed_optimizer=True,
        data_parallel_sharding_strategy="optim_grads_params",
        overlap_grad_reduce=False,
        overlap_param_gather=True,
        average_in_collective=False,
    )
    return TrainingRecipe(
        model=model,
        optimizer=optimizer,
        ddp=ddp,
        mixed_precision=_lightning_mxfp8_precision(),
        rng=RNGConfig(seed=1234),
        pad_to_max_length=pad_to_max_length,
        hf_path=hf_path,
        hf_revision=hf_revision,
        router_replay=True,
        freeze_moe_router=True,
    )


def _lightning_mxfp8_precision() -> MixedPrecisionConfig:
    """BF16 with MXFP8 compute and MXFP8-stored weights; the last four layers stay BF16.

    ``finalize_recipe`` copies these fields onto the model, optimizer and DDP configs, so the global
    precision settings live here and not on the model.
    """
    precision = bf16_with_mxfp8_mixed()
    precision.first_last_layers_bf16 = True
    precision.num_layers_at_start_in_bf16 = 0
    precision.num_layers_at_end_in_bf16 = _LIGHTNING_BF16_END_LAYERS
    # BF16 gradient reduction: the gradient buffer is then shared with the MXFP8 parameter gather
    # (reuse_grad_buf_for_mxfp8_param_ag) instead of a separate FP32 buffer.
    precision.grad_reduce_in_fp32 = False
    return precision


def _lightning_mxfp8_quant_recipe() -> RecipeConfig:
    """Per-module precision of the Lightning MXFP8 recipe: which Transformer Engine linears run in MXFP8.

    Rules match Megatron module names and the first match wins. The ``mxfp8`` block follows the
    enclosing layer's precision (``inherit_model_init_context``, no ``override_nonquantized_autocast``),
    so the BF16 boundary layers stay BF16; ``finalize_recipe`` also states them as rules in front of
    these. ``TrainingRecipe.te_precision_config_file`` replaces this default with a YAML file.
    """
    mxfp8_patterns = {
        "routed_experts_mxfp8": "*mlp.experts*linear_fc[12]",
        "dense_mlp_mxfp8": "*mlp.linear_fc[12]",
        "shared_experts_mxfp8": "*mlp.shared_experts.linear_fc[12]",
        "moe_latent_projections_mxfp8": "*mlp.fc[12]_latent_proj",
        "attention_qkv_mxfp8": "*self_attention.linear_qkv",
        "attention_output_mxfp8": "*self_attention.linear_proj",
    }
    matchers = {"mtp_bf16": _glob_rule("bf16", "*mtp*")}
    matchers.update({name: _glob_rule("mxfp8", pattern) for name, pattern in mxfp8_patterns.items()})
    # With TP4 the fused Mamba input projection has 2576 output features, not a multiple of the MXFP8
    # block size (32).
    matchers["mamba_input_bf16"] = _glob_rule("bf16", "*mixer.in_proj")
    matchers["mamba_output_mxfp8"] = _glob_rule("mxfp8", "*mixer.out_proj")
    matchers["all_other_modules_bf16"] = _glob_rule("bf16", "*")
    return RecipeConfig.from_config_dict(
        {
            "configs": {
                "bf16": {
                    "transformer_engine_config_type": "TEQuantizationParams",
                    "training_recipe": {"override_quantized_autocast": True},
                },
                "mxfp8": {
                    "transformer_engine_config_type": "TEQuantizationParams",
                    "training_recipe": {
                        "fp8_quantization_recipe": "mxfp8",
                        "fp8_format": "e4m3",
                        "override_quantized_autocast": True,
                        "override_nonquantized_autocast": False,
                        "inherit_model_init_context": True,
                    },
                },
            },
            "matchers": matchers,
        }
    )


def _glob_rule(config: str, pattern: str) -> dict[str, str | bool]:
    """One enabled glob rule of a quantization recipe: modules matching ``pattern`` use ``config``."""
    return {"config": config, "type": "glob", "pattern": pattern, "enabled": True}
