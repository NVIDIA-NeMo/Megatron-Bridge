# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo-1 GB200 PEFT (shared-outer LoRA) library recipes."""

from __future__ import annotations

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.peft.base import PEFT
from megatron.bridge.peft.lora import LoRA
from megatron.bridge.recipes.common import _peft_common
from megatron.bridge.recipes.utils.dataset_utils import default_peft_config
from megatron.bridge.recipes.utils.environment_utils import COMMON_RECIPE_ENV_VARS
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.mixed_precision import bf16_mixed


ERGO_DEFAULT_LORA_TARGETS: list[str] = [
    "linear_qkv",
    "linear_proj",
    "linear_fc1",
    "linear_fc2",
]


def ergo_peft_64gpu_gb200_bf16_config(
    hf_path: str,
    peft_scheme: str | PEFT = "lora",
    *,
    static_mxfp8_expert_dq: bool = True,
    emulate_mxfp8_expert_act: bool = False,
    emulate_fp8_global_kv: bool = False,
) -> ConfigContainer:
    """Return an Ergo-1 LoRA PEFT config for 64 GB200 GPUs (TP=4, PP=1, CP=1, EP=64, ETP=1).

    Configures unmerged BF16 LoRA (rank=32, alpha=64, dropout=0.0,
    ``experts_shared_outer_loras=True``) targeting attention, dense L0 FFN,
    shared experts, and all 256 routed experts, with full layer-level activation
    recompute and optional load-time SM100 MXFP8 expert base dequantization.
    """
    cfg = _peft_common()
    bridge = AutoBridge.from_hf_pretrained(hf_path)
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.model = bridge.get_model_config()

    cfg.model.tensor_model_parallel_size = 4
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_dtype = None
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 64
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = True
    cfg.model.seq_length = 6144
    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.moe_token_dispatcher_type = "alltoall"
    cfg.model.moe_router_force_load_balancing = False
    cfg.model.bias_activation_fusion = False
    cfg.model.recompute_granularity = "full"
    cfg.model.recompute_method = "uniform"
    cfg.model.recompute_num_layers = 1

    cfg.model.ergo_static_mxfp8_expert_dq = static_mxfp8_expert_dq
    cfg.model.ergo_emulate_mxfp8_expert_act = emulate_mxfp8_expert_act
    cfg.model.ergo_emulate_fp8_global_kv = emulate_fp8_global_kv

    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False, overlap_moe_expert_parallel_comm=False)
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True

    cfg.optimizer.lr = 1e-5
    cfg.optimizer.min_lr = 1e-5
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.98
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.clip_grad = 1.0
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32

    cfg.mixed_precision = bf16_mixed()
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.check_for_nan_in_grad = True

    if isinstance(peft_scheme, str) and peft_scheme.lower() == "lora":
        peft_cfg: PEFT = LoRA(
            dim=32,
            alpha=64,
            dropout=0.0,
            target_modules=list(ERGO_DEFAULT_LORA_TARGETS),
            experts_shared_outer_loras=True,
        )
    elif isinstance(peft_scheme, str):
        peft_cfg = default_peft_config(peft_scheme)
        peft_cfg.dim = 32
        peft_cfg.alpha = 64
        peft_cfg.dropout = 0.0
        peft_cfg.target_modules = list(ERGO_DEFAULT_LORA_TARGETS)
        if hasattr(peft_cfg, "experts_shared_outer_loras"):
            peft_cfg.experts_shared_outer_loras = True
    else:
        peft_cfg = peft_scheme
    cfg.peft = peft_cfg

    cfg.env_vars = {
        **COMMON_RECIPE_ENV_VARS,
        "NCCL_NVLS_ENABLE": "0",
        "NCCL_CUMEM_ENABLE": "1",
        "NCCL_MNNVL_ENABLE": "1",
        "WANDB_MODE": "disabled",
    }
    return cfg


__all__ = [
    "ERGO_DEFAULT_LORA_TARGETS",
    "ergo_peft_64gpu_gb200_bf16_config",
]
