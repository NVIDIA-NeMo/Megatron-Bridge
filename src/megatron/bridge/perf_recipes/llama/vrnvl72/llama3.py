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
"""VRNVL72 performance recipes for Llama 3."""

from megatron.bridge.perf_recipes.environment import COMMON_PERF_ENV_VARS
from megatron.bridge.perf_recipes.llama.common import (
    ConfigContainer,
)
from megatron.bridge.perf_recipes.llama.gb300.llama3 import (
    llama3_8b_pretrain_8gpu_gb300_bf16_config,
    llama3_8b_pretrain_8gpu_gb300_fp8cs_config,
    llama3_8b_pretrain_8gpu_gb300_fp8mx_config,
    llama3_8b_pretrain_8gpu_gb300_nvfp4_config,
    llama3_70b_pretrain_64gpu_gb300_bf16_config,
    llama3_70b_pretrain_64gpu_gb300_fp8mx_config,
    llama3_70b_pretrain_64gpu_gb300_nvfp4_config,
)


def llama3_8b_pretrain_8gpu_vrnvl72_bf16_config() -> ConfigContainer:
    """LLaMA 3 8B pretrain: 8× VRNVL72, BF16 (alias of GB300)."""
    cfg = llama3_8b_pretrain_8gpu_gb300_bf16_config()
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def llama3_8b_pretrain_8gpu_vrnvl72_fp8cs_config() -> ConfigContainer:
    """LLaMA 3 8B pretrain: 8× VRNVL72, FP8-CS (alias of GB300)."""
    cfg = llama3_8b_pretrain_8gpu_gb300_fp8cs_config()
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def llama3_8b_pretrain_8gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """LLaMA 3 8B pretrain: 8× VRNVL72, FP8-MX (alias of GB300)."""
    cfg = llama3_8b_pretrain_8gpu_gb300_fp8mx_config()
    cfg.mixed_precision.fp8_dot_product_attention = True
    cfg.model.fused_single_qkv_rope = True
    # TE SwiGLU kernel; MCore requires bias_activation_fusion off with it.
    cfg.model.use_te_activation_func = True
    cfg.model.bias_activation_fusion = False
    cfg.dataset.create_attention_mask = False
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def llama3_8b_pretrain_8gpu_vrnvl72_nvfp4_config() -> ConfigContainer:
    """LLaMA 3 8B pretrain: 8× VRNVL72, NVFP4 (alias of GB300)."""
    cfg = llama3_8b_pretrain_8gpu_gb300_nvfp4_config()
    # NVFP4BlockScaling takes fp8_dpa from this field, so DPA runs in FP8 under the FP4 recipe.
    cfg.mixed_precision.fp8_dot_product_attention = True
    cfg.model.fused_single_qkv_rope = True
    # TE SwiGLU kernel; MCore requires bias_activation_fusion off with it.
    cfg.model.use_te_activation_func = True
    cfg.model.bias_activation_fusion = False
    cfg.dataset.create_attention_mask = False
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # NVFP4 fast-math path.
        "NVTE_USE_FAST_MATH": 1,
        # FP8 recipe TE uses for the DPA enabled above.
        "NVTE_DPA_FP8_RECIPE": "MXFP8BlockScaling",
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def llama3_70b_pretrain_64gpu_vrnvl72_bf16_config() -> ConfigContainer:
    """LLaMA 3 70B pretrain: 64× VRNVL72, BF16 (alias of GB300)."""
    cfg = llama3_70b_pretrain_64gpu_gb300_bf16_config()
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 1,
        "NCCL_CTA_POLICY": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # Use cuDNN LayerNorm for this measured baseline.
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def llama3_70b_pretrain_64gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """LLaMA 3 70B pretrain: 64× VRNVL72, FP8-MX (alias of GB300)."""
    cfg = llama3_70b_pretrain_64gpu_gb300_fp8mx_config()
    # 20/21/21/18 layers per PP rank; the last virtual stage holds 2 layers plus the output layer and loss.
    cfg.model.pipeline_model_parallel_layout = "Et*4|t*5|t*5|t*4|(t*4|)*15,ttL"
    cfg.mixed_precision.fp8_dot_product_attention = True
    cfg.model.fused_single_qkv_rope = True
    # TE SwiGLU kernel; MCore requires bias_activation_fusion off with it.
    cfg.model.use_te_activation_func = True
    cfg.model.bias_activation_fusion = False
    cfg.dataset.create_attention_mask = False
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # Pipeline communication tuning for this layout.
        "NCCL_P2P_NET_CHUNKSIZE": 2097152,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def llama3_70b_pretrain_64gpu_vrnvl72_nvfp4_config() -> ConfigContainer:
    """LLaMA 3 70B pretrain: 64× VRNVL72, NVFP4 (alias of GB300)."""
    cfg = llama3_70b_pretrain_64gpu_gb300_nvfp4_config()
    # 20/21/21/18 layers per PP rank; the last virtual stage holds 2 layers plus the output layer and loss.
    cfg.model.pipeline_model_parallel_layout = "Et*4|t*5|t*5|t*4|(t*4|)*15,ttL"
    # NVFP4BlockScaling takes fp8_dpa from this field, so DPA runs in FP8 under the FP4 recipe.
    cfg.mixed_precision.fp8_dot_product_attention = True
    # Keep parameters in BF16 (the NVFP4 preset turns FP4 parameters on), as the tuned Llama 3.1 recipes do.
    cfg.mixed_precision.fp4_param_gather = False
    cfg.mixed_precision.fp4_param = False
    cfg.model.fused_single_qkv_rope = True
    # TE SwiGLU kernel; MCore requires bias_activation_fusion off with it.
    cfg.model.use_te_activation_func = True
    cfg.model.bias_activation_fusion = False
    cfg.dataset.create_attention_mask = False
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # Pipeline communication tuning for this layout.
        "NCCL_P2P_NET_CHUNKSIZE": 2097152,
        # NVFP4 fast-math path.
        "NVTE_USE_FAST_MATH": 1,
        # FP8 recipe TE uses for the DPA enabled above.
        "NVTE_DPA_FP8_RECIPE": "MXFP8BlockScaling",
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg
