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
"""VRNVL72 performance recipes for Llama 2."""

from megatron.bridge.perf_recipes.environment import COMMON_PERF_ENV_VARS
from megatron.bridge.perf_recipes.llama.common import (
    ConfigContainer,
)
from megatron.bridge.perf_recipes.llama.gb300.llama2 import (
    llama2_70b_peft_8gpu_gb300_nvfp4_config,
    llama2_70b_peft_72gpu_gb300_fp8ds_config,
)


def llama2_70b_peft_8gpu_vrnvl72_nvfp4_config() -> ConfigContainer:
    """Llama 2 70B LoRA: 8× VRNVL72, NVFP4, GBS=8, seq_length=8192 (alias of GB300)."""
    cfg = llama2_70b_peft_8gpu_gb300_nvfp4_config()
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 1,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # NVFP4 quantization: no random Hadamard transform and no 2D weight quantization.
        "NVTE_NVFP4_DISABLE_2D_QUANTIZATION": 1,
        "NVTE_NVFP4_DISABLE_RHT": 1,
        # Attention stays FP8 with delayed scaling next to the NVFP4 linear layers.
        "NVTE_DPA_FP8_FORMAT": "HYBRID",
        "NVTE_DPA_FP8_RECIPE": "DelayedScaling",
        "NVTE_DPA_FP8DS_AMAX_ALGO": "max",
        "NVTE_DPA_FP8DS_AMAX_HISTLEN": 4,
        "NVTE_DPA_FP8DS_REDUCE_AMAX": 1,
    }
    return cfg


def llama2_70b_peft_72gpu_vrnvl72_fp8ds_config() -> ConfigContainer:
    """Llama 2 70B LoRA: 72× VRNVL72, FP8 DS, GBS=9, seq_length=8192 (GB300 layout with VR200 LR)."""
    cfg = llama2_70b_peft_72gpu_gb300_fp8ds_config()
    cfg.optimizer.lr = 0.00045
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 1,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    }
    return cfg
