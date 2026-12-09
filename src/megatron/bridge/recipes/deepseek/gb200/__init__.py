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
"""GB200 recipes for DeepSeek V4 Flash."""

from megatron.bridge.recipes.deepseek.gb200.deepseek_v4 import (
    deepseek_v4_flash_peft_openmath_thinking_packed_gb200_config,
    deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config,
    deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config,
    deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config,
    deepseek_v4_flash_pretrain_64gpu_gb200_bf16_fsdp_config,
    deepseek_v4_flash_pretrain_64gpu_gb200_bf16_muon_config,
    deepseek_v4_flash_pretrain_64gpu_gb200_bf16_packed_cp_deterministic_config,
    deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config,
    deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config,
    deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_deterministic_config,
    deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config,
    deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_deterministic_config,
    deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config,
    deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_deterministic_config,
    deepseek_v4_flash_sft_openmath_thinking_packed_gb200_config,
)


__all__ = [
    "deepseek_v4_flash_peft_openmath_thinking_packed_gb200_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_packed_cp_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_deterministic_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_fsdp_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_muon_config",
    "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config",
    "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config",
    "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_deterministic_config",
    "deepseek_v4_flash_sft_openmath_thinking_packed_gb200_config",
]
