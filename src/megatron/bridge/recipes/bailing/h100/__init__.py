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
"""Bailing H100 recipe exports."""

from megatron.bridge.recipes.bailing.h100.ling_v3_flash import (
    ling_v3_flash_sft_64gpu_h100_fsdp_256k_bf16_config,
    ling_v3_flash_sft_64gpu_h100_fsdp_bf16_config,
    ling_v3_flash_sft_64gpu_h100_fsdp_offload_bf16_config,
    ling_v3_flash_sft_64gpu_h100_pp4_bf16_config,
    ling_v3_flash_sft_64gpu_h100_pp4_offload_bf16_config,
)
from megatron.bridge.recipes.bailing.h100.ling_v3_tiny_base import (
    ling_v3_tiny_base_sft_8gpu_h100_bf16_config,
    ling_v3_tiny_base_sft_config,
)


__all__ = [
    "ling_v3_flash_sft_64gpu_h100_fsdp_256k_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_fsdp_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_fsdp_offload_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_pp4_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_pp4_offload_bf16_config",
    "ling_v3_tiny_base_sft_8gpu_h100_bf16_config",
    "ling_v3_tiny_base_sft_config",
]
