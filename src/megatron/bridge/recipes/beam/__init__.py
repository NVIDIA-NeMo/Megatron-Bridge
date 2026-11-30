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

from megatron.bridge.recipes.beam.gb200 import *  # noqa: F403
from megatron.bridge.recipes.beam.h200 import *  # noqa: F403


__all__ = [
    "beam_pretrain_64gpu_gb200_bf16_config",
    "beam_sft_64gpu_gb200_bf16_config",
    "beam_peft_32gpu_gb200_bf16_config",
    "beam_peft_8gpu_h200_nvfp4_config",
    "beam_peft_32gpu_h200_nvfp4_config",
    "beam_peft_32gpu_h200_bf16_config",
    "beam_peft_16gpu_h200_bf16_config",
    "beam_pretrain_128gpu_h200_bf16_config",
    "beam_sft_128gpu_h200_bf16_config",
]
