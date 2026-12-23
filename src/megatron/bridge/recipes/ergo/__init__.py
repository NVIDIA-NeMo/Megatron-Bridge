# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from megatron.bridge.recipes.ergo.gb200.ergo import (
    ERGO_DEFAULT_LORA_TARGETS,
    ergo_peft_64gpu_gb200_bf16_config,
)

__all__ = [
    "ERGO_DEFAULT_LORA_TARGETS",
    "ergo_peft_64gpu_gb200_bf16_config",
]
