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

"""GB300 benchmark recipes for Nemotron 3.5 Super VL."""

from megatron.bridge.perf_recipes.environment import COMMON_PERF_ENV_VARS
from megatron.bridge.recipes.nemotronh_multimodal.gb300.nemotron_35_super_vl import (
    nemotron_35_super_vl_pretrain_64gpu_gb300_fp8mx_config as _library_pretrain_64gpu_gb300_fp8mx_config,
)
from megatron.bridge.recipes.utils.dataset_utils import build_dataset_config
from megatron.bridge.training.config import ConfigContainer


# The mock rows are sequential token ids and include the checkpoint's ``<image>`` placeholder id. The library
# recipe was measured with the placeholder moved to this id, which no mock row contains, so every row is text-only.
_TEXT_ONLY_IMAGE_TOKEN_INDEX = 131000


def nemotron_35_super_vl_pretrain_64gpu_gb300_fp8mx_config() -> ConfigContainer:
    """Return the 64-GB300 MXFP8 throughput benchmark for Nemotron 3.5 Super VL.

    The benchmark is the library recipe of the same name (``megatron.bridge.recipes.nemotronh_multimodal.gb300``)
    on the text-only mock rows that recipe was measured with, for 50 steps and without checkpoints. The model,
    parallel layout, precision, NCCL EP stack, natural routing, optimizer and batch shape are read from the library
    recipe on every call, so a change there changes this benchmark as well. The library recipe's docstring gives
    its measurements, what they do not cover, and the launch requirements: 16 nodes inside one NVL72 block and a
    Megatron-Core that declares the NCCL EP wire-format fields.

    Unlike the other benchmark recipes, this one does not call ``_benchmark_common``, which would force load
    balancing, turn the Transformer Engine op fuser off and drop the FP32 gradient reduction. The benchmark would
    then no longer run the configuration the library recipe ships.

    Select it with ``scripts/performance/setup_experiment.py --domain nemotron_omni``, which runs the Nemotron Omni
    forward step. ``scripts/training/train.sh --recipe`` resolves this name to the library recipe.

    Returns:
        The Super-VL GB300 MXFP8 benchmark configuration.

    Raises:
        ValueError: If the installed Megatron-Core does not declare the NCCL EP wire-format fields.
    """
    cfg = _library_pretrain_64gpu_gb300_fp8mx_config()

    # Text-only mock rows, built the way ``scripts/training/run_recipe.py --dataset mock`` builds them.
    cfg.dataset = build_dataset_config(cfg, "mock")
    cfg.model.image_token_index = _TEXT_ONLY_IMAGE_TOKEN_INDEX
    # Benchmark a fixed model shape: the synthetic tokenizer must not resize the embedding and output layers.
    cfg.tokenizer.use_tokenizer_vocab_size = False

    cfg.train.train_iters = 50
    cfg.scheduler.lr_decay_iters = cfg.train.train_iters

    cfg.checkpoint.save = None
    cfg.checkpoint.load = None
    cfg.checkpoint.async_save = False

    # Keep process settings next to the recipe so users can see the exact benchmark environment. The values are
    # the library recipe's; test_nemotron_35_super_vl_gb300_perf_recipes.py fails when the two differ.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # Allocator and NCCL stream behavior of the hardware recipes.
        "NCCL_GRAPH_REGISTER": 0,
        "NCCL_NVLS_ENABLE": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL EP dispatcher mode: pull dispatch and push combine, which keeps the staging buffers small.
        "NCCL_EP_HT_EM_PULL_PUSH": 1,
        # Transformer Engine kernels for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
        "NVTE_FLASH_ATTN_V4": 0,
    }
    return cfg
