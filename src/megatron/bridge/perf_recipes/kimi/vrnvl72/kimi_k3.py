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
"""Experimental native-Hybrid Kimi K3 8K MXFP8 benchmarks for VRNVL72.

The model, parallel layout and optimizer match the GB300 benchmarks. Requires
the pinned Megatron-Core dev stack, Rubin builds of Transformer Engine, MoK and
FLA Attention Residuals, and the Emerging-Optimizers release the GB300
benchmarks use. These random-init mock-data benchmarks force balanced expert
routing and do not establish convergence.
"""

from megatron.bridge.perf_recipes.environment import COMMON_PERF_ENV_VARS
from megatron.bridge.perf_recipes.kimi.gb300.kimi_k3 import (
    _FULL_DECODER_PATTERN,
    _MTP_PATTERN,
    _PROXY_DECODER_PATTERN,
    _kimi_k3_config,
)
from megatron.bridge.training.config import ConfigContainer


def _kimi_k3_vrnvl72_config(
    *, decoder_pattern: str, pp_blocks: tuple[int, ...], mtp_pattern: str | None
) -> ConfigContainer:
    """Build the GB300 benchmark geometry with the VRNVL72 process environment."""
    cfg = _kimi_k3_config(decoder_pattern=decoder_pattern, pp_blocks=pp_blocks, mtp_pattern=mtp_pattern)
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
        # Allocator behavior for this recipe.
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        "NCCL_GRAPH_REGISTER": 0,
        "NCCL_DEBUG": "VERSION",
        # Transformer Engine kernels and overlap settings for this model.
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 0,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 0,
        # PyTorch 26.11's nccl2 default backend fails the compact Muon parameter all_gather when a
        # bucket's first two ranks own nothing (pytorch#200585); use the legacy backend.
        "TORCH_DIST_USE_NCCL2": 0,
    }
    return cfg


def kimi_k3_pretrain_64gpu_vrnvl72_fp8mx_proxy_config() -> ConfigContainer:
    """Build a full-width, 24-block Kimi K3 proxy with PP1/EP64 and no MTP on 64 VRNVL72 GPUs.

    Requires the pinned MCore dev stack. Uses mock data and forced balanced
    routing to validate execution and measure this reduced-depth workload.
    The ordinary PP1 schedule does not emulate PP4's in-flight microbatches
    or establish full-model memory fit, throughput or convergence.
    """
    return _kimi_k3_vrnvl72_config(decoder_pattern=_PROXY_DECODER_PATTERN, pp_blocks=(24,), mtp_pattern=None)


def kimi_k3_pretrain_256gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """Build the full 93-block Kimi K3 benchmark with PP4/EP64 and MTP1 on 256 VRNVL72 GPUs.

    The model, parallel layout and optimizer match the GB300 full benchmark. The
    environment matches the VRNVL72 proxy and also disables FLA's TileLang
    backend, so KDA runs FLA's Triton kernels. Requires the pinned MCore dev
    stack. Random initialization, mock data and forced balanced routing make
    this a performance benchmark rather than a convergence recipe.
    """
    cfg = _kimi_k3_config(decoder_pattern=_FULL_DECODER_PATTERN, pp_blocks=(24, 24, 24, 21), mtp_pattern=_MTP_PATTERN)
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
        # Allocator behavior for this recipe.
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        "NCCL_GRAPH_REGISTER": 0,
        "NCCL_DEBUG": "VERSION",
        # Transformer Engine kernels and overlap settings for this model.
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 0,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 0,
        # PyTorch 26.11's nccl2 default backend fails the compact Muon parameter all_gather when a
        # bucket's first two ranks own nothing (pytorch#200585); use the legacy backend.
        "TORCH_DIST_USE_NCCL2": 0,
        # With FLA's default TileLang KDA backward (chunk_kda_bwd_wy_dqkg_fused), PP4 runs stalled before step 1:
        # a last-stage rank stopped in its first KDA backward while the pipeline waited on it. The root cause
        # is not identified. Remove once this recipe moves to MCore's cuDNN KDA backend.
        "FLA_TILELANG": 0,
    }
    return cfg
