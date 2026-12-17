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
"""VRNVL72 performance recipes for Nemotron 3 and 3.5."""

from megatron.bridge.perf_recipes._common import _enable_ncclep
from megatron.bridge.perf_recipes.environment import COMMON_PERF_ENV_VARS
from megatron.bridge.perf_recipes.nemotronh.common import (
    ConfigContainer,
    _enable_nemotron_3_5_lightning_full_iteration,
)
from megatron.bridge.perf_recipes.nemotronh.gb300.nemotronh import (
    _build_nemotron_3_5_lightning_gb300_bf16,
    _build_nemotron_3_5_lightning_gb300_mxfp8,
    _build_nemotron_3_nano_gb300_bf16,
    _build_nemotron_3_nano_gb300_mxfp8,
    _build_nemotron_3_super_gb300_bf16,
    _build_nemotron_3_super_gb300_mxfp8,
    _build_nemotron_3_super_gb300_nvfp4,
    _nemotron_3_ultra_gb300_fp8mx_config,
    nemotron_3_nano_pretrain_8gpu_gb300_nvfp4_config,
    nemotron_3_ultra_pretrain_256gpu_gb300_nvfp4_config,
)


def _enable_nemotron_3_nano_vrnvl72_stack(cfg: ConfigContainer) -> None:
    """Move a Nemotron 3 Nano GB300 base to NCCL EP and the full-iteration CUDA graph for VRNVL72."""
    _enable_ncclep(cfg)
    # Static receive buffers without paged stash, device-side expert counts and full-iteration capture.
    _enable_nemotron_3_5_lightning_full_iteration(cfg)
    # 1.2 instead of 1.5: the same MXFP8 step time with less memory, and less padding work for the BF16
    # op-fuser activation, which runs over the whole static buffer.
    cfg.model.moe_expert_rank_capacity_factor = 1.2
    # Expert dispatch/combine is exposed at 16 SMs on VRNVL72; 64 SMs shortens the step.
    cfg.model.moe_flex_dispatcher_num_sms = 64
    # Fused top-k/score routing further shortens the VRNVL72 step.
    cfg.model.moe_router_fusion = True
    # The full-iteration graph copies every batch tensor into static buffers each step, and the model
    # never reads the dense attention mask.
    cfg.dataset.create_attention_mask = False


def nemotron_3_nano_pretrain_8gpu_vrnvl72_bf16_config() -> ConfigContainer:
    """Nemotron 3 Nano pretrain: 8× VRNVL72, BF16 with TE op fuser and full-iteration CUDA graph, NCCL EP."""
    cfg = _build_nemotron_3_nano_gb300_bf16()
    cfg.model.use_transformer_engine_op_fuser = True
    cfg.model.moe_mlp_glu_interleave_size = 32
    _enable_nemotron_3_nano_vrnvl72_stack(cfg)
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    # No NCCL_EP_COMBINE_SMS: a 128-SM combine budget lengthens this BF16 step.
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
        # NCCL EP dispatcher mode and one GPU per rank.
        "NCCL_EP_HT_EM_PULL_PUSH": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # Use cuDNN LayerNorm for this measured baseline.
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def nemotron_3_nano_pretrain_8gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """Nemotron 3 Nano pretrain: 8× VRNVL72, MXFP8 with full-iteration CUDA graph, NCCL EP."""
    cfg = _build_nemotron_3_nano_gb300_mxfp8()
    cfg.model.use_transformer_engine_op_fuser = True
    cfg.model.moe_mlp_glu_interleave_size = 32
    cfg.mixed_precision.fp8_dot_product_attention = True
    _enable_nemotron_3_nano_vrnvl72_stack(cfg)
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
        # NCCL EP dispatcher mode and one GPU per rank.
        "NCCL_EP_HT_EM_PULL_PUSH": 1,
        # Combine pushes with twice the dispatch SM budget.
        "NCCL_EP_COMBINE_SMS": 128,
        # Transformer Engine overlap settings for this model.
        "CUDNNFE_CLUSTER_OVERLAP_MARGIN": 8,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # Use cuDNN LayerNorm for this measured baseline.
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def nemotron_3_nano_pretrain_8gpu_vrnvl72_nvfp4_config() -> ConfigContainer:
    """Nemotron 3 Nano pretrain: 8× VRNVL72, NVFP4 (alias of GB300)."""
    cfg = nemotron_3_nano_pretrain_8gpu_gb300_nvfp4_config()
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
        # HybridEP topology for the target system.
        "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 8,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVLINK_DOMAIN_SIZE": 72,
        "USE_MNNVL": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # Use cuDNN LayerNorm for this measured baseline.
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
        # NVFP4 fast-math path.
        "NVTE_USE_FAST_MATH": 1,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def nemotron_3_super_pretrain_64gpu_vrnvl72_bf16_config() -> ConfigContainer:
    """Nemotron 3 Super pretrain: 64× VRNVL72, BF16, NCCL EP (alias of GB300)."""
    cfg = _build_nemotron_3_super_gb300_bf16()
    _enable_ncclep(cfg)
    # Device-side expert token counts: the legacy grouped MLP path syncs tokens_per_expert to the
    # host every layer, which serializes the CPU behind the GPU when dispatch is fast.
    cfg.model.moe_use_grouped_tensor = True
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
        # NCCL EP dispatcher mode and one GPU per rank.
        "NCCL_EP_HT_EM_PULL_PUSH": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def nemotron_3_super_pretrain_64gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """Nemotron 3 Super pretrain: 64× VRNVL72, MXFP8 with full-iteration CUDA graph, NCCL EP."""
    cfg = _build_nemotron_3_super_gb300_mxfp8()
    _enable_ncclep(cfg)
    # Device-side expert token counts: the legacy grouped MLP path syncs tokens_per_expert to the
    # host every layer, which serializes the CPU behind the GPU when dispatch is fast.
    cfg.model.moe_use_grouped_tensor = True
    cfg.mixed_precision.fp8_dot_product_attention = True
    cfg.model.expert_model_parallel_size = 8
    # Fused top-k/score routing shortens the VRNVL72 step.
    cfg.model.moe_router_fusion = True
    # Static expert buffers (capacity factor 1.5) without the paged stash: the stash's copies cost step
    # time, and the extra activation memory fits on VRNVL72.
    cfg.model.moe_paged_stash = False
    # Expert dispatch/combine is exposed at 32 SMs on VRNVL72; 64 SMs shortens the step.
    cfg.model.moe_flex_dispatcher_num_sms = 64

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
        # NCCL EP dispatcher mode and one GPU per rank.
        "NCCL_EP_HT_EM_PULL_PUSH": 1,
        # Combine pushes with twice the dispatch SM budget.
        "NCCL_EP_COMBINE_SMS": 128,
        # Transformer Engine overlap settings for this model.
        "CUDNNFE_CLUSTER_OVERLAP_MARGIN": 8,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def nemotron_3_super_pretrain_64gpu_vrnvl72_nvfp4_config() -> ConfigContainer:
    """Nemotron 3 Super pretrain: 64× VRNVL72, NVFP4 with full-iteration CUDA graph, NCCL EP."""
    cfg = _build_nemotron_3_super_gb300_nvfp4()
    _enable_ncclep(cfg)
    # Device-side expert token counts: the legacy grouped MLP path syncs tokens_per_expert to the
    # host every layer, which serializes the CPU behind the GPU when dispatch is fast.
    cfg.model.moe_use_grouped_tensor = True
    cfg.model.expert_model_parallel_size = 16
    # Fused top-k/score routing shortens the VRNVL72 step.
    cfg.model.moe_router_fusion = True
    # Static expert buffers (capacity factor 1.5) without the paged stash: the stash's copies cost step
    # time, and the extra activation memory fits on VRNVL72.
    cfg.model.moe_paged_stash = False
    # Expert dispatch/combine is exposed at 32 SMs on VRNVL72; 64 SMs shortens the step.
    cfg.model.moe_flex_dispatcher_num_sms = 64
    # FP4 primary weights, so the experts stop re-quantizing their weights every microbatch. The shared Super
    # helper turns them off for Megatron-FSDP, which this recipe doesn't use.
    cfg.mixed_precision.fp4_param_gather = True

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
        # NCCL EP dispatcher mode and one GPU per rank.
        "NCCL_EP_HT_EM_PULL_PUSH": 1,
        # Combine pushes with twice the dispatch SM budget.
        "NCCL_EP_COMBINE_SMS": 128,
        # Transformer Engine overlap settings for this model.
        "CUDNNFE_CLUSTER_OVERLAP_MARGIN": 8,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # BF16 MTP experts bypass the op-fuser and need capacity-aware grouped GEMM.
        "NVTE_GROUPED_LINEAR_USE_FUSED_GROUPED_GEMM": 1,
        # NVFP4 fast-math path.
        "NVTE_USE_FAST_MATH": 1,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def nemotron_3_ultra_pretrain_256gpu_vrnvl72_fp8mx_config(*, num_gpus: int = 256) -> ConfigContainer:
    """Nemotron 3 Ultra pretrain: 256× VRNVL72, MXFP8 (alias of GB300).

    Args:
        num_gpus: Launch GPU count used to size HSDP optimizer instances.
            Defaults to the canonical 256-GPU benchmark allocation.
    """
    cfg = _nemotron_3_ultra_gb300_fp8mx_config(
        num_gpus=num_gpus,
        expert_model_parallel_size=64,
        global_batch_size=256,
    )
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL user-buffer and launch settings. NVLS backs the symmetric-memory GTP collectives.
        # Rubin doubles NCCL's default NVLS channels (48 vs 24 per NVLink domain), and NVLS buffer
        # memory scales with them, so keep the Blackwell channel count and chunk size.
        "NCCL_NVLS_ENABLE": 1,
        "NCCL_NVLS_CHUNKSIZE": 131072,
        "NCCL_NVLS_NCHANNELS": 24,
        # Current implementation of symm-mem registration of GTP AG/RS buffers is not compatible with NCCL2, leading to silent fallback to RING collectives.
        "TORCH_DIST_USE_NCCL2": 0,
        # NCCL 2.31 moves registered all-gathers above 8M elements to the copy engines, which are
        # slower than the symmetric kernels on Rubin; keep every GTP all-gather on the symmetric kernels.
        "NCCL_SYM_CE_THRESHOLD": 1099511627776,
        # NCCL EP dispatcher mode and one GPU per rank.
        "NCCL_EP_HT_EM_PULL_PUSH": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # Use cuDNN normalization kernels for the VRNVL72 performance candidate.
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
        # Required by fine-grained activation offloading to avoid offloading weights.
        "NVTE_CPU_OFFLOAD_V1": 1,
        # Enable TE's CuteDSL fused grouped MLP kernel on Rubin.
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def nemotron_3_ultra_pretrain_256gpu_vrnvl72_nvfp4_config(*, num_gpus: int = 256) -> ConfigContainer:
    """Nemotron 3 Ultra pretrain: 256× VRNVL72, NVFP4 (alias of GB300).

    Args:
        num_gpus: Retained for compatibility; sharding is rack-local and the
            distributed-optimizer instance count is fixed at one.
    """
    cfg = nemotron_3_ultra_pretrain_256gpu_gb300_nvfp4_config(num_gpus=num_gpus)
    # Keep process settings next to the recipe so users can see the exact benchmark environment.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        # CUDA stream scheduling for this model and parallel layout.
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        # CUDA graph and allocator behavior for this recipe.
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        # NCCL user-buffer and launch settings. NVLS backs the symmetric-memory GTP collectives.
        # Rubin doubles NCCL's default NVLS channels (48 vs 24 per NVLink domain), and NVLS buffer
        # memory scales with them, so keep the Blackwell channel count and chunk size.
        "NCCL_NVLS_ENABLE": 1,
        "NCCL_NVLS_CHUNKSIZE": 131072,
        "NCCL_NVLS_NCHANNELS": 24,
        # Current implementation of symm-mem registration of GTP AG/RS buffers is not compatible with NCCL2, leading to silent fallback to RING collectives.
        "TORCH_DIST_USE_NCCL2": 0,
        # NCCL 2.31 moves registered all-gathers above 8M elements to the copy engines, which are
        # slower than the symmetric kernels on Rubin; keep every GTP all-gather on the symmetric kernels.
        "NCCL_SYM_CE_THRESHOLD": 1099511627776,
        # NCCL EP dispatcher mode and one GPU per rank.
        "NCCL_EP_HT_EM_PULL_PUSH": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # Use cuDNN normalization kernels for the VRNVL72 performance candidate.
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
        # Required by fine-grained activation offloading to avoid offloading weights.
        "NVTE_CPU_OFFLOAD_V1": 1,
        # Enable TE's CuteDSL fused grouped MLP kernel on Rubin.
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
        # NVFP4 fast-math path.
        "NVTE_USE_FAST_MATH": 1,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def nemotron_3_5_lightning_pretrain_8gpu_vrnvl72_bf16_config() -> ConfigContainer:
    """Nemotron 3.5 Lightning pretrain: 8× VRNVL72, BF16, NCCL EP (alias of GB300)."""
    cfg = _build_nemotron_3_5_lightning_gb300_bf16()
    _enable_ncclep(cfg)
    # Device-side expert token counts: the legacy grouped MLP path syncs tokens_per_expert to the
    # host every layer, which serializes the CPU behind the GPU when dispatch is fast.
    cfg.model.moe_use_grouped_tensor = True
    # Expert dispatch/combine is exposed at 16 SMs on VRNVL72; 32 SMs shortens the step.
    cfg.model.moe_hybridep_num_sms = 32
    # Fused top-k/score routing further shortens the VRNVL72 step.
    cfg.model.moe_router_fusion = True
    # Offload MoE expert activations to host memory: the current Rubin base image ships a Transformer
    # Engine without TE PR #3273, whose fused cross entropy holds an extra fp32 gradient per loss head.
    # Revert this offload once the Rubin image picks up TE PR #3273:
    # https://github.com/NVIDIA/TransformerEngine/pull/3273
    cfg.model.fine_grained_activation_offloading = True
    cfg.model.offload_modules = ["expert_fc1", "moe_act"]

    # Keep the VRNVL72 launch environment explicit instead of inheriting it from GB300.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 1,
        "NCCL_NVLS_ENABLE": 0,
        # NCCL EP dispatcher mode and one GPU per rank.
        "NCCL_EP_HT_EM_PULL_PUSH": 1,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_CPU_OFFLOAD_V1": 1,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def nemotron_3_5_lightning_pretrain_8gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """Nemotron 3.5 Lightning pretrain: 8× VRNVL72, MXFP8 with full-iteration CUDA graph, NCCL EP."""
    cfg = _build_nemotron_3_5_lightning_gb300_mxfp8()
    cfg.model.recompute_modules = []
    cfg.model.use_transformer_engine_op_fuser = True
    cfg.mixed_precision.fp8_dot_product_attention = True
    _enable_ncclep(cfg)
    _enable_nemotron_3_5_lightning_full_iteration(cfg)
    # Expert dispatch/combine is exposed at 16 SMs on VRNVL72; 32 SMs shortens the step.
    cfg.model.moe_hybridep_num_sms = 32
    # Fused top-k/score routing further shortens the VRNVL72 step.
    cfg.model.moe_router_fusion = True

    # Keep the VRNVL72 launch environment explicit instead of inheriting it from GB300.
    cfg.env_vars = {
        **COMMON_PERF_ENV_VARS,
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        "NCCL_GRAPH_REGISTER": 0,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
        "TORCH_NCCL_AVOID_RECORD_STREAMS": 0,
        "NCCL_NVLS_ENABLE": 0,
        # NCCL EP dispatcher mode and one GPU per rank.
        "NCCL_EP_HT_EM_PULL_PUSH": 1,
        "CUDNNFE_CLUSTER_OVERLAP_MARGIN": 8,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
    }
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg
