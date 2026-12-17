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
"""VRNVL72 performance recipes for Qwen3.5-VL."""

from megatron.bridge.perf_recipes._common import _enable_ncclep
from megatron.bridge.perf_recipes.environment import COMMON_PERF_ENV_VARS
from megatron.bridge.perf_recipes.qwen_vl.common import (
    ConfigContainer,
    _enable_mok_megakernel,
    _select_gdn_kernel_backend,
)
from megatron.bridge.perf_recipes.qwen_vl.gb300.qwen35_vl import (
    _build_qwen35_vl_35b_a3b_gb300_bf16,
    _build_qwen35_vl_35b_a3b_gb300_fp8mx,
    _build_qwen35_vl_397b_a17b_gb300_fp8mx,
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8cs_config,
    qwen35_vl_122b_a10b_pretrain_32gpu_gb300_bf16_config,
    qwen35_vl_122b_a10b_pretrain_32gpu_gb300_fp8cs_config,
    qwen35_vl_122b_a10b_pretrain_32gpu_gb300_fp8mx_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_bf16_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8cs_config,
)


def qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_bf16_config() -> ConfigContainer:
    """Qwen3.5-VL 35B-A3B pretrain: 8× VRNVL72, BF16, NCCL EP (alias of GB300)."""
    cfg = _build_qwen35_vl_35b_a3b_gb300_bf16()
    _enable_ncclep(cfg)
    # Device-side expert token counts: the legacy grouped MLP path syncs tokens_per_expert to the
    # host every layer, which serializes the CPU behind the GPU when dispatch is fast.
    cfg.model.moe_use_grouped_tensor = True
    # The GB300 base selects the cuDNN GDN kernel. On VRNVL72 it was measured only with MXFP8 (against FLA
    # at 35B), so this precision keeps FLA until it is measured too.
    _select_gdn_kernel_backend(cfg, "fla")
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
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg


def qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8cs_config() -> ConfigContainer:
    """Qwen3.5-VL 35B-A3B pretrain: 8× VRNVL72, FP8-CS (alias of GB300)."""
    cfg = qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8cs_config()
    # The GB300 base selects the cuDNN GDN kernel. On VRNVL72 it was measured only with MXFP8 (against FLA
    # at 35B), so this precision keeps FLA until it is measured too.
    _select_gdn_kernel_backend(cfg, "fla")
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
    }
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg


def qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """Qwen3.5-VL 35B-A3B pretrain: 8× VRNVL72, MXFP8, EP=4, MoE layers on the MoK megakernel.

    Starts from the GB300 MXFP8 base (cuDNN GDN, per-layer CUDA graphs, forced load balancing), runs the MoE layers on
    MoK as the GB300 MXFP8 recipe does, and applies EP 4, MBS 4 and the settings of the measured VRNVL72 runs, at
    GBS 1024.
    """
    cfg = _build_qwen35_vl_35b_a3b_gb300_fp8mx()

    # NCCL EP stays the configured dispatcher for the native path; MoK builds no token dispatcher, so it is unused
    # while MoK runs (see _enable_mok_megakernel).
    _enable_ncclep(cfg)
    # Device-side expert token counts: the legacy grouped MLP path syncs tokens_per_expert to the
    # host every layer, which serializes the CPU behind the GPU when dispatch is fast.
    cfg.model.moe_use_grouped_tensor = True

    # EP 4 and MBS 4 as in the measured VRNVL72 runs: each expert-parallel group is one 4-GPU node.
    # GBS 1024 gives 32 microbatches per step on 8 GPUs.
    cfg.model.expert_model_parallel_size = 4
    cfg.train.micro_batch_size = 4
    cfg.train.global_batch_size = 1024

    # The mock VLM loader runs the HF image processor on the CPU. One worker per rank supplies fewer
    # samples than this batch size consumes on VRNVL72, which would make the step wait for data.
    cfg.dataset.num_workers = 8

    # Measured on VRNVL72 with MXFP8: keep the cuDNN GDN kernel that the GB300 base selects.
    _select_gdn_kernel_backend(cfg, "transformer_engine")

    # MoK megakernel for the MoE layers, in place of the NCCL EP dispatch and the CuTe DSL grouped MLP, as in the GB300
    # MXFP8 recipe. Megatron-Core rejects MoK with the op fuser, and MoK reads non-interleaved FC1 weights, builds its
    # own shared expert and does not overlap the dispatch backward with the expert weight gradients, so none of those
    # settings is made here.
    #
    # Padding mask: the mock samples are padded to 4,096 positions. The dataset passes a padding mask to the MoE
    # layers, which then route no padding token (see the GB300 MXFP8 recipe).
    cfg.dataset.return_padding_mask = True
    #
    # Each rank routes MBS 4 x 4096 = 16,384 positions to 8 of 256 experts and holds 64 experts (EP 4). The schedule
    # and buffers are sized for every position (16,384 x 8 = 131,072 rows on average, plus up to 64 x 255 = 16,320
    # rows of padding per rank), so they also hold with the mask off.
    _enable_mok_megakernel(
        cfg,
        {
            # Schedule capacity: max(2, ceil(EP x 1.25)) = 5 times the every-position mean. Holding every route of
            # the EP group on one rank, plus its padding, needs 4.1 times that mean, so no routing can trap, with or
            # without the mask; the multiplier of the GB300 35B recipe and of the validated EP 4 runs.
            "schedule_capacity_multiplier": 1.25,
            # Routed rows buffered per pass: 163,840 holds every position's rows (at most 131,072 + 16,320) in one
            # pass, so the backward never replays.
            "macrobatch_size": 163840,
            # Rows per communication/compute overlap step and the SMs that move tokens in the forward and backward:
            # the fastest values of a sweep of the MoE layer at this shape on VRNVL72 with the padding masked. They
            # change speed only, not results.
            "minibatch_size": 8192,
            "fwd_num_comm_sms": 56,
            "bwd_num_comm_sms": 52,
        },
    )

    # Vision-encoder CUDA graph. The cap is the number of vision patches per microbatch: a longer
    # vision sequence stops the run, and a shorter one is padded to the cap on every replay, so set it
    # to MBS x images per sample x patches per image whenever one of them changes. The Qwen-VL data
    # path resizes each 256x256 mock image twice: qwen_vl_utils snaps it to 252x252, then the HF
    # processor scales it up to at least QWEN_VL_MIN_PIXELS (448 * 448) pixels in area. Each image
    # therefore reaches the encoder as 448x448 = 28x28 patches of 16x16 pixels, 784 patches, and MBS 4
    # gives 3136. With the graph, training runs the encoder as one dense attention over all images of a
    # microbatch (images attend to each other, and padding is not masked); evaluation runs eagerly, per
    # image. Both apply the 2D rotary embedding. vision_cuda_graph_impl = "none" restores per-image
    # attention in training as well.
    cfg.model.vision_cuda_graph_impl = "transformer_engine"
    cfg.model.vision_cuda_graph_scope = ["attn", "mlp"]
    cfg.model.max_vision_cuda_graph_seq_length = 3136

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
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 0,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 0,
        # cuDNN normalization kernels.
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
        # Gate for the single grouped expert weights that _enable_mok_megakernel selects. Transformer Engine checks
        # it when it builds the grouped linear layers; without it, it keeps per-expert weights, which MoK refuses.
        "NVTE_GROUPED_LINEAR_SINGLE_PARAM": 1,
    }
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg


def qwen35_vl_122b_a10b_pretrain_32gpu_vrnvl72_bf16_config() -> ConfigContainer:
    """Qwen3.5-VL 122B-A10B pretrain: 32× VRNVL72, BF16 (alias of GB300)."""
    cfg = qwen35_vl_122b_a10b_pretrain_32gpu_gb300_bf16_config()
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
        "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 32,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVLINK_DOMAIN_SIZE": 72,
        "USE_MNNVL": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    }
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg


def qwen35_vl_122b_a10b_pretrain_32gpu_vrnvl72_fp8cs_config() -> ConfigContainer:
    """Qwen3.5-VL 122B-A10B pretrain: 32× VRNVL72, FP8-CS (alias of GB300)."""
    cfg = qwen35_vl_122b_a10b_pretrain_32gpu_gb300_fp8cs_config()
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
        "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 32,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVLINK_DOMAIN_SIZE": 72,
        "USE_MNNVL": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    }
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg


def qwen35_vl_122b_a10b_pretrain_32gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """Qwen3.5-VL 122B-A10B pretrain: 32× VRNVL72, FP8-MX (alias of GB300)."""
    cfg = qwen35_vl_122b_a10b_pretrain_32gpu_gb300_fp8mx_config()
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
        "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 32,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVLINK_DOMAIN_SIZE": 72,
        "USE_MNNVL": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    }
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg


def qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_bf16_config() -> ConfigContainer:
    """Qwen3.5-VL 397B-A17B pretrain: 64× VRNVL72, BF16, NCCL EP (alias of GB300)."""
    cfg = qwen35_vl_397b_a17b_pretrain_64gpu_gb300_bf16_config()
    _enable_ncclep(cfg)
    # Device-side expert token counts: the legacy grouped MLP path syncs tokens_per_expert to the
    # host every layer, which serializes the CPU behind the GPU when dispatch is fast.
    cfg.model.moe_use_grouped_tensor = True
    _select_gdn_kernel_backend(cfg, "transformer_engine")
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
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg


def qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8cs_config() -> ConfigContainer:
    """Qwen3.5-VL 397B-A17B pretrain: 64× VRNVL72, FP8-CS (alias of GB300)."""
    cfg = qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8cs_config()
    # The GB300 base selects the cuDNN GDN kernel. On VRNVL72 it was measured only with MXFP8 (against FLA
    # at 35B), so this precision keeps FLA until it is measured too.
    _select_gdn_kernel_backend(cfg, "fla")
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
        "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 32,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVLINK_DOMAIN_SIZE": 72,
        "USE_MNNVL": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
    }
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg


def qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8mx_config() -> ConfigContainer:
    """Qwen3.5-VL 397B-A17B pretrain: 64× VRNVL72, MXFP8, EP=32, MoE layers on the MoK megakernel.

    Starts from the GB300 MXFP8 base (cuDNN GDN, per-layer CUDA graphs, forced load balancing), not the tuned GB300
    recipe, runs the MoE layers on MoK as the GB300 MXFP8 recipe does, and adds the settings of the measured VRNVL72
    runs.
    """
    cfg = _build_qwen35_vl_397b_a17b_gb300_fp8mx()
    # NCCL EP stays the configured dispatcher for the native path; MoK builds no token dispatcher, so it is unused
    # while MoK runs (see _enable_mok_megakernel).
    _enable_ncclep(cfg)
    # Device-side expert token counts: the legacy grouped MLP path syncs tokens_per_expert to the
    # host every layer, which serializes the CPU behind the GPU when dispatch is fast.
    cfg.model.moe_use_grouped_tensor = True

    # MBS 1, as in the GB300 base; the vision cap below is set for it.
    cfg.train.micro_batch_size = 1

    # Keep the cuDNN GDN kernel that the GB300 base selects: it measured faster than FLA on VRNVL72 at
    # 35B, and the measured 397B run used it.
    _select_gdn_kernel_backend(cfg, "transformer_engine")

    # MoK megakernel for the MoE layers, in place of the NCCL EP dispatch and the CuTe DSL grouped MLP (see the 35B
    # MXFP8 recipe above for why the op fuser and GLU interleaving are not set).
    #
    # Padding mask: the MoE layers route no padding token; see the 35B MXFP8 recipe above.
    cfg.dataset.return_padding_mask = True
    #
    # Each rank routes MBS 1 x 4096 positions to 10 of 512 experts and holds 16 experts (EP 32). With every position
    # routed (mask off) a rank would receive 4,096 x 10 = 40,960 rows on average, plus up to 16 x 255 = 4,080 rows of
    # expert padding; the schedule and buffers hold that too.
    _enable_mok_megakernel(
        cfg,
        {
            # Schedule capacity: max(2, ceil(EP x 0.125)) = 4 times the every-position mean, as in the GB300 397B
            # recipe. It holds forced load balancing with or without the mask; real routing without the mask needs
            # a multiplier above 1.0.
            "schedule_capacity_multiplier": 0.125,
            # Routed rows buffered per pass: 49,152 holds every position's 40,960 + 4,080 rows in one pass, as in
            # the GB300 397B recipe.
            "macrobatch_size": 49152,
            # Rows per communication/compute overlap step and the SMs that move tokens in the forward and backward:
            # the fastest values of a sweep of the MoE layer at this shape on VRNVL72 (EP 32) with the padding masked.
            # They change speed only, not results.
            "minibatch_size": 4096,
            "fwd_num_comm_sms": 56,
            "bwd_num_comm_sms": 52,
        },
    )

    # Recompute the GDN output norm, as the measured run did in effect. That run also listed core_attn, but
    # all of its attention layers ran inside CUDA graphs, where Megatron-Core does not recompute. The vision
    # encoder inherits selective recompute of its attention (vision_recompute_granularity="inherit"); inside
    # the vision CUDA graph below that has no effect either, but it applies once the vision graph is off.
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_modules = ["gdn_norm_out"]

    # Vision-encoder CUDA graph with the cap for MBS 1: each 256x256 mock image reaches the encoder as
    # 784 patches (see the 35B recipe above). Set the cap to MBS x images per sample x patches per image
    # whenever one of them changes. As in the 35B recipe, images that share a microbatch attend to each
    # other in the graphed encoder.
    cfg.model.vision_cuda_graph_impl = "transformer_engine"
    cfg.model.vision_cuda_graph_scope = ["attn", "mlp"]
    cfg.model.max_vision_cuda_graph_seq_length = 784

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
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 16,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 16,
        # Gate for the single grouped expert weights that _enable_mok_megakernel selects. Transformer Engine checks
        # it when it builds the grouped linear layers; without it, it keeps per-expert weights, which MoK refuses.
        "NVTE_GROUPED_LINEAR_SINGLE_PARAM": 1,
    }
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg
