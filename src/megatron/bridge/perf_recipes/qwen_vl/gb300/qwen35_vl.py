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
"""GB300 performance recipes for Qwen3.5-VL."""

import torch

from megatron.bridge.perf_recipes._common import _enable_ncclep
from megatron.bridge.perf_recipes.environment import COMMON_PERF_ENV_VARS
from megatron.bridge.perf_recipes.qwen_vl.common import (
    CommOverlapConfig,
    ConfigContainer,
    _benchmark_common,
    _enable_mok_megakernel,
    _enable_partial_cuda_graphs,
    _perf_precision,
    _qwen35_vl_common,
    _qwen35_vl_post,
    _select_gdn_kernel_backend,
    qwen35_vl_35b_a3b_pretrain_mock_config,
    qwen35_vl_122b_a10b_pretrain_mock_config,
    qwen35_vl_397b_a17b_pretrain_mock_config,
)


def _build_qwen35_vl_35b_a3b_gb300_bf16() -> ConfigContainer:
    """Shared HybridEP BF16 base for the Qwen3.5-VL 35B-A3B GB300 recipes."""
    cfg = qwen35_vl_35b_a3b_pretrain_mock_config()
    cfg.mixed_precision = _perf_precision("bf16")
    _qwen35_vl_common(cfg)

    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.context_parallel_size = 1
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.expert_model_parallel_size = 8
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = 4

    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_token_dispatcher_type = "flex"

    cfg.comm_overlap = CommOverlapConfig(
        tp_comm_overlap=True,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
    )

    _benchmark_common(cfg)
    _qwen35_vl_post(cfg)
    _enable_partial_cuda_graphs(cfg)
    _select_gdn_kernel_backend(cfg, "transformer_engine")
    return cfg


def qwen35_vl_35b_a3b_pretrain_8gpu_gb300_bf16_config() -> ConfigContainer:
    """Qwen3.5-VL 35B-A3B pretrain: 8× GB300, BF16, EP=8, NCCL EP."""
    cfg = _build_qwen35_vl_35b_a3b_gb300_bf16()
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
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg


def qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8cs_config() -> ConfigContainer:
    """Qwen3.5-VL 35B-A3B pretrain: 8× GB300, FP8 current-scaling."""
    cfg = _build_qwen35_vl_35b_a3b_gb300_bf16()
    cfg.mixed_precision = _perf_precision("fp8_cs")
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


def _build_qwen35_vl_35b_a3b_gb300_fp8mx() -> ConfigContainer:
    """Shared MXFP8 base for the Qwen3.5-VL 35B-A3B GB300 and VRNVL72 MXFP8 recipes."""
    cfg = _build_qwen35_vl_35b_a3b_gb300_bf16()
    cfg.mixed_precision = _perf_precision("fp8_mx")
    return cfg


def qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_config() -> ConfigContainer:
    """Qwen3.5-VL 35B-A3B pretrain: 8× GB300, MXFP8, MoE layers on the MoK megakernel."""
    cfg = _build_qwen35_vl_35b_a3b_gb300_fp8mx()

    # MoK megakernel for the MoE layers, in place of HybridEP and the CuTe DSL grouped MLP (which the VRNVL72 MXFP8
    # recipe keeps). MoK replaces the expert MLP that the CuTe DSL path fuses, Megatron-Core rejects MoK with the op
    # fuser, and MoK reads non-interleaved FC1 weights, so neither the op fuser nor the GLU interleaving is set here.
    #
    # Padding mask: the mock samples are padded to 4,096 positions. The dataset passes a padding mask to the MoE
    # layers, which then route no padding token, as the real-data runs that tuned these settings did. It also lets
    # Megatron-Core keep the MoE layers in the CUDA graph without forced load balancing (see _enable_mok_megakernel).
    cfg.dataset.return_padding_mask = True
    #
    # Each rank routes MBS 4 x 4096 = 16,384 positions to 8 of 256 experts and holds 32 experts (EP 8). Only the
    # real tokens are routed. The schedule and buffers below are sized for every position (16,384 x 8 = 131,072
    # rows on average, plus up to 255 rows of padding per local expert, 32 x 255 = 8,160), so they also hold with
    # the mask off.
    _enable_mok_megakernel(
        cfg,
        {
            # Schedule capacity: max(2, ceil(EP x 1.25)) = 10 times the every-position mean, 1,310,720 rows. MoK
            # never drops tokens, and a rank that receives more rows than this traps on the device. Holding every
            # route of the EP group on one rank, plus its padding, needs 9 times that mean, so no routing can trap,
            # with or without the mask: this also covers real routing (forced load balancing off). 1.25 is the
            # multiplier of the validated 35B-A3B runs, which ran EP 4, where it gives 5 times the mean. At EP 8 the
            # schedule is twice as large, which grows MoK's launch grids and a few small flag arrays and costs a
            # little speed.
            "schedule_capacity_multiplier": 1.25,
            # Routed rows that MoK buffers per pass. 163,840 = 1.25 x 131,072 holds every position's rows (at most
            # 131,072 + 8,160) in one pass, also at EP 4 (at most 131,072 + 64 x 255), so the backward never replays.
            "macrobatch_size": 163840,
            # Rows per communication/compute overlap step, and the SMs that move tokens in the forward and backward
            # (MoK's defaults: 4,096 rows, 40 and 28 SMs). The fastest values of a sweep of the MoE layer at this
            # token shape with the padding positions masked (EP 4, on GB300), and the values of the validated
            # 35B-A3B runs with padding masked. With every position routed, 64 and 52 SMs were fastest instead: the
            # mask leaves a rank far fewer rows to move, and fewer communication SMs leave more SMs to the expert
            # GEMMs. They change speed only, not results.
            "minibatch_size": 8192,
            "fwd_num_comm_sms": 36,
            "bwd_num_comm_sms": 36,
        },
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
        # NCCL user-buffer and launch settings.
        "NCCL_NVLS_ENABLE": 0,
        # HybridEP topology for the target system. Unused while MoK runs, since MoK builds no HybridEP dispatcher;
        # kept for the native path (see _enable_mok_megakernel for what else it needs).
        "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 8,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVLINK_DOMAIN_SIZE": 72,
        "USE_MNNVL": 1,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        # Gate for the single grouped expert weights that _enable_mok_megakernel selects. Transformer Engine checks
        # it when it builds the grouped linear layers; without it, it keeps per-expert weights, which MoK refuses.
        "NVTE_GROUPED_LINEAR_SINGLE_PARAM": 1,
    }
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg


def qwen35_vl_122b_a10b_pretrain_32gpu_gb300_bf16_config() -> ConfigContainer:
    """Qwen3.5-VL 122B-A10B pretrain: 32× GB300, BF16, EP=32."""
    cfg = qwen35_vl_122b_a10b_pretrain_mock_config()
    cfg.mixed_precision = _perf_precision("bf16")
    _qwen35_vl_common(cfg)

    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.context_parallel_size = 1
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.expert_model_parallel_size = 32
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 2

    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_token_dispatcher_type = "flex"

    cfg.model.cuda_graph_impl = "transformer_engine"
    cfg.model.cuda_graph_scope = ["moe_router", "moe_preprocess"]

    cfg.comm_overlap = CommOverlapConfig(
        tp_comm_overlap=True,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
    )

    _benchmark_common(cfg)
    _qwen35_vl_post(cfg)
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


def qwen35_vl_122b_a10b_pretrain_32gpu_gb300_fp8cs_config() -> ConfigContainer:
    """Qwen3.5-VL 122B-A10B pretrain: 32× GB300, FP8 current-scaling."""
    cfg = qwen35_vl_122b_a10b_pretrain_32gpu_gb300_bf16_config()
    cfg.mixed_precision = _perf_precision("fp8_cs")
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


def qwen35_vl_122b_a10b_pretrain_32gpu_gb300_fp8mx_config() -> ConfigContainer:
    """Qwen3.5-VL 122B-A10B pretrain: 32× GB300, MXFP8."""
    cfg = qwen35_vl_122b_a10b_pretrain_32gpu_gb300_bf16_config()
    cfg.mixed_precision = _perf_precision("fp8_mx")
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


def qwen35_vl_397b_a17b_pretrain_64gpu_gb300_bf16_config() -> ConfigContainer:
    """Qwen3.5-VL 397B-A17B pretrain: 64× GB300, BF16, EP=64."""
    cfg = qwen35_vl_397b_a17b_pretrain_mock_config()
    cfg.mixed_precision = _perf_precision("bf16")
    _qwen35_vl_common(cfg)

    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.context_parallel_size = 1
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.expert_model_parallel_size = 32
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.train.global_batch_size = 1024
    cfg.train.micro_batch_size = 1

    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_token_dispatcher_type = "flex"

    cfg.comm_overlap = CommOverlapConfig(
        tp_comm_overlap=True,
        overlap_grad_reduce=False,
        overlap_param_gather=False,
    )

    _benchmark_common(cfg)
    _qwen35_vl_post(cfg)
    _enable_partial_cuda_graphs(cfg)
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


def qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8cs_config() -> ConfigContainer:
    """Qwen3.5-VL 397B-A17B pretrain: 64× GB300, FP8 current-scaling."""
    cfg = qwen35_vl_397b_a17b_pretrain_64gpu_gb300_bf16_config()
    cfg.mixed_precision = _perf_precision("fp8_cs")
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


def _build_qwen35_vl_397b_a17b_gb300_fp8mx() -> ConfigContainer:
    """Shared MXFP8 base for the Qwen3.5-VL 397B-A17B GB300 and VRNVL72 recipes."""
    cfg = qwen35_vl_397b_a17b_pretrain_64gpu_gb300_bf16_config()
    cfg.mixed_precision = _perf_precision("fp8_mx")
    return cfg


def qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8mx_config() -> ConfigContainer:
    """Qwen3.5-VL 397B-A17B pretrain: 64× GB300, MXFP8, MoE layers on the MoK megakernel.

    Matches the tuned 64× GB300 configuration: on top of the MXFP8 base it runs the MoE layers on the MoK megakernel
    and adds vision-encoder CUDA graphs, the precision-aware optimizer with BF16 Adam moments, selective recompute,
    128-token HybridEP dispatch and preprocessing chunks (unused while MoK runs), and a LayerNorm SM margin of 16.
    """
    cfg = _build_qwen35_vl_397b_a17b_gb300_fp8mx()

    # MoK megakernel for the MoE layers, in place of HybridEP and the grouped MLP (see the 35B MXFP8 recipe above for
    # why the CuTe DSL grouped MLP is not set). The VRNVL72 recipe builds on _build_qwen35_vl_397b_a17b_gb300_fp8mx
    # and keeps its own dispatcher and grouped MLP.
    #
    # Padding mask: the MoE layers route no padding token, as in the real-data runs that tuned these settings; see
    # the 35B MXFP8 recipe above.
    cfg.dataset.return_padding_mask = True
    #
    # Each rank routes MBS 1 x 4096 positions to 10 of 512 experts and holds 16 experts (EP 32). Only the real
    # tokens are routed. With every position routed (mask off) a rank would receive 4,096 x 10 = 40,960 rows on
    # average, plus up to 16 x 255 = 4,080 rows of expert padding; the schedule and buffers hold that too.
    _enable_mok_megakernel(
        cfg,
        {
            # Schedule capacity: max(2, ceil(EP x 0.125)) = 4 times the every-position mean, 163,840 rows. A rank
            # that receives more traps on the device. That holds forced load balancing with or without the mask
            # (3.6 times the most a rank holds with every position routed), and real routing with the mask while
            # at most 15,976 positions of the EP group's microbatch are unmasked. Real routing without the mask needs
            # a multiplier above 1.0 (33 times the mean).
            "schedule_capacity_multiplier": 0.125,
            # Routed rows that MoK buffers per pass: 49,152 holds even every position's 40,960 + 4,080 rows in one
            # pass. MoK sizes every routed buffer of a MoE layer, and the routed activations it keeps for the
            # backward, by this value, so its default of 131,072 would only make them 2.7 times larger.
            "macrobatch_size": 49152,
            # Rows per communication/compute overlap step, and the SMs that move tokens in the forward and backward
            # (MoK's defaults: 4,096 rows, 40 and 28 SMs). The fastest joint values of a sweep of the MoE layer at
            # this shape with the padding positions masked (EP 32, on GB200), and the values of the validated
            # 397B-A17B GB300 runs with padding masked. With every position routed, 8,192 rows with 64 and 60 SMs
            # were fastest instead. They change speed only, not results.
            "minibatch_size": 4096,
            "fwd_num_comm_sms": 40,
            "bwd_num_comm_sms": 36,
        },
    )

    # Vision-encoder CUDA graph. The cap (vision patches per microbatch) is the largest real-data vision sequence
    # measured at MBS 1 plus 5%; the 784-patch mock images fit and are padded to it on every replay. Raise it with
    # MBS or images per sample. The graphed encoder applies the 2D rotary embedding (a static graph input refilled
    # on every replay), and images that share a microbatch attend to each other and to the padding.
    cfg.model.vision_cuda_graph_impl = "transformer_engine"
    cfg.model.vision_cuda_graph_scope = ["attn", "mlp"]
    cfg.model.max_vision_cuda_graph_seq_length = 1029

    # FP32 main parameters and gradients, BF16 Adam moments.
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16

    # Selective recompute, which _qwen35_vl_common turns off for the shared perf settings.
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_modules = ["core_attn", "gdn_norm_out"]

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
        # HybridEP topology for the target system. Unused while MoK runs, like the next group, since MoK builds no
        # HybridEP dispatcher; kept for the native path (see _enable_mok_megakernel for what else it needs).
        "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 32,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVLINK_DOMAIN_SIZE": 72,
        "USE_MNNVL": 1,
        # HybridEP dispatch and preprocessing chunks (HybridEP's default is 64).
        "NUM_OF_TOKENS_PER_CHUNK_DISPATCH_API": 128,
        "NUM_OF_TOKENS_PER_CHUNK_PREPROCESSING_API": 128,
        # Transformer Engine overlap settings for this model.
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 16,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 16,
        # Gate for the single grouped expert weights that _enable_mok_megakernel selects. Transformer Engine checks
        # it when it builds the grouped linear layers; without it, it keeps per-expert weights, which MoK refuses.
        "NVTE_GROUPED_LINEAR_SINGLE_PARAM": 1,
    }
    cfg.forward_step = "megatron.bridge.models.qwen_vl.qwen3_vl_step:forward_step"
    return cfg
