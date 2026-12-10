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
"""GB200 pretraining, SFT, and PEFT recipes for DeepSeek V4 Flash."""

import dataclasses

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.models.deepseek.deepseek_v4_bridge import (
    deepseek_v4_supports_blackwell_fused_kernels,
    set_deepseek_v4_pipeline_model_parallel_layout,
)
from megatron.bridge.models.deepseek.deepseek_v4_data import FixedTHDMockDatasetConfig
from megatron.bridge.recipes.common import _pretrain_common
from megatron.bridge.recipes.deepseek.h100.deepseek_v4 import (
    DEEPSEEK_V4_FLASH_HF_PATH,
    _deepseek_v4_mxfp8_quant_recipe,
)
from megatron.bridge.recipes.utils.determinism_utils import apply_determinism_overrides
from megatron.bridge.recipes.utils.environment_utils import COMMON_RECIPE_ENV_VARS, DETERMINISM_ENV_VARS
from megatron.bridge.recipes.utils.optimizer_utils import (
    distributed_fused_adam_with_cosine_annealing,
    distributed_muon_with_cosine_annealing,
)
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.mixed_precision import bf16_mixed, bf16_with_mxfp8_mixed
from megatron.bridge.utils.cuda_graph import set_cuda_graph_modules


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config() -> ConfigContainer:
    """DeepSeek-V4-Flash BF16 pre-training on 64-GPU GB200 (PP=8, EP=8).

    The core 64-GPU topology completed 1k-step convergence runs with fused DSA
    indexer and loss, HybridEP, grouped GEMM, permute fusion, and selective
    recompute. The current router fusion was also exercised by the derived
    library recipe's 64-GPU 100-step run.

    Note: set checkpoint.save_optim=False when using HybridEP.
    """
    use_fused_mhc = deepseek_v4_supports_blackwell_fused_kernels()
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(DEEPSEEK_V4_FLASH_HF_PATH, trust_remote_code=True).get_model_config()

    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 8
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 8
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.seq_length = 4096
    cfg.model.params_dtype = torch.bfloat16

    cfg.model.account_for_embedding_in_pipeline_split = False
    cfg.model.account_for_loss_in_pipeline_split = False
    cfg.model.num_layers_in_first_pipeline_stage = None
    cfg.model.num_layers_in_last_pipeline_stage = None
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)

    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.attention_backend = "auto"
    cfg.model.dsa_kernel_backend = "cudnn"
    cfg.model.apply_rope_fusion = True
    cfg.model.use_fused_mhc = use_fused_mhc
    cfg.model.mhc_norm_eps_inside_sqrt = not use_fused_mhc  # fused mHC only supports eps outside the sqrt
    cfg.model.dsa_indexer_loss_coeff = 0.01
    cfg.model.dsa_indexer_use_sparse_loss = True

    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_flex_dispatcher_num_sms = 16
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_router_fusion = True
    cfg.model.moe_aux_loss_coeff = 0.0
    cfg.model.moe_router_force_load_balancing = False
    cfg.model.moe_pad_experts_for_cuda_graph_inference = True
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    cfg.model.recompute_granularity = "selective"
    # MCore does not support mHC recompute together with activation offloading.
    cfg.model.recompute_modules = ["moe_act", "mla_up_proj"]
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.fine_grained_activation_offloading = True
    cfg.model.offload_modules = ["core_attn", "attn_proj"]
    cfg.model.fine_grained_offloading_max_inflight_offloads = 2
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_scope = "full"
    cfg.model.cuda_graph_warmup_steps = 3

    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    cfg.tokenizer.make_vocab_size_divisible_by = cfg.model.make_vocab_size_divisible_by
    cfg.tokenizer.tensor_model_parallel_size = cfg.model.tensor_model_parallel_size
    cfg.tokenizer.rank = 0

    cfg.dataset.blend = None
    cfg.dataset.blend_per_split = None
    cfg.dataset.seq_length = 4096
    cfg.dataset.num_workers = 8
    cfg.dataset.skip_getting_attention_mask_from_dataset = True
    cfg.dataset.dataloader_type = "single"

    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 5
    cfg.train.manual_gc_eval = 5
    cfg.validation.eval_interval = 2000
    cfg.validation.eval_iters = 32

    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 2000
    cfg.checkpoint.async_save = False
    cfg.dist.enable_megatron_core_experimental = True

    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False)
    cfg.comm_overlap.overlap_grad_reduce = True
    cfg.comm_overlap.delay_wgrad_compute = False
    cfg.comm_overlap.overlap_moe_expert_parallel_comm = False

    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.env_vars = {
        **COMMON_RECIPE_ENV_VARS,
        "NVTE_CPU_OFFLOAD_V1": 1,
    }
    return cfg


def _apply_deepseek_v4_determinism_overrides(cfg: ConfigContainer) -> None:
    """Apply the shared determinism overrides and pin mHC to the fused cuTile backend.

    The mHC implementation is pinned here instead of being derived from the GPU of the host that
    builds the config. The cuTile backend has a kernel for every mHC operation, including the
    fused projection, RMS norm and compute_h. The Triton backend runs that operation with
    ``torch.compile``-generated code, which changed ``h_post`` by one ULP in some GB300 runs. It
    also keeps an FP32 copy of the residual stream for backward, and with PP=8 that ran pipeline
    stage 0 out of memory on GB200. Fused mHC puts the norm epsilon outside the square root.

    The parameter all-gather of the distributed optimizer also runs synchronously. Until MCore
    #7337, mHC reads its projection weight without waiting for an overlapped parameter
    all-gather, so a rank could compute with the previous step's weight.

    Two Megatron-LM PRs add fields that make the gradient sums independent of how the ranks are
    placed on NVLink racks. The helper sets each field only when the installed Megatron-Core has
    it:

    - #10418 adds ``OptimizerConfig.deterministic_mode``. It sums the squared gradient norm over
      all ranks in a fixed rank order.
    - #10429 adds ``DistributedDataParallelConfig.deterministic_mode``. It reduce-scatters the
      data-parallel gradients in a fixed rank order.
    """
    apply_determinism_overrides(cfg)
    cfg.ddp.overlap_param_gather = False
    cfg.optimizer.overlap_param_gather = False
    if cfg.comm_overlap is not None:
        cfg.comm_overlap.overlap_param_gather = False
    cfg.model.use_fused_mhc = True
    cfg.model.mhc_norm_eps_inside_sqrt = False  # fused mHC only supports eps outside the sqrt
    cfg.model.mhc_fused_backend = "cutile"
    for sub_config in (cfg.optimizer, cfg.ddp):
        if any(field.name == "deterministic_mode" for field in dataclasses.fields(sub_config)):
            sub_config.deterministic_mode = True


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config() -> ConfigContainer:
    """Return a deterministic DeepSeek-V4-Flash BF16 pretrain config for 64 GB200 GPUs (PP=8, EP=8).

    Wraps :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config` and applies
    :func:`~megatron.bridge.recipes.utils.determinism_utils.apply_determinism_overrides`, then pins
    fused mHC to its cuTile backend. All other settings stay the base recipe's.

    Requirements:

    - An SM10x GPU (GB200 or GB300). Under deterministic mode the CSA layers use cuDNN's
      deterministic sparse-attention backward, which needs SM10x and nvidia-cudnn-frontend >= 1.29.
    - Transformer Engine >= 2.20. Earlier versions have a write race in the fused MoE permute
      backward (router-probability gradient), and this recipe keeps permute fusion on.
    - The ``cuda-tile`` package, for the cuTile mHC kernels.

    Two runs on different allocations match bit for bit only when the allocations meet two
    conditions. Each GB200 or GB300 NVL72 rack is one NVLink domain, and NCCL ring sums that
    span racks add in an order that follows the rack layout:

    - Each data-parallel gradient reduce-scatter group must sit inside one rack. In this recipe a
      group is 8 ranks on 2 consecutive nodes, so launch with a Slurm ``--segment`` that is a
      multiple of 2. Each recipe below gives its own group size.
    - The squared gradient norm is all-reduced over all 64 ranks. Megatron-Core sums it in a
      fixed rank order only with Megatron-LM PR #10418 and ``optimizer.deterministic_mode``.
      Without that change, two runs match only on the same rack layout, because the norm, and so
      the gradient-clipping factor, can change by one ULP.

    For packed (THD) sequences with context parallelism, use
    :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_packed_cp_deterministic_config`.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config()
    _apply_deepseek_v4_determinism_overrides(cfg)

    # Keep the exact process environment visible on the recipe.
    cfg.env_vars = {
        **COMMON_RECIPE_ENV_VARS,
        **DETERMINISM_ENV_VARS,
        "NVTE_CPU_OFFLOAD_V1": 1,
    }
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config() -> ConfigContainer:
    """Return the deterministic DeepSeek-V4-Flash BF16 64-GPU config with a smaller EP group (PP=8, EP=4).

    Same as :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`, except that
    each expert-parallel group spans one node (EP=4) and the experts are data-parallel over two
    groups. The requirements and the rack-layout conditions are the same, with ``--segment`` a
    multiple of 2.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config()
    cfg.model.expert_model_parallel_size = 4
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config() -> ConfigContainer:
    """Return the deterministic DeepSeek-V4-Flash BF16 64-GPU config with an interleaved pipeline.

    Same as :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`, except that
    it uses PP=4 with four virtual stages per rank (VPP=4) and EP=16. Each EP group spans four
    nodes, so they must share one NVLink domain for HybridEP. The requirements are the same.
    Each data-parallel gradient group is 16 ranks on 4 nodes, so launch with a Slurm
    ``--segment`` that is a multiple of 4.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config()
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.virtual_pipeline_model_parallel_size = 4
    cfg.model.expert_model_parallel_size = 16
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_packed_cp_deterministic_config() -> ConfigContainer:
    """Return the deterministic DeepSeek-V4-Flash BF16 64-GPU config with packed sequences and CP=2.

    Same as :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`, except that
    it uses PP=4, EP=8 and context parallelism CP=2 on packed (THD) sequences. The data is
    :class:`~megatron.bridge.models.deepseek.deepseek_v4_data.FixedTHDMockDatasetConfig`: one
    synthetic document and one pad token in each pack. Run it with the ``dsv4_step`` forward step.

    Requirements, in addition to those of the PP=8 recipe:

    - Megatron-Core a8eb64673c (PR #8194) or later. Older commits reject deterministic mode with
      packed sequences or context parallelism.

    The pad token leaves the two context ranks with different numbers of valid targets, so the
    loss is normalized by the valid-token count summed over all ranks
    (``calculate_per_token_loss``). Megatron-Core then needs ``average_in_collective=False``.

    Each data-parallel times context-parallel gradient group is 16 ranks on 4 nodes. Without
    Megatron-LM PR #10429, launch with a Slurm ``--segment`` that is a multiple of 4. With
    ``--segment=2`` a group can span two racks, and the gradients of runs on different
    allocations then differ from step 1 on.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config()
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.context_parallel_size = 2
    # dsv4_step supplies contiguous tokens at the HybridModel boundary and at each attention layer.
    cfg.model.attention_cp_layout = "contiguous"
    cfg.model.linear_cp_layout = "contiguous"
    # Weight every valid token the same, whichever context rank holds it.
    cfg.model.calculate_per_token_loss = True
    cfg.ddp.average_in_collective = False
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)
    cfg.dataset = FixedTHDMockDatasetConfig(
        seq_length=cfg.model.seq_length,
        vocab_size=cfg.model.vocab_size,
        seed=1234,
        metadata_capacity=8,
    )
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_fsdp_config() -> ConfigContainer:
    """Return the experimental BF16 FSDP v2 recipe for 64 GB200 GPUs.

    Uses TP1/PP1/CP1/EP32, full dense and expert sharding, whole-MoE recompute,
    activation offload, no FSDP prefetch, and manual GC every 20 steps. Full-
    iteration CUDA graphs use GroupedTensor experts and a rank capacity factor
    of four. Fused mHC stays enabled and gradient accumulation fusion is disabled.

    The corresponding experimental configuration measured 6.136 s/step over steps 31-100
    of a 100-step pretrained-checkpoint DCLM run at sequence length 4096 and
    global batch 256 on 64 GB200 GPUs. That study used an earlier Bridge/Core
    runtime with external finite/overflow guards and 97 replays on every rank.
    Current-main full-model qualification remains pending. The native capacity
    overflow handler retries in eager dropless mode; such retries must not be
    counted as successful graph replay. This is not a long-run convergence or
    checkpoint-I/O claim. The measured run released unused allocator cache before
    capture; that diagnostic intervention is not installed by this recipe.
    Supply the dataset and tokenizer through the launcher. The current Bridge
    FSDP v2 contract rejects pretrained_checkpoint; this recipe's native bring-up
    path starts from random initialization, not the measured pretrained weights.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config()
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.expert_model_parallel_size = 32
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)
    cfg.model.use_fused_mhc = True
    cfg.model.mhc_norm_eps_inside_sqrt = False
    cfg.model.gradient_accumulation_fusion = False
    cfg.model.recompute_modules = ["moe"]
    cfg.model.moe_use_grouped_tensor = True
    cfg.model.moe_expert_rank_capacity_factor = 4.0
    cfg.model.moe_pad_expert_input_to_capacity = False
    cfg.model.cuda_graph_impl = "full_iteration"
    cfg.model.cuda_graph_warmup_steps = 3
    cfg.model.use_te_rng_tracker = True
    cfg.rng.te_rng_tracker = True
    cfg.rerun_state_machine.check_for_nan_in_loss = False

    cfg.dist.use_megatron_fsdp = True
    cfg.dist.distributed_timeout_minutes = 60
    cfg.ddp.use_megatron_fsdp = True
    cfg.ddp.megatron_fsdp_version = 2
    cfg.ddp.use_distributed_optimizer = False
    cfg.optimizer.use_distributed_optimizer = False
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.ddp.expert_data_parallel_sharding_strategy = "optim_grads_params"
    cfg.ddp.outer_dp_sharding_strategy = "no_shard"
    cfg.ddp.expert_outer_dp_sharding_strategy = "no_shard"
    cfg.ddp.num_distributed_optimizer_instances = 1
    cfg.ddp.megatron_fsdp_main_params_dtype = torch.float32
    cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
    cfg.ddp.megatron_fsdp_grad_comm_dtype = torch.float32
    cfg.ddp.suggested_communication_unit_size = 0
    cfg.checkpoint.ckpt_format = "fsdp_dtensor"
    cfg.train.manual_gc_interval = 20
    cfg.scheduler.lr_decay_iters = cfg.train.train_iters
    cfg.env_vars = {
        **cfg.env_vars,
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,graph_capture_record_stream_reuse:True",
    }
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config() -> ConfigContainer:
    """DeepSeek-V4-Flash MXFP8 pre-training on 64-GPU GB200 (PP=8, EP=8).

    Note: set checkpoint.save_optim=False when using HybridEP.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config()

    # Keep cuDNN attention enabled when indexer training is disabled.
    cfg.model.dsa_indexer_loss_coeff = 0.0
    cfg.model.dsa_indexer_use_sparse_loss = False
    cfg.model.recompute_modules = ["moe_act", "mla_up_proj"]

    opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=2000,
        lr_decay_iters=cfg.train.train_iters,
        max_lr=2.7e-4,
        min_lr=2.7e-5,
        weight_decay=0.1,
        clip_grad=1.0,
    )
    opt_cfg.use_precision_aware_optimizer = True
    opt_cfg.main_grads_dtype = torch.float32
    opt_cfg.main_params_dtype = torch.float32
    opt_cfg.exp_avg_dtype = torch.bfloat16
    opt_cfg.exp_avg_sq_dtype = torch.bfloat16
    opt_cfg.adam_beta1 = 0.9
    opt_cfg.adam_beta2 = 0.95
    opt_cfg.adam_eps = 1e-20

    scheduler_cfg.start_weight_decay = 0.1
    scheduler_cfg.end_weight_decay = 0.1
    scheduler_cfg.weight_decay_incr_style = "constant"

    cfg.optimizer = opt_cfg
    cfg.scheduler = scheduler_cfg
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.mixed_precision = bf16_with_mxfp8_mixed()
    cfg.mixed_precision.fp8_param_gather = False
    cfg.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag = False
    cfg.model.moe_router_padding_for_fp8 = True
    cfg.model.quant_recipe = _deepseek_v4_mxfp8_quant_recipe()
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_deterministic_config() -> ConfigContainer:
    """Return a deterministic DeepSeek-V4-Flash MXFP8 pretrain config for 64 GB200 GPUs (PP=8, EP=8).

    Wraps :func:`deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config` and applies the same
    determinism overrides and cuTile mHC as
    :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`. All other settings
    stay the base recipe's. The requirements and the rack-layout conditions are the same, with
    ``--segment`` a multiple of 2.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config()
    _apply_deepseek_v4_determinism_overrides(cfg)

    # Keep the exact process environment visible on the recipe.
    cfg.env_vars = {
        **COMMON_RECIPE_ENV_VARS,
        **DETERMINISM_ENV_VARS,
        "NVTE_CPU_OFFLOAD_V1": 1,
    }
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config() -> ConfigContainer:
    """Return the scalable real-training DeepSeek V4 Flash GB200 config.

    This 64-GPU variant uses PP4/VPP4, EP16, and selective recompute without
    activation offload. Expert capacity, paged stash, CUDA graphs, and forced
    load balancing remain disabled to preserve natural-routing training semantics.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config()

    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 4
    cfg.model.virtual_pipeline_model_parallel_size = 4
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 16
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1

    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_flex_dispatcher_num_sms = 32
    cfg.model.moe_hybridep_num_sms_preprocessing = 108
    cfg.model.moe_mlp_glu_interleave_size = 32
    cfg.model.use_transformer_engine_op_fuser = True
    cfg.model.recompute_modules = ["mhc", "mla_up_proj"]
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None
    cfg.model.fine_grained_offloading_max_inflight_offloads = None
    cfg.model.moe_pad_experts_for_cuda_graph_inference = False
    cfg.model.cuda_graph_impl = "none"
    set_cuda_graph_modules(cfg.model, [])
    cfg.model.use_te_rng_tracker = False
    cfg.rng.te_rng_tracker = False
    cfg.mixed_precision.fp8_param_gather = True
    cfg.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag = True
    cfg.ddp.average_in_collective = False

    cfg.env_vars = {
        **cfg.env_vars,
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 16,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVLINK_DOMAIN_SIZE": 72,
        "USE_MNNVL": 1,
        "NVTE_CPU_OFFLOAD_V1": 0,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 0,
        "NVTE_CUTEDSL_FUSED_GROUPED_MLP": 1,
    }
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_deterministic_config() -> ConfigContainer:
    """Return the deterministic MXFP8 library DeepSeek-V4-Flash config for 64 GB200 GPUs.

    Wraps :func:`deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config` (PP=4, VPP=4, EP=16,
    FP8 parameter all-gather staged in gradient buffers) and applies the same determinism
    overrides and cuTile mHC as
    :func:`deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config`. All other settings
    stay the base recipe's.

    Requirements, in addition to those of the BF16 recipe:

    - Megatron-Core d6911a4801 (PR #7769) or later. Earlier commits accumulate the router
      probability gradient of the Transformer Engine operation-fuser grouped MLP with atomic
      adds, which is not deterministic, and nothing reports it. The PR also applies the
      probabilities after FC2, so the numerics differ from the non-deterministic recipe.

    Each data-parallel gradient group is 16 ranks on 4 nodes, so launch with a Slurm
    ``--segment`` that is a multiple of 4.
    """
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config()
    _apply_deepseek_v4_determinism_overrides(cfg)
    # The FP8 parameter all-gather is staged in gradient buffers, which keeps it overlapped. The
    # required Megatron-Core includes #7337, so mHC waits for it.
    cfg.ddp.overlap_param_gather = True
    cfg.optimizer.overlap_param_gather = True
    if cfg.comm_overlap is not None:
        cfg.comm_overlap.overlap_param_gather = True

    # Keep the base recipe's environment. DETERMINISM_ENV_VARS replaces its
    # NVTE_ALLOW_NONDETERMINISTIC_ALGO with the string "0".
    cfg.env_vars = {**cfg.env_vars, **DETERMINISM_ENV_VARS}
    return cfg


def deepseek_v4_flash_pretrain_64gpu_gb200_bf16_muon_config() -> ConfigContainer:
    """DeepSeek-V4-Flash BF16 Muon pre-training on 64-GPU GB200 (PP=8, EP=8)."""
    cfg = deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config()

    opt_cfg, scheduler_cfg = distributed_muon_with_cosine_annealing(
        muon_momentum=0.95,
        muon_use_nesterov=True,
        muon_scale_mode="unit_rms_norm",
        muon_fp32_matmul_prec="highest",
        muon_num_ns_steps=5,
        muon_extra_scale_factor=0.2,
        lr_warmup_iters=2000,
        lr_decay_iters=cfg.train.train_iters,
        max_lr=2.7e-4,
        min_lr=2.7e-5,
        weight_decay=0.1,
        clip_grad=1.0,
    )
    opt_cfg.optimizer = "muon"
    opt_cfg.adam_beta1 = 0.9
    opt_cfg.adam_beta2 = 0.95
    opt_cfg.adam_eps = 1e-20
    if hasattr(opt_cfg, "muon_coefficient_type"):
        opt_cfg.muon_coefficient_type = "quintic"

    scheduler_cfg.start_weight_decay = 0.1
    scheduler_cfg.end_weight_decay = 0.1
    scheduler_cfg.weight_decay_incr_style = "constant"

    cfg.optimizer = opt_cfg
    cfg.scheduler = scheduler_cfg
    cfg.ddp.use_distributed_optimizer = False
    cfg.ddp.overlap_param_gather = False
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.mixed_precision = bf16_mixed()
    cfg.mixed_precision.grad_reduce_in_fp32 = True
    return cfg


def deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config() -> ConfigContainer:
    """DeepSeek-V4-Flash six-layer proxy, BF16 pre-training on 8-GPU GB200 (EP=8).

    The proxy keeps DeepSeek-V4-Flash's first six blocks and its MTP layer at full width:
    two sliding-window, two CSA (with the DSA indexer) and two HCA attention layers,
    mHC hyper-connections, and 256-expert top-6 MoE whose first three layers are
    hash-routed. Loaded from the same layers of a DeepSeek-V4-Flash checkpoint, each
    kept router sees the inputs it sees in the full model. The recipe keeps the 64-GPU
    library recipe's optimizer, batch, natural-routing and HybridEP execution settings on
    one pipeline stage, in BF16 with the 64-GPU BF16 recipe's DSA indexer loss.

    Note: set checkpoint.save_optim=False when using HybridEP.
    """
    use_fused_mhc = deepseek_v4_supports_blackwell_fused_kernels()
    cfg = _pretrain_common()
    cfg.model = AutoBridge.from_hf_pretrained(DEEPSEEK_V4_FLASH_HF_PATH, trust_remote_code=True).get_model_config()

    # Blocks 0-5 (sliding, sliding, CSA, HCA, CSA, HCA) and the MTP depth. The compression ratios list each hybrid
    # layer: six attention/MoE pairs, then the MTP depth's sliding-window attention and MoE layers.
    cfg.model.hybrid_layer_pattern = "WEWECEHECEHE"
    cfg.model.num_layers = 12
    cfg.model.csa_compress_ratios = [0, 0, 0, 0, 4, 0, 128, 0, 4, 0, 128, 0, 0, 0]
    cfg.model.moe_num_hash_layers = 3
    cfg.model.mtp_num_layers = 1

    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_dtype = torch.bfloat16
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.expert_model_parallel_size = 8
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.seq_length = 4096
    cfg.model.params_dtype = torch.bfloat16

    cfg.model.account_for_embedding_in_pipeline_split = False
    cfg.model.account_for_loss_in_pipeline_split = False
    cfg.model.num_layers_in_first_pipeline_stage = None
    cfg.model.num_layers_in_last_pipeline_stage = None
    set_deepseek_v4_pipeline_model_parallel_layout(cfg.model)

    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.attention_backend = "auto"
    cfg.model.dsa_kernel_backend = "cudnn"
    cfg.model.apply_rope_fusion = True
    cfg.model.use_fused_mhc = use_fused_mhc
    cfg.model.mhc_norm_eps_inside_sqrt = not use_fused_mhc  # fused mHC only supports eps outside the sqrt
    cfg.model.dsa_indexer_loss_coeff = 0.01
    cfg.model.dsa_indexer_use_sparse_loss = True

    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_flex_dispatcher_num_sms = 32
    cfg.model.moe_hybridep_num_sms_preprocessing = 108
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_router_fusion = True
    cfg.model.moe_aux_loss_coeff = 0.0
    cfg.model.moe_router_force_load_balancing = False
    cfg.model.moe_pad_experts_for_cuda_graph_inference = False
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "te"

    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_modules = ["mhc", "mla_up_proj"]
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None
    cfg.model.fine_grained_offloading_max_inflight_offloads = None
    cfg.model.cuda_graph_impl = "none"
    set_cuda_graph_modules(cfg.model, [])
    cfg.model.use_te_rng_tracker = False
    cfg.rng.te_rng_tracker = False

    # Hash routing looks experts up by token ID, so the proxy reads DeepSeek-V4 tokens and keeps the model's
    # 129,280-row vocabulary, which the imported embeddings and routing tables use.
    cfg.tokenizer.tokenizer_model = DEEPSEEK_V4_FLASH_HF_PATH
    cfg.tokenizer.use_tokenizer_vocab_size = False

    cfg.dataset.blend = None
    cfg.dataset.blend_per_split = None
    cfg.dataset.seq_length = 4096
    cfg.dataset.num_workers = 8
    cfg.dataset.skip_getting_attention_mask_from_dataset = True
    cfg.dataset.dataloader_type = "single"

    cfg.train.train_iters = 1_000_000
    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 5
    cfg.train.manual_gc_eval = 5
    cfg.validation.eval_interval = 2000
    cfg.validation.eval_iters = 32

    cfg.logger.log_interval = 10
    cfg.checkpoint.save_interval = 2000
    cfg.checkpoint.async_save = False
    cfg.dist.enable_megatron_core_experimental = True

    opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=2000,
        lr_decay_iters=cfg.train.train_iters,
        max_lr=2.7e-4,
        min_lr=2.7e-5,
        weight_decay=0.1,
        clip_grad=1.0,
    )
    opt_cfg.use_precision_aware_optimizer = True
    opt_cfg.main_grads_dtype = torch.float32
    opt_cfg.main_params_dtype = torch.float32
    opt_cfg.exp_avg_dtype = torch.bfloat16
    opt_cfg.exp_avg_sq_dtype = torch.bfloat16
    opt_cfg.adam_beta1 = 0.9
    opt_cfg.adam_beta2 = 0.95
    opt_cfg.adam_eps = 1e-20

    scheduler_cfg.start_weight_decay = 0.1
    scheduler_cfg.end_weight_decay = 0.1
    scheduler_cfg.weight_decay_incr_style = "constant"

    cfg.optimizer = opt_cfg
    cfg.scheduler = scheduler_cfg
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = False
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_megatron_fsdp = False
    cfg.mixed_precision = bf16_mixed()

    cfg.comm_overlap = CommOverlapConfig(tp_comm_overlap=False)
    cfg.comm_overlap.overlap_grad_reduce = True
    cfg.comm_overlap.delay_wgrad_compute = False
    cfg.comm_overlap.overlap_moe_expert_parallel_comm = False

    cfg.env_vars = {
        **COMMON_RECIPE_ENV_VARS,
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 8,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVLINK_DOMAIN_SIZE": 72,
        "USE_MNNVL": 1,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
        "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 0,
    }
    return cfg


def deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_deterministic_config() -> ConfigContainer:
    """Return a deterministic DeepSeek-V4-Flash six-layer proxy BF16 pretrain config for 8 GB200 GPUs.

    Wraps :func:`deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config` and applies
    :func:`~megatron.bridge.recipes.utils.determinism_utils.apply_determinism_overrides`, then pins
    fused mHC to its cuTile backend. All other settings stay the base recipe's. The base recipe
    turns fused mHC on only when the host that builds the config has an SM10x GPU.

    The proxy runs every DeepSeek-V4 layer type (sliding-window, CSA with the DSA indexer, HCA,
    mHC, hash-routed MoE and MTP) on two nodes, so it is the cheap check for the 64-GPU
    deterministic recipe.

    Requirements:

    - An SM10x GPU (GB200 or GB300). Under deterministic mode the CSA layers use cuDNN's
      deterministic sparse-attention backward, which needs SM10x and nvidia-cudnn-frontend >= 1.29.
    - Transformer Engine >= 2.20. Earlier versions have a write race in the fused MoE permute
      backward (router-probability gradient), and this recipe keeps permute fusion on.

    The proxy keeps the base recipe's unpacked, CP=1 layout.
    """
    cfg = deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config()
    _apply_deepseek_v4_determinism_overrides(cfg)

    # Keep the exact process environment visible on the recipe. NVTE_ALLOW_NONDETERMINISTIC_ALGO
    # comes from DETERMINISM_ENV_VARS.
    cfg.env_vars = {
        **COMMON_RECIPE_ENV_VARS,
        **DETERMINISM_ENV_VARS,
        "CUDA_DEVICE_MAX_CONNECTIONS": 32,
        "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 8,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVLINK_DOMAIN_SIZE": 72,
        "USE_MNNVL": 1,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 20,
        "NVTE_NORM_BWD_USE_CUDNN": 1,
        "NVTE_NORM_FWD_USE_CUDNN": 1,
    }
    return cfg


def deepseek_v4_flash_sft_openmath_thinking_packed_gb200_config() -> ConfigContainer:
    """Return the GB200-optimized offline-packed OpenMath SFT config.

    This variant adds HybridEP dispatch, safe uneven-input padding, fused DSA
    execution, static packed-sequence shapes, and grouped expert GEMMs to the
    hardware-agnostic packed SFT recipe.
    """
    from megatron.bridge.recipes.deepseek.deepseek_v4 import (
        deepseek_v4_flash_sft_openmath_thinking_packed_config,
    )

    cfg = deepseek_v4_flash_sft_openmath_thinking_packed_config()

    cfg.model.dsa_kernel_backend = "cudnn"

    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_flex_dispatcher_num_sms = 16
    cfg.model.moe_shared_expert_overlap = False
    cfg.model.moe_hybridep_pad_uneven_dispatch_inputs = True
    cfg.model.moe_grouped_gemm = True
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_router_fusion = True

    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_modules = ["moe", "mla_up_proj", "layernorm"]
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.calculate_per_token_loss = True
    cfg.model.fine_grained_activation_offloading = True
    cfg.model.offload_modules = ["core_attn", "attn_proj"]
    cfg.model.fine_grained_offloading_max_inflight_offloads = 2

    cfg.dataset.offline_packing_specs.pad_seq_to_mult = 4
    cfg.dataset.offline_packing_specs.pad_cu_seqlens = True
    cfg.dataset.dataset_kwargs = {
        **(cfg.dataset.dataset_kwargs or {}),
        "pad_to_max_length": True,
    }

    cfg.model.cross_entropy_fusion_impl = "te"
    cfg.env_vars = {
        **cfg.env_vars,
        "NVTE_CPU_OFFLOAD_V1": 1,
    }
    return cfg


def deepseek_v4_flash_peft_openmath_thinking_packed_gb200_config() -> ConfigContainer:
    """Return the GB200-optimized packed OpenMath LoRA config."""
    from megatron.bridge.recipes.deepseek.deepseek_v4 import _apply_deepseek_v4_lora

    cfg = deepseek_v4_flash_sft_openmath_thinking_packed_gb200_config()
    _apply_deepseek_v4_lora(cfg)
    # PEFT's smaller training-state footprint also lets this graph avoid activation offload.
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = None
    cfg.env_vars.pop("NVTE_CPU_OFFLOAD_V1", None)

    cfg.model.moe_flex_dispatcher_num_sms = 32
    cfg.model.cuda_graph_impl = "transformer_engine"
    set_cuda_graph_modules(cfg.model, ["moe_router", "moe_preprocess"])
    cfg.model.cuda_graph_warmup_steps = 3
    cfg.model.use_te_rng_tracker = True
    cfg.rng.te_rng_tracker = True
    cfg.env_vars = {
        **cfg.env_vars,
        "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN": 8,
        "NUM_OF_TOKENS_PER_CHUNK_COMBINE_API": 128,
        "NVLINK_DOMAIN_SIZE": 72,
        "USE_MNNVL": 1,
    }
    return cfg
