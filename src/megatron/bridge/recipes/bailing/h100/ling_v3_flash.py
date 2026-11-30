# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""Experimental Ling 3.0 Flash 128K and 256K mock recipes for 64 H100 GPUs."""

import os

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.recipes.common import _sft_common
from megatron.bridge.recipes.utils.environment_utils import COMMON_RECIPE_ENV_VARS
from megatron.bridge.training.config import ConfigContainer, MockGPTDatasetConfig


LING_V3_FLASH_HF_MODEL = "inclusionAI/Ling-3.0-flash"
LING_V3_FLASH_HF_REVISION = "fcc60a52b34c69c6271d0ac8a8cb0815020b6a43"  # pragma: allowlist secret


def _ling_v3_flash_sft_base_config() -> ConfigContainer:
    """Build the shared FSDP base with ring CP, full recomputation, and no offload.

    Reads HF configuration only; set LING_V3_FLASH_HF_PATH for a local snapshot
    and --pretrained_checkpoint for weight initialization. All variants retain
    42 blocks and MTP, MBS1/GBS128, mock data, and forced router balancing.
    Requires HybridEP, CUTLASS grouped GEMM, and NVTE_CPU_OFFLOAD_V1=1 before TE import.
    """
    cfg = _sft_common()
    hf_path = os.environ.get("LING_V3_FLASH_HF_PATH", LING_V3_FLASH_HF_MODEL)
    revision = {"revision": LING_V3_FLASH_HF_REVISION} if hf_path == LING_V3_FLASH_HF_MODEL else {}
    cfg.model = AutoBridge.from_hf_pretrained(hf_path, trust_remote_code=True, **revision).to_megatron_provider(
        load_weights=False
    )
    cfg.tokenizer.tokenizer_type = "HuggingFaceTokenizer"
    cfg.tokenizer.tokenizer_model = hf_path
    cfg.tokenizer.hf_tokenizer_kwargs = revision
    cfg.checkpoint.hf_trust_remote_code = True

    cfg.model.tensor_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_model_parallel_layout = None
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 16
    cfg.model.cp_comm_type = "p2p"
    cfg.model.linear_cp_mode = "chunkwise"
    # Native KDA fusion validation requires an explicit attention variant.
    # These recipes use unpacked mock data; layer types still follow the hybrid pattern.
    cfg.model.experimental_attention_variant = "kda"
    cfg.model.gdn_pre_gated_delta_rule_fusion = True
    cfg.model.gdn_gated_output_norm_fusion = True
    cfg.model.create_attention_mask_in_dataloader = False
    cfg.model.hierarchical_context_parallel_sizes = None
    cfg.model.expert_model_parallel_size = 16
    cfg.model.expert_tensor_parallel_size = 1
    cfg.model.sequence_parallel = False
    cfg.model.init_model_with_meta_device = True
    cfg.model.seq_length = 131072
    cfg.model.transformer_impl = "transformer_engine"
    cfg.model.attention_backend = None
    cfg.model.moe_token_dispatcher_type = "flex"
    cfg.model.moe_flex_dispatcher_backend = "hybridep"
    cfg.model.moe_flex_dispatcher_num_sms = 8
    cfg.model.moe_permute_fusion = True
    cfg.model.moe_router_fusion = True
    cfg.model.moe_router_force_load_balancing = True
    cfg.model.moe_shared_expert_overlap = True
    cfg.model.mtp_loss_scaling_factor = 0.1
    cfg.model.bias_activation_fusion = True
    cfg.model.gradient_accumulation_fusion = False
    cfg.model.use_transformer_engine_op_fuser = False
    cfg.model.fp8 = None
    cfg.model.cuda_graph_impl = "none"
    cfg.model.recompute_granularity = "full"
    cfg.model.recompute_method = "uniform"
    cfg.model.recompute_num_layers = 1
    cfg.model.fine_grained_activation_offloading = False
    cfg.model.offload_modules = []
    cfg.model.activation_offload_fraction = 1.0
    cfg.model.cpu_offloading = False
    # Hybrid MTP does not support MoE 1F1B overlap scheduling.
    cfg.model.overlap_moe_expert_parallel_comm = False

    cfg.dist.use_decentralized_pg = False
    cfg.dist.use_tp_pp_dp_mapping = False
    cfg.dist.distributed_timeout_minutes = 30

    cfg.ddp.use_megatron_fsdp = True
    cfg.ddp.megatron_fsdp_version = 1
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"
    cfg.ddp.expert_data_parallel_sharding_strategy = "optim_grads_params"
    cfg.ddp.average_in_collective = False
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.megatron_fsdp_main_params_dtype = torch.float32
    cfg.ddp.megatron_fsdp_main_grads_dtype = torch.float32
    cfg.ddp.megatron_fsdp_grad_comm_dtype = torch.float32
    cfg.optimizer.use_distributed_optimizer = True

    cfg.dataset = MockGPTDatasetConfig(
        seq_length=cfg.model.seq_length,
        random_seed=cfg.rng.seed,
        reset_attention_mask=False,
        reset_position_ids=False,
        eod_mask_loss=False,
        create_attention_mask=False,
        split="1,0,0",
        num_dataset_builder_threads=1,
        data_sharding=True,
        dataloader_type="single",
        skip_getting_attention_mask_from_dataset=True,
    )
    cfg.train.micro_batch_size = 1
    cfg.train.global_batch_size = 128
    cfg.train.train_iters = 100
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 5
    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 100
    cfg.checkpoint.ckpt_format = "fsdp_dtensor"
    cfg.checkpoint.strict_fsdp_dtensor_load = True
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.fully_parallel_save = False
    cfg.checkpoint.load = None
    cfg.checkpoint.save = None
    cfg.validation.eval_interval = 50
    cfg.validation.eval_iters = 0
    cfg.env_vars = {
        **COMMON_RECIPE_ENV_VARS,
        "CUDA_DEVICE_MAX_CONNECTIONS": "32",
        "NVIDIA_TF32_OVERRIDE": "0",
        "NVTE_CPU_OFFLOAD_V1": "1",
        "NVTE_USE_CUTLASS_GROUPED_GEMM": "1",
        "NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK": "0",
    }
    return cfg


def ling_v3_flash_sft_64gpu_h100_fsdp_bf16_config() -> ConfigContainer:
    """128K mock without activation offload, with m-FSDP v1, CP16 [8, 2], and EP16.

    Recompute KDA, whole MoE, MLA up-projection, and layer norms; no offload.
    """
    cfg = _ling_v3_flash_sft_base_config()
    cfg.model.cp_comm_type = "a2a+p2p"
    cfg.model.hierarchical_context_parallel_sizes = [8, 2]
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.recompute_modules = ["gdn", "moe", "mla_up_proj", "layernorm"]
    return cfg


def ling_v3_flash_sft_64gpu_h100_fsdp_256k_bf16_config() -> ConfigContainer:
    """256K mock without activation offload, with m-FSDP v1, CP32 [8, 4], and EP16."""
    cfg = ling_v3_flash_sft_64gpu_h100_fsdp_bf16_config()
    cfg.model.seq_length = 262144
    cfg.dataset.seq_length = cfg.model.seq_length
    cfg.model.context_parallel_size = 32
    cfg.model.hierarchical_context_parallel_sizes = [8, 4]
    return cfg


def ling_v3_flash_sft_64gpu_h100_fsdp_offload_bf16_config() -> ConfigContainer:
    """128K mock with activation offload, m-FSDP v1, CP16 [8, 2], and EP16.

    Recompute KDA, MoE activations, MLA up-projection, and layer norms; offload
    expert FC1, MoE activation, attention-normalization, and MLP-normalization activations.
    """
    cfg = _ling_v3_flash_sft_base_config()
    cfg.model.cp_comm_type = "a2a+p2p"
    cfg.model.hierarchical_context_parallel_sizes = [8, 2]
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.recompute_modules = ["gdn", "moe_act", "layernorm", "mla_up_proj"]
    cfg.model.fine_grained_activation_offloading = True
    cfg.model.offload_modules = ["expert_fc1", "moe_act", "attn_norm", "mlp_norm"]
    return cfg


def ling_v3_flash_sft_64gpu_h100_pp4_bf16_config() -> ConfigContainer:
    """128K mock without activation offload, with PP4, CP16 ring, and EP16.

    Recompute KDA, whole MoE, MLA up-projection, and layer norms; no offload.
    Uses non-interleaved 1F1B with 12/12/12/6 main blocks and MTP on stage 4.
    """
    cfg = _ling_v3_flash_sft_base_config()
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.recompute_modules = ["gdn", "moe", "mla_up_proj", "layernorm"]
    cfg.model.pipeline_model_parallel_size = 4
    main_pattern, separator, mtp_pattern = cfg.model.hybrid_layer_pattern.partition("/")
    if len(main_pattern) != 84 or "|" in main_pattern:
        raise ValueError("Flash PP recipes require the original 42-block main model.")
    # Keep attention and MLP together: 12/12/12/6 blocks, with MTP on the last stage.
    segments = [main_pattern[:24], main_pattern[24:48], main_pattern[48:72], main_pattern[72:]]
    cfg.model.hybrid_layer_pattern = "|".join(segments) + separator + mtp_pattern
    cfg.model.num_layers_in_first_pipeline_stage = None
    cfg.model.num_layers_in_last_pipeline_stage = None
    cfg.model.microbatch_group_size_per_vp_stage = None
    cfg.model.overlap_p2p_comm = False
    cfg.model.batch_p2p_comm = True
    cfg.model.init_model_with_meta_device = False
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.ddp.expert_data_parallel_sharding_strategy = "no_shard"
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    cfg.checkpoint.ckpt_format = "torch_dist"
    return cfg


def ling_v3_flash_sft_64gpu_h100_pp4_offload_bf16_config() -> ConfigContainer:
    """128K mock with activation offload, PP4, CP16 ring, and EP16.

    Recompute KDA, MoE activations, MLA up-projection, and layer norms; offload
    expert FC1 and MoE activations.
    Uses non-interleaved 1F1B with 12/12/12/6 main blocks and MTP on stage 4.
    """
    cfg = _ling_v3_flash_sft_base_config()
    cfg.model.recompute_granularity = "selective"
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.recompute_modules = ["gdn", "moe_act", "layernorm", "mla_up_proj"]
    cfg.model.fine_grained_activation_offloading = True
    cfg.model.offload_modules = ["expert_fc1", "moe_act"]
    cfg.model.pipeline_model_parallel_size = 4
    main_pattern, separator, mtp_pattern = cfg.model.hybrid_layer_pattern.partition("/")
    if len(main_pattern) != 84 or "|" in main_pattern:
        raise ValueError("Flash PP recipes require the original 42-block main model.")
    # Keep attention and MLP together: 12/12/12/6 blocks, with MTP on the last stage.
    segments = [main_pattern[:24], main_pattern[24:48], main_pattern[48:72], main_pattern[72:]]
    cfg.model.hybrid_layer_pattern = "|".join(segments) + separator + mtp_pattern
    cfg.model.num_layers_in_first_pipeline_stage = None
    cfg.model.num_layers_in_last_pipeline_stage = None
    cfg.model.microbatch_group_size_per_vp_stage = None
    cfg.model.overlap_p2p_comm = False
    cfg.model.batch_p2p_comm = True
    cfg.model.init_model_with_meta_device = False
    cfg.ddp.use_megatron_fsdp = False
    cfg.ddp.data_parallel_sharding_strategy = "no_shard"
    cfg.ddp.expert_data_parallel_sharding_strategy = "no_shard"
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    cfg.checkpoint.ckpt_format = "torch_dist"
    return cfg


__all__ = [
    "LING_V3_FLASH_HF_MODEL",
    "LING_V3_FLASH_HF_REVISION",
    "ling_v3_flash_sft_64gpu_h100_fsdp_256k_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_fsdp_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_fsdp_offload_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_pp4_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_pp4_offload_bf16_config",
]
