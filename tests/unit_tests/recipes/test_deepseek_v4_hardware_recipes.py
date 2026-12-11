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

"""Execution and convergence guardrails for DeepSeek V4 hardware recipes."""

from collections.abc import Callable

import pytest
import torch

import megatron.bridge.recipes as recipes
from megatron.bridge.recipes.deepseek.gb200.deepseek_v4 import (
    deepseek_v4_flash_peft_openmath_thinking_packed_gb200_config as flash_packed_peft_config,
)
from megatron.bridge.recipes.deepseek.gb200.deepseek_v4 import (
    deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config as flash_bf16_base_config,
)
from megatron.bridge.recipes.deepseek.gb200.deepseek_v4 import (
    deepseek_v4_flash_pretrain_64gpu_gb200_bf16_fsdp_config as flash_fsdp_config,
)
from megatron.bridge.recipes.deepseek.gb200.deepseek_v4 import (
    deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config as flash_fp8_config,
)
from megatron.bridge.recipes.deepseek.gb200.deepseek_v4 import (
    deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config as flash_library_config,
)
from megatron.bridge.recipes.deepseek.gb200.deepseek_v4 import (
    deepseek_v4_flash_sft_openmath_thinking_packed_gb200_config as flash_packed_sft_config,
)
from megatron.bridge.recipes.deepseek.gb300.deepseek_v4 import (
    deepseek_v4_pro_pretrain_32gpu_gb300_fp8mx_config as pro_fp8_config,
)
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.utils.cuda_graph import cuda_graph_module_names
from tests.unit_tests.recipes.recipe_test_utils import patch_recipe_construction_dependencies


pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _keep_recipe_construction_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_recipe_construction_dependencies(monkeypatch)


def test_flash_fsdp_recipe_preserves_full_model_and_training_contract() -> None:
    base = flash_bf16_base_config()
    cfg = flash_fsdp_config()

    assert recipes.deepseek_v4_flash_pretrain_64gpu_gb200_bf16_fsdp_config is flash_fsdp_config
    assert cfg.model.num_layers == base.model.num_layers == 86
    main_pattern = cfg.model.hybrid_layer_pattern.partition("/")[0]
    assert "|" not in main_pattern
    assert len(main_pattern) == cfg.model.num_layers
    assert cfg.model.mtp_num_layers == base.model.mtp_num_layers == 1
    assert cfg.model.tensor_model_parallel_size == cfg.model.pipeline_model_parallel_size == 1
    assert cfg.model.context_parallel_size == cfg.model.expert_tensor_parallel_size == 1
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.expert_model_parallel_size == 32
    assert cfg.model.recompute_modules == ["moe"]
    assert cfg.model.fine_grained_activation_offloading is True
    assert cfg.model.offload_modules == base.model.offload_modules
    assert cfg.model.use_fused_mhc is True
    assert cfg.model.mhc_norm_eps_inside_sqrt is False
    assert cfg.model.gradient_accumulation_fusion is False
    assert cfg.model.dsa_indexer_loss_coeff == base.model.dsa_indexer_loss_coeff
    assert cfg.model.dsa_indexer_use_sparse_loss == base.model.dsa_indexer_use_sparse_loss
    assert cfg.model.moe_router_force_load_balancing is False
    assert cfg.model.cuda_graph_impl == "full_iteration"
    assert cfg.model.cuda_graph_warmup_steps == 3
    assert cfg.model.moe_use_grouped_tensor is True
    assert cfg.model.moe_expert_rank_capacity_factor == 4.0
    assert cfg.model.moe_pad_expert_input_to_capacity is False
    assert cfg.model.use_te_rng_tracker is True
    assert cfg.rng.te_rng_tracker is True
    assert cfg.rerun_state_machine.check_for_nan_in_loss is False
    assert cfg.ddp.check_for_nan_in_grad is True
    assert cfg.train.global_batch_size == base.train.global_batch_size == 256
    assert cfg.train.micro_batch_size == base.train.micro_batch_size == 1
    assert cfg.dataset.seq_length == cfg.model.seq_length == 4096
    assert cfg.train.manual_gc is True
    assert cfg.train.manual_gc_interval == 20
    assert cfg.optimizer.lr == base.optimizer.lr
    assert cfg.scheduler.lr_warmup_iters == base.scheduler.lr_warmup_iters
    assert cfg.scheduler.lr_decay_iters == cfg.train.train_iters == 1_000_000
    assert base.model.pipeline_model_parallel_size == 8
    assert base.train.manual_gc_interval == 5
    assert base.model.cuda_graph_impl == "none"
    assert base.model.recompute_modules == ["moe_act", "mla_up_proj"]


def test_flash_fsdp_recipe_uses_native_sharded_optimizer() -> None:
    cfg = flash_fsdp_config()

    assert cfg.dist.use_megatron_fsdp is True
    assert cfg.dist.distributed_timeout_minutes == 60
    assert cfg.ddp.use_megatron_fsdp is True
    assert cfg.ddp.megatron_fsdp_version == 2
    assert cfg.ddp.use_distributed_optimizer is False
    assert cfg.optimizer.use_distributed_optimizer is False
    assert cfg.ddp.data_parallel_sharding_strategy == "optim_grads_params"
    assert cfg.ddp.expert_data_parallel_sharding_strategy == "optim_grads_params"
    assert cfg.ddp.outer_dp_sharding_strategy == cfg.ddp.expert_outer_dp_sharding_strategy == "no_shard"
    assert cfg.ddp.num_distributed_optimizer_instances == 1
    assert cfg.ddp.megatron_fsdp_main_params_dtype == torch.float32
    assert cfg.ddp.megatron_fsdp_main_grads_dtype == torch.float32
    assert cfg.ddp.megatron_fsdp_grad_comm_dtype == torch.float32
    assert cfg.ddp.suggested_communication_unit_size == 0
    assert cfg.checkpoint.ckpt_format == "fsdp_dtensor"
    assert cfg.env_vars["CUDA_DEVICE_MAX_CONNECTIONS"] == 32
    assert cfg.env_vars["NVTE_CPU_OFFLOAD_V1"] == 1
    assert cfg.env_vars["PYTORCH_CUDA_ALLOC_CONF"] == (
        "expandable_segments:True,graph_capture_record_stream_reuse:True"
    )


def test_flash_base_recipe_enables_precision_independent_fusions() -> None:
    cfg = flash_bf16_base_config()

    assert cfg.model.dsa_kernel_backend == "cudnn"
    assert cfg.model.moe_pad_experts_for_cuda_graph_inference is True
    assert getattr(cfg.model, "moe_mlp_glu_interleave_size", None) is None
    assert cfg.model.use_transformer_engine_op_fuser is False
    assert cfg.model.cross_entropy_fusion_impl == "te"
    assert cfg.comm_overlap.overlap_grad_reduce is True
    assert "NVTE_CUTEDSL_FUSED_GROUPED_MLP" not in cfg.env_vars

    assert getattr(cfg.model, "moe_expert_rank_capacity_factor", None) is None
    assert getattr(cfg.model, "moe_paged_stash", False) is False
    assert cfg.model.cuda_graph_impl == "none"
    assert cfg.rerun_state_machine.check_for_nan_in_loss is True
    assert cfg.ddp.check_for_nan_in_grad is True
    assert not getattr(cfg.model, "fp8", False)
    assert getattr(cfg.model, "quant_recipe", None) is None
    assert cfg.optimizer.optimizer_offload_fraction == 0.0


def test_flash_base_recipe_ports_flash_fusions() -> None:
    cfg = flash_bf16_base_config()

    assert cfg.model.attention_backend == "auto"
    assert cfg.model.moe_router_fusion is True
    assert cfg.train.manual_gc_interval == 5
    assert "mhc" not in cfg.model.recompute_modules
    assert cfg.model.fine_grained_activation_offloading is True
    assert cfg.model.offload_modules == ["core_attn", "attn_proj"]
    assert cfg.model.fine_grained_offloading_max_inflight_offloads == 2
    assert cfg.env_vars["NVTE_CPU_OFFLOAD_V1"] == 1


@pytest.mark.parametrize(
    "fp8_factory",
    [flash_fp8_config, pro_fp8_config],
    ids=["flash-mxfp8", "pro-mxfp8"],
)
def test_mxfp8_recipes_keep_training_precision_contract(
    fp8_factory: Callable[[], ConfigContainer],
) -> None:
    cfg = fp8_factory()

    assert cfg.model.quant_recipe is not None
    assert cfg.model.moe_router_padding_for_fp8 is True
    assert cfg.mixed_precision.fp8_param_gather is False
    assert cfg.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag is False
    assert cfg.mixed_precision.grad_reduce_in_fp32 is True
    assert cfg.ddp.grad_reduce_in_fp32 is True
    assert cfg.optimizer.main_grads_dtype == torch.float32


def test_flash_mxfp8_recipe_uses_activation_offload_to_fit() -> None:
    cfg = flash_fp8_config()

    assert cfg.model.dsa_kernel_backend == "cudnn"
    assert cfg.model.dsa_indexer_loss_coeff == 0.0
    assert cfg.model.dsa_indexer_use_sparse_loss is False
    assert cfg.model.recompute_modules == ["moe_act", "mla_up_proj"]
    assert "mhc" not in cfg.model.recompute_modules
    assert cfg.model.fine_grained_activation_offloading is True
    assert cfg.model.offload_modules == ["core_attn", "attn_proj"]
    assert cfg.model.fine_grained_offloading_max_inflight_offloads == 2
    assert cfg.env_vars["NVTE_CPU_OFFLOAD_V1"] == 1


@pytest.mark.parametrize(
    "recipe",
    [recipes.deepseek_v4_flash_sft_config, recipes.deepseek_v4_flash_no_mtp_sft_config],
)
def test_unpacked_flash_sft_does_not_enable_fused_mhc_on_blackwell(
    recipe: Callable[[], ConfigContainer], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))

    cfg = recipe()

    assert cfg.dataset.enable_offline_packing is False
    assert cfg.model.use_fused_mhc is False
    assert cfg.model.mhc_norm_eps_inside_sqrt is True


def test_fixed_length_packed_flash_sft_keeps_fused_mhc_on_blackwell(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))

    cfg = flash_packed_sft_config()

    assert cfg.dataset.dataset_kwargs["pad_to_max_length"] is True
    assert cfg.model.use_fused_mhc is True
    assert cfg.model.mhc_norm_eps_inside_sqrt is False


def test_flash_packed_sft_recipe_uses_gb200_training_contract() -> None:
    cfg = flash_packed_sft_config()

    assert cfg.model.attention_cp_layout == "contiguous"
    assert cfg.model.linear_cp_layout == "contiguous"
    # The builder config declares the dev-pin cp_partition_mode field; the recipe leaves it at its default.
    assert getattr(cfg.model, "cp_partition_mode", "zigzag") == "zigzag"
    assert cfg.dataset.offline_packing_specs.pad_seq_to_mult == 4
    assert cfg.dataset.offline_packing_specs.pad_cu_seqlens is True
    assert cfg.dataset.dataset_kwargs == {"pad_to_max_length": True}
    assert cfg.model.dsa_kernel_backend == "cudnn"
    assert cfg.model.dsa_indexer_loss_coeff == 0.0
    assert cfg.model.dsa_indexer_use_sparse_loss is False
    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "hybridep"
    assert cfg.model.moe_flex_dispatcher_num_sms == 16
    assert cfg.model.moe_hybridep_pad_uneven_dispatch_inputs is True
    assert cfg.model.moe_shared_expert_overlap is False
    assert cfg.model.moe_permute_fusion is True
    assert cfg.model.moe_router_fusion is True
    assert cfg.model.moe_grouped_gemm is True
    assert cfg.model.cross_entropy_fusion_impl == "te"
    assert cfg.model.recompute_granularity == "selective"
    assert cfg.model.recompute_modules == ["moe", "mla_up_proj", "layernorm"]
    assert cfg.model.recompute_method is None
    assert cfg.model.recompute_num_layers is None
    assert cfg.model.calculate_per_token_loss is True
    assert "mhc" not in cfg.model.recompute_modules
    assert cfg.model.fine_grained_activation_offloading is True
    assert cfg.model.offload_modules == ["core_attn", "attn_proj"]
    assert cfg.model.fine_grained_offloading_max_inflight_offloads == 2
    assert cfg.env_vars["NVTE_CPU_OFFLOAD_V1"] == 1


def test_flash_packed_peft_recipe_adapts_mla_and_unshared_experts() -> None:
    cfg = flash_packed_peft_config()

    assert cfg.peft.target_modules == [
        "linear_q_down_proj",
        "linear_q_up_proj",
        "linear_kv_proj",
        "linear_proj",
        "linear_fc1",
        "linear_fc2",
    ]
    assert cfg.peft.dim == 32
    assert cfg.peft.alpha == 32
    assert cfg.peft.dropout == 0.0
    assert cfg.peft.share_expert_adapters is False
    assert cfg.optimizer.lr == 1.0e-4
    assert cfg.optimizer.min_lr == 0.0
    assert cfg.model.recompute_granularity is None
    assert cfg.model.recompute_modules is None
    assert cfg.model.recompute_method is None
    assert cfg.model.recompute_num_layers is None
    assert cfg.model.fine_grained_activation_offloading is False
    assert cfg.model.offload_modules is None
    assert cfg.model.moe_flex_dispatcher_num_sms == 32
    assert cfg.model.cuda_graph_impl == "transformer_engine"
    assert cuda_graph_module_names(cfg.model) == ["moe_router", "moe_preprocess"]
    assert cfg.model.cuda_graph_warmup_steps == 3
    assert cfg.model.use_te_rng_tracker is True
    assert cfg.rng.te_rng_tracker is True
    assert cfg.env_vars["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"] == 8
    assert cfg.env_vars["NUM_OF_TOKENS_PER_CHUNK_COMBINE_API"] == 128
    assert cfg.env_vars["NVLINK_DOMAIN_SIZE"] == 72
    assert cfg.env_vars["USE_MNNVL"] == 1
    assert "NVTE_CPU_OFFLOAD_V1" not in cfg.env_vars

    sft_cfg = flash_packed_sft_config()
    assert cfg.dataset == sft_cfg.dataset
    assert cfg.train == sft_cfg.train
    assert cfg.rng.seed == sft_cfg.rng.seed
    assert cfg.rng.inference_rng_tracker == sft_cfg.rng.inference_rng_tracker
    assert cfg.rng.data_parallel_random_init == sft_cfg.rng.data_parallel_random_init
    assert cfg.model.seq_length == sft_cfg.model.seq_length
    assert cfg.model.pipeline_model_parallel_size == sft_cfg.model.pipeline_model_parallel_size
    assert cfg.model.expert_model_parallel_size == sft_cfg.model.expert_model_parallel_size
    assert cfg.model.moe_token_dispatcher_type == sft_cfg.model.moe_token_dispatcher_type


def test_flash_high_scale_recipe_preserves_real_training_contract() -> None:
    cfg = flash_library_config()

    assert cfg.train.train_iters == 1_000_000
    assert cfg.train.global_batch_size == 256
    assert cfg.validation.eval_interval == 2000
    assert cfg.validation.eval_iters == 32
    assert cfg.model.moe_router_force_load_balancing is False
    assert cfg.model.dsa_indexer_loss_coeff == 0.0
    assert cfg.model.dsa_indexer_use_sparse_loss is False
    assert cfg.model.dsa_kernel_backend == "cudnn"
    assert cfg.model.quant_recipe is not None
    assert cfg.model.moe_router_padding_for_fp8 is True
    assert cfg.mixed_precision.fp8_param_gather is True
    assert cfg.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag is True
    assert cfg.mixed_precision.grad_reduce_in_fp32 is True
    assert cfg.ddp.grad_reduce_in_fp32 is True
    assert cfg.optimizer.main_grads_dtype == torch.float32
    assert cfg.ddp.check_for_nan_in_grad is True
    assert cfg.model.cuda_graph_impl == "none"
    assert cuda_graph_module_names(cfg.model) == []
    assert cfg.model.use_te_rng_tracker is False
    assert cfg.rng.te_rng_tracker is False
    assert cfg.model.use_transformer_engine_op_fuser is True
    assert cfg.model.moe_mlp_glu_interleave_size == 32
    assert cfg.model.moe_flex_dispatcher_num_sms == 32
    assert getattr(cfg.model, "moe_deepep_num_sms", None) is None
    assert getattr(cfg.model, "moe_hybridep_num_sms", None) is None
    assert cfg.checkpoint.pretrained_checkpoint is None
    assert cfg.model.pipeline_model_parallel_size == 4
    assert cfg.model.virtual_pipeline_model_parallel_size == 4
    assert cfg.model.expert_model_parallel_size == 16
    layout = cfg.model.pipeline_model_parallel_layout
    assert [stage.count("decoder") for stage in layout] == [6] * 11 + [4] * 5
    assert layout[0][0] == "embedding"
    assert layout[-1][-2:] == ["mtp", "loss"]
    assert [len(stage) for stage in cfg.model.hybrid_layer_pattern.split("|")] == [6] * 11 + [4] * 5
    assert cfg.model.num_layers == 86
    assert cfg.model.recompute_modules == ["mhc", "mla_up_proj"]
    assert cfg.model.fine_grained_activation_offloading is False
    assert cfg.model.offload_modules is None
    assert cfg.model.fine_grained_offloading_max_inflight_offloads is None
    assert getattr(cfg.model, "moe_expert_rank_capacity_factor", None) is None
    assert getattr(cfg.model, "moe_paged_stash", False) is False
    assert cfg.env_vars["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert cfg.env_vars["TORCH_NCCL_AVOID_RECORD_STREAMS"] == 1
    assert cfg.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1
    assert cfg.env_vars["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"] == 16
    assert cfg.env_vars["NVTE_CPU_OFFLOAD_V1"] == 0


def test_high_scale_deepseek_v4_recipes_are_exported() -> None:
    assert recipes.deepseek_v4_flash_peft_openmath_thinking_packed_gb200_config is flash_packed_peft_config
    assert recipes.deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config is flash_library_config
    assert recipes.deepseek_v4_flash_sft_openmath_thinking_packed_gb200_config is flash_packed_sft_config
