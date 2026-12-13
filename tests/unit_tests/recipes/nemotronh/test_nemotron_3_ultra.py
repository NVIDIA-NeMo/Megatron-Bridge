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

import importlib

import pytest
import torch

import megatron.bridge.recipes as recipes
from megatron.bridge.perf_recipes.environment import HYBRID_EP_ENV_NAMES
from megatron.bridge.perf_recipes.nemotronh import (
    nemotron_3_ultra_pretrain_256gpu_b200_fp8mx_config,
    nemotron_3_ultra_pretrain_256gpu_b200_nvfp4_config,
    nemotron_3_ultra_pretrain_256gpu_gb200_fp8mx_config,
    nemotron_3_ultra_pretrain_256gpu_gb200_fp8mx_deterministic_config,
    nemotron_3_ultra_pretrain_256gpu_gb200_nvfp4_config,
    nemotron_3_ultra_pretrain_256gpu_gb300_fp8mx_config,
    nemotron_3_ultra_pretrain_256gpu_gb300_nvfp4_config,
    nemotron_3_ultra_pretrain_256gpu_vrnvl72_fp8mx_config,
    nemotron_3_ultra_pretrain_256gpu_vrnvl72_nvfp4_config,
)
from megatron.bridge.recipes.nemotronh.gb200.nemotron_3_ultra import (
    nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config,
    nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config,
)
from megatron.bridge.recipes.nemotronh.h100.nemotron_3_ultra import (
    _split_hybrid_layer_pattern,
    nemotron_3_ultra_pretrain_256gpu_h100_bf16_fsdp_config,
    nemotron_3_ultra_sft_384gpu_h100_bf16_openmathinstruct2_packed_config,
)
from megatron.bridge.recipes.nemotronh.nemotron_3_ultra import (
    NEMOTRON_3_ULTRA_TOKENIZER_NAME,
    nemotron_3_ultra_peft_openmathinstruct2_packed_config,
    nemotron_3_ultra_pretrain_config,
    nemotron_3_ultra_sft_openmathinstruct2_packed_config,
)
from megatron.bridge.recipes.utils.environment_utils import DETERMINISM_ENV_VARS
from megatron.bridge.utils.cuda_graph import cuda_graph_module_names
from tests.unit_tests.recipes.recipe_test_utils import (
    NEMOTRON_3_ULTRA_HYBRID_LAYER_PATTERN,
    NemotronHUltraBuilderOnlyBridge,
    patch_recipe_module_global,
)


@pytest.fixture(autouse=True)
def _patch_autobridge(monkeypatch: pytest.MonkeyPatch) -> None:
    """Build strict Ultra-pattern model configs in the recipe module without Hugging Face access."""
    mod = importlib.import_module("megatron.bridge.recipes.nemotronh.nemotron_3_ultra")
    patch_recipe_module_global(monkeypatch, mod, "AutoBridge", NemotronHUltraBuilderOnlyBridge)


@pytest.mark.unit
def test_pretrain_uses_initial_parallelism_values() -> None:
    cfg = nemotron_3_ultra_pretrain_config()

    assert cfg.model.tensor_model_parallel_size == 1
    assert cfg.model.pipeline_model_parallel_size == 3
    assert cfg.model.expert_model_parallel_size == 8
    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "hybridep"
    assert cfg.model.sequence_parallel is True
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.mtp_num_layers == 2
    assert cfg.model.mtp_loss_scaling_factor == 0.3
    assert cfg.model.mtp_use_repeated_layer is True

    assert cfg.optimizer.lr == 2.5e-4
    assert cfg.optimizer.min_lr == 2.5e-4
    assert cfg.optimizer.weight_decay == 0.1
    assert cfg.scheduler.lr_decay_style == "constant"
    assert cfg.scheduler.lr_warmup_iters == 0
    assert cfg.checkpoint.async_save is True
    assert cfg.checkpoint.save_interval == 200

    assert cfg.train.global_batch_size == 3072
    assert cfg.train.micro_batch_size == 1
    assert cfg.dataset.seq_length == 8192
    assert cfg.dataset.blend is None


@pytest.mark.unit
def test_h100_large_scale_pretrain_preserves_functional_policy() -> None:
    cfg = nemotron_3_ultra_pretrain_256gpu_h100_bf16_fsdp_config()

    assert cfg.mixed_precision.bf16 is True
    assert cfg.mixed_precision.fp8 is None
    assert cfg.model.tensor_model_parallel_size == 4
    assert cfg.model.pipeline_model_parallel_size == 1
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.expert_model_parallel_size == 64
    assert cfg.model.moe_token_dispatcher_type == "alltoall"
    assert cfg.model.moe_router_force_load_balancing is False
    assert cfg.model.recompute_granularity == "full"
    assert cfg.model.recompute_method == "block"
    assert cfg.model.recompute_num_layers == 108
    assert cfg.train.global_batch_size == 512
    assert cfg.train.micro_batch_size == 1

    assert cfg.ddp.use_megatron_fsdp is True
    assert cfg.ddp.data_parallel_sharding_strategy == "optim_grads_params"
    assert cfg.ddp.megatron_fsdp_grad_comm_dtype == torch.float32
    assert cfg.checkpoint.ckpt_format == "fsdp_dtensor"
    assert cfg.ddp.check_for_nan_in_grad is True
    assert cfg.ddp.check_for_large_grads is True
    assert cfg.rerun_state_machine.check_for_nan_in_loss is True


@pytest.mark.unit
def test_gb200_ep16_pretrain_preserves_functional_policy() -> None:
    assert recipes.nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config is (
        nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config
    )

    cfg = nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config()

    assert cfg.mixed_precision.bf16 is True
    assert cfg.mixed_precision.fp8 is None
    assert cfg.model.tensor_model_parallel_size == 4
    assert cfg.model.pipeline_model_parallel_size == 4
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.expert_model_parallel_size == 16
    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.moe_hybridep_pad_uneven_dispatch_inputs is True
    assert cfg.model.moe_router_force_load_balancing is False
    assert cfg.model.moe_flex_dispatcher_num_sms == 32
    assert cfg.model.fine_grained_activation_offloading is True
    assert cfg.model.offload_modules == ["fused_group_mlp"]
    assert cfg.model.recompute_modules == ["core_attn", "layernorm"]
    assert cfg.train.global_batch_size == 256
    assert cfg.train.micro_batch_size == 1

    assert cfg.ddp.use_megatron_fsdp is False
    assert cfg.ddp.use_distributed_optimizer is True
    assert cfg.optimizer.use_precision_aware_optimizer is True
    assert cfg.checkpoint.ckpt_format == "torch_dist"
    assert cfg.ddp.check_for_nan_in_grad is True
    assert cfg.ddp.check_for_large_grads is True
    assert cfg.rerun_state_machine.check_for_nan_in_loss is True
    assert cfg.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert "NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN" not in cfg.env_vars
    assert "NVLINK_DOMAIN_SIZE" not in cfg.env_vars


@pytest.mark.unit
def test_gb200_ep16_deterministic_pretrain_applies_determinism() -> None:
    assert recipes.nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config is (
        nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config
    )

    base = nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_config()
    cfg = nemotron_3_ultra_pretrain_256gpu_gb200_bf16_ep16_deterministic_config()

    assert cfg.model.deterministic_mode is True
    assert cfg.model.cross_entropy_loss_fusion is False
    assert cfg.model.expert_model_parallel_size == base.model.expert_model_parallel_size
    for key, value in DETERMINISM_ENV_VARS.items():
        assert cfg.env_vars[key] == value
    assert cfg.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert "NVLINK_DOMAIN_SIZE" not in cfg.env_vars


@pytest.mark.unit
def test_gb200_fp8mx_deterministic_perf_recipe_keeps_nccl_ep() -> None:
    """The deterministic GB200 MXFP8 recipe is the NCCL EP base plus determinism overrides only."""
    base = nemotron_3_ultra_pretrain_256gpu_gb200_fp8mx_config()
    cfg = nemotron_3_ultra_pretrain_256gpu_gb200_fp8mx_deterministic_config()

    assert cfg.model.deterministic_mode is True
    assert cfg.model.cross_entropy_loss_fusion is False
    assert cfg.model.moe_router_aux_loss_fusion is False
    assert cfg.model.moe_token_dispatcher_type == base.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == base.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.moe_use_grouped_tensor is base.model.moe_use_grouped_tensor
    assert cfg.env_vars.keys().isdisjoint(HYBRID_EP_ENV_NAMES)
    # The inline env copy must stay in sync with the base recipe.
    assert cfg.env_vars == {**base.env_vars, **DETERMINISM_ENV_VARS}


@pytest.mark.unit
def test_vrnvl72_perf_recipe_uses_nvl72_ultra_topology() -> None:
    """VRNVL72 Ultra preserves the GB300 execution layout with explicit NVL72 settings."""
    cfg = nemotron_3_ultra_pretrain_256gpu_vrnvl72_fp8mx_config()

    assert cfg.model.tensor_model_parallel_size == 1
    assert cfg.model.pipeline_model_parallel_size == 1
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.expert_model_parallel_size == 64
    assert cfg.model.expert_tensor_parallel_size == 1
    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.cuda_graph_impl == "local"
    assert cfg.train.global_batch_size == 256
    assert cfg.train.micro_batch_size == 1
    assert cfg.ddp.use_megatron_fsdp is False
    assert cfg.model.tensor_parallel_num_weight_shards == 64
    assert cfg.model.expert_tensor_parallel_num_weight_shards == 1
    assert cfg.ddp.num_distributed_optimizer_instances == 1
    assert cfg.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert cfg.env_vars["NVTE_NORM_BWD_USE_CUDNN"] == 1
    assert cfg.env_vars["NVTE_NORM_FWD_USE_CUDNN"] == 1
    assert cfg.env_vars["NCCL_NVLS_CHUNKSIZE"] == 131072
    assert cfg.env_vars["NCCL_NVLS_NCHANNELS"] == 24
    assert cfg.env_vars["NCCL_SYM_CE_THRESHOLD"] == 1 << 40


_ULTRA_FP8MX_GTP_RECIPES = {
    "gb200_fp8mx": nemotron_3_ultra_pretrain_256gpu_gb200_fp8mx_config,
    "gb300_fp8mx": nemotron_3_ultra_pretrain_256gpu_gb300_fp8mx_config,
    "vrnvl72_fp8mx": nemotron_3_ultra_pretrain_256gpu_vrnvl72_fp8mx_config,
}
_ULTRA_NVFP4_GTP_RECIPES = {
    "gb200_nvfp4": nemotron_3_ultra_pretrain_256gpu_gb200_nvfp4_config,
    "gb300_nvfp4": nemotron_3_ultra_pretrain_256gpu_gb300_nvfp4_config,
    "vrnvl72_nvfp4": nemotron_3_ultra_pretrain_256gpu_vrnvl72_nvfp4_config,
}
_ULTRA_GTP_RECIPES = pytest.mark.parametrize(
    "recipe_factory",
    [*_ULTRA_FP8MX_GTP_RECIPES.values(), *_ULTRA_NVFP4_GTP_RECIPES.values()],
    ids=[*_ULTRA_FP8MX_GTP_RECIPES, *_ULTRA_NVFP4_GTP_RECIPES],
)


@pytest.mark.unit
@_ULTRA_GTP_RECIPES
def test_ultra_gtp_perf_recipes_run_gtp_collectives_on_symmetric_memory(recipe_factory) -> None:
    """GB200, GB300 and VRNVL72 Ultra run the GTP all-gather and reduce-scatter on NCCL symmetric memory over NVLS."""
    cfg = recipe_factory()

    assert cfg.dist.gtp_remat_nccl_ub is True
    assert cfg.dist.gtp_remat_nccl_ub_collectives == ["ag", "rs"]
    assert cfg.env_vars["NCCL_NVLS_ENABLE"] == 1


@pytest.mark.unit
@_ULTRA_GTP_RECIPES
def test_ultra_gtp_perf_recipes_run_mamba_on_cudnn(recipe_factory) -> None:
    """GB200, GB300 and VRNVL72 Ultra run the Mamba-2 training conv + SSD on the cuDNN backend."""
    assert recipe_factory().model.mamba_kernel_backend == "cudnn"


@pytest.mark.unit
@pytest.mark.parametrize("recipe_factory", list(_ULTRA_FP8MX_GTP_RECIPES.values()), ids=list(_ULTRA_FP8MX_GTP_RECIPES))
def test_ultra_fp8mx_perf_recipes_send_moe_dispatch_and_combine_in_mxfp8(recipe_factory) -> None:
    """MXFP8 Ultra recipes send the MoE dispatch forward and combine backward as MXFP8 over NCCL EP."""
    cfg = recipe_factory()

    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.moe_dispatch_fwd_dtype == "mxfp8"
    assert cfg.model.moe_combine_bwd_dtype == "mxfp8"


@pytest.mark.unit
def test_vrnvl72_nvfp4_perf_recipe_uses_nvl72_ultra_topology() -> None:
    """VRNVL72 Ultra NVFP4 preserves the GB300 NVFP4 execution layout with explicit NVL72 settings."""
    cfg = nemotron_3_ultra_pretrain_256gpu_vrnvl72_nvfp4_config()

    assert cfg.model.tensor_model_parallel_size == 1
    assert cfg.model.pipeline_model_parallel_size == 1
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.expert_model_parallel_size == 64
    assert cfg.model.expert_tensor_parallel_size == 1
    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.moe_use_grouped_tensor is True
    assert cfg.model.moe_router_padding_for_quantization is True
    assert cfg.model.cuda_graph_impl == "local"
    assert cuda_graph_module_names(cfg.model) == ["attn", "mamba", "moe_preprocess", "moe_router"]
    assert cfg.model.use_te_rng_tracker is True
    assert cfg.rng.te_rng_tracker is True
    assert cfg.mixed_precision.fp4 == "e2m1"
    assert cfg.mixed_precision.fp4_param_gather is True
    assert cfg.train.global_batch_size == 256
    assert cfg.train.micro_batch_size == 1
    assert cfg.ddp.use_megatron_fsdp is False
    assert cfg.model.tensor_parallel_num_weight_shards == 64
    assert cfg.model.expert_tensor_parallel_num_weight_shards == 1
    assert cfg.ddp.num_distributed_optimizer_instances == 1
    assert cfg.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert cfg.env_vars.keys().isdisjoint(HYBRID_EP_ENV_NAMES)
    assert cfg.env_vars["NVTE_CPU_OFFLOAD_V1"] == 1
    assert cfg.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1
    assert cfg.env_vars["NVTE_NORM_BWD_USE_CUDNN"] == 1
    assert cfg.env_vars["NVTE_NORM_FWD_USE_CUDNN"] == 1
    assert cfg.env_vars["NVTE_USE_FAST_MATH"] == 1
    assert cfg.env_vars["NCCL_NVLS_CHUNKSIZE"] == 131072
    assert cfg.env_vars["NCCL_NVLS_NCHANNELS"] == 24
    assert cfg.env_vars["NCCL_SYM_CE_THRESHOLD"] == 1 << 40


@pytest.mark.unit
@pytest.mark.parametrize(
    ("recipe_factory", "tensor_model_parallel_size", "sequence_parallel"),
    [
        (nemotron_3_ultra_pretrain_256gpu_gb200_nvfp4_config, 2, True),
        (nemotron_3_ultra_pretrain_256gpu_gb300_nvfp4_config, 1, False),
    ],
    ids=["gb200", "gb300"],
)
def test_nvfp4_perf_recipes_use_gtp_partial_cuda_graphs_and_nccl_ep(
    recipe_factory, tensor_model_parallel_size: int, sequence_parallel: bool
) -> None:
    """GB200 and GB300 Ultra NVFP4 shard dense weights rack-locally with GTP instead of HSDP."""
    cfg = recipe_factory()

    assert cfg.model.tensor_model_parallel_size == tensor_model_parallel_size
    assert cfg.model.sequence_parallel is sequence_parallel
    assert cfg.model.expert_model_parallel_size == 64
    assert cfg.model.expert_tensor_parallel_size == 1
    assert cfg.mixed_precision.fp4 == "e2m1"
    assert cfg.mixed_precision.fp4_param_gather is True

    assert cfg.ddp.use_megatron_fsdp is False
    assert cfg.model.tensor_parallel_num_weight_shards == 64
    assert cfg.model.expert_tensor_parallel_num_weight_shards == 1
    assert cfg.ddp.num_distributed_optimizer_instances == 1

    assert cfg.model.cuda_graph_impl == "local"
    assert cuda_graph_module_names(cfg.model) == ["attn", "mamba", "moe_preprocess", "moe_router"]
    assert cfg.model.use_te_rng_tracker is True
    assert cfg.rng.te_rng_tracker is True

    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.moe_use_grouped_tensor is True
    assert cfg.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert cfg.env_vars.keys().isdisjoint(HYBRID_EP_ENV_NAMES)


@pytest.mark.unit
@pytest.mark.parametrize(
    "recipe_factory",
    [
        nemotron_3_ultra_pretrain_256gpu_gb300_nvfp4_config,
        nemotron_3_ultra_pretrain_256gpu_vrnvl72_nvfp4_config,
    ],
    ids=["gb300", "vrnvl72"],
)
def test_gb300_and_vrnvl72_nvfp4_perf_recipes_offload_without_activation_recompute(recipe_factory) -> None:
    """GB300 and VRNVL72 Ultra NVFP4 offload the expert MLP input and recompute no activation."""
    cfg = recipe_factory()

    assert cfg.model.recompute_granularity is None
    assert cfg.model.recompute_modules is None
    assert cfg.model.recompute_method is None
    assert cfg.model.recompute_num_layers is None

    assert cfg.model.fine_grained_activation_offloading is True
    assert cfg.model.offload_modules == ["fused_group_mlp"]
    assert cfg.model.min_offloaded_tensor_size == 500_000_000
    assert cfg.env_vars["NVTE_CPU_OFFLOAD_V1"] == 1
    assert cfg.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    "recipe_factory",
    [
        nemotron_3_ultra_pretrain_256gpu_gb300_fp8mx_config,
        nemotron_3_ultra_pretrain_256gpu_vrnvl72_fp8mx_config,
    ],
    ids=["gb300", "vrnvl72"],
)
def test_gb300_and_vrnvl72_fp8mx_perf_recipes_keep_moe_act_recompute(recipe_factory) -> None:
    """GB300 and VRNVL72 Ultra MXFP8 keep selective recompute of the expert activation."""
    cfg = recipe_factory()

    assert cfg.model.recompute_granularity == "selective"
    assert cfg.model.recompute_modules == ["moe_act"]


@pytest.mark.unit
def test_openmath_sft_recipe_name_matches_its_384gpu_layout() -> None:
    assert recipes.nemotron_3_ultra_sft_384gpu_h100_bf16_openmathinstruct2_packed_config is (
        nemotron_3_ultra_sft_384gpu_h100_bf16_openmathinstruct2_packed_config
    )
    assert nemotron_3_ultra_sft_openmathinstruct2_packed_config is (
        nemotron_3_ultra_sft_384gpu_h100_bf16_openmathinstruct2_packed_config
    )
    assert not hasattr(recipes, "nemotron_3_ultra_sft_192gpu_h100_bf16_openmathinstruct2_packed_config")


@pytest.mark.unit
def test_openmath_sft_uses_48_node_layout() -> None:
    cfg = nemotron_3_ultra_sft_openmathinstruct2_packed_config()

    assert cfg.model.tensor_model_parallel_size == 2
    assert cfg.model.pipeline_model_parallel_size == 12
    assert cfg.model.expert_model_parallel_size == 16
    assert cfg.model.expert_tensor_parallel_size == 1
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "hybridep"
    assert cfg.model.sequence_parallel is True
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.recompute_granularity == "selective"
    assert cfg.model.recompute_method is None
    assert cfg.model.recompute_num_layers is None
    assert cfg.model.recompute_modules == ["moe", "core_attn", "moe_act"]
    stages = cfg.model.hybrid_layer_pattern.split("|")
    assert [len(stage) for stage in stages] == [9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 11, 5]
    assert "".join(stages) == NEMOTRON_3_ULTRA_HYBRID_LAYER_PATTERN
    # The 48-node layout was validated without recomputing the pre-MLP norms.
    assert "layernorm" not in cfg.model.recompute_modules
    assert cfg.dist.distributed_timeout_minutes == 90
    assert cfg.env_vars["CUDA_DEVICE_MAX_CONNECTIONS"] == 1
    # The 48-node layout was validated with cuDNN normalization kernels.
    assert cfg.env_vars["NVTE_NORM_FWD_USE_CUDNN"] == 1
    assert cfg.env_vars["NVTE_NORM_BWD_USE_CUDNN"] == 1

    # 48 nodes x 8 GPUs: dense DP 16 keeps 8 microbatches per step, and expert DP 2 shards expert optimizer state.
    world_size = 384
    model = cfg.model
    data_parallel_size = world_size // (
        model.tensor_model_parallel_size * model.pipeline_model_parallel_size * model.context_parallel_size
    )
    expert_data_parallel_size = world_size // (
        model.pipeline_model_parallel_size * model.expert_model_parallel_size * model.expert_tensor_parallel_size
    )
    assert data_parallel_size == 16
    assert expert_data_parallel_size == 2
    assert cfg.train.global_batch_size % (cfg.train.micro_batch_size * data_parallel_size) == 0


@pytest.mark.unit
def test_openmath_sft_layout_change_keeps_training_contract() -> None:
    cfg = nemotron_3_ultra_sft_openmathinstruct2_packed_config()

    assert cfg.train.global_batch_size == 128
    assert cfg.train.micro_batch_size == 1
    assert cfg.model.seq_length == 4096
    assert cfg.model.pipeline_dtype == torch.bfloat16
    assert cfg.optimizer.lr == 5e-6
    assert cfg.optimizer.min_lr == 5e-7
    assert cfg.optimizer.adam_beta1 == 0.9
    assert cfg.optimizer.adam_beta2 == 0.98
    assert cfg.optimizer.adam_eps == 1e-8
    assert cfg.optimizer.weight_decay == 0.1
    assert cfg.scheduler.lr_decay_style == "cosine"
    assert cfg.scheduler.lr_warmup_iters == 250
    assert cfg.scheduler.lr_decay_iters == 1000
    assert cfg.rng.seed == 5678
    assert cfg.ddp.grad_reduce_in_fp32 is True
    assert cfg.ddp.use_distributed_optimizer is True

    assert cfg.train.train_iters == 1000
    assert cfg.train.global_batch_size == 128
    assert cfg.checkpoint.async_save is True
    assert cfg.dataset.hf_dataset.dataset_name == "openmathinstruct2"
    assert cfg.dataset.offline_packing_specs is not None
    assert cfg.dataset.offline_packing_specs.packed_sequence_size == 4096
    assert cfg.dataset.offline_packing_specs.tokenizer_model_name == NEMOTRON_3_ULTRA_TOKENIZER_NAME


@pytest.mark.unit
def test_openmath_peft_uses_validated_parallelism_values() -> None:
    cfg = nemotron_3_ultra_peft_openmathinstruct2_packed_config()

    assert cfg.model.tensor_model_parallel_size == 2
    assert cfg.model.pipeline_model_parallel_size == 4
    assert cfg.model.expert_model_parallel_size == 8
    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "hybridep"
    assert cfg.model.sequence_parallel is True
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.recompute_granularity == "selective"
    assert cfg.model.recompute_method is None
    assert cfg.model.recompute_num_layers is None
    assert cfg.model.recompute_modules == ["moe", "layernorm", "core_attn", "moe_act", "mlp", "shared_experts"]
    assert cfg.dist.distributed_timeout_minutes == 90

    assert cfg.optimizer.lr == 1e-4
    assert cfg.optimizer.min_lr == 1e-5
    assert cfg.train.train_iters == 1000
    assert cfg.train.global_batch_size == 128
    assert cfg.checkpoint.async_save is True


@pytest.mark.unit
def test_openmath_peft_none_disables_adapter() -> None:
    cfg = nemotron_3_ultra_peft_openmathinstruct2_packed_config(peft_scheme="none")
    assert cfg.peft is None


@pytest.mark.unit
def test_openmath_peft_recompute_modules_are_not_shared() -> None:
    cfg = nemotron_3_ultra_peft_openmathinstruct2_packed_config()
    cfg.model.recompute_modules.append("sentinel")

    fresh_cfg = nemotron_3_ultra_peft_openmathinstruct2_packed_config()
    assert fresh_cfg.model.recompute_modules == ["moe", "layernorm", "core_attn", "moe_act", "mlp", "shared_experts"]


@pytest.mark.unit
def test_openmath_sft_recompute_modules_are_not_shared() -> None:
    cfg = nemotron_3_ultra_sft_openmathinstruct2_packed_config()
    cfg.model.recompute_modules.append("sentinel")

    fresh_cfg = nemotron_3_ultra_sft_openmathinstruct2_packed_config()
    assert fresh_cfg.model.recompute_modules == ["moe", "core_attn", "moe_act"]


@pytest.mark.unit
def test_split_hybrid_layer_pattern_keeps_mtp_suffix() -> None:
    assert _split_hybrid_layer_pattern("MEM*E/*E", (2, 3)) == "ME|M*E/*E"


@pytest.mark.unit
@pytest.mark.parametrize(("pattern", "layers_per_stage"), [("MEM*E", (2, 2)), ("ME|M*E", (2, 3)), ("MEM*E", (5, 0))])
def test_split_hybrid_layer_pattern_rejects_mismatched_stages(pattern: str, layers_per_stage: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="Cannot split"):
        _split_hybrid_layer_pattern(pattern, layers_per_stage)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("recipe_factory", "is_nvfp4"),
    [
        (nemotron_3_ultra_pretrain_256gpu_b200_fp8mx_config, False),
        (nemotron_3_ultra_pretrain_256gpu_b200_nvfp4_config, True),
    ],
    ids=["fp8mx", "nvfp4"],
)
def test_b200_perf_recipes_use_tp4_pp4_vp2_ep32_te_cg_and_ncclep(recipe_factory, is_nvfp4: bool) -> None:
    """B200 Ultra FP8-MX and NVFP4 recipes use TP4/PP4/VP2/EP32, TE partial CG, and NCCL-EP."""
    cfg = recipe_factory()

    assert cfg.model.tensor_model_parallel_size == 4
    assert cfg.model.pipeline_model_parallel_size == 4
    assert cfg.model.virtual_pipeline_model_parallel_size == 2
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.sequence_parallel is True
    assert cfg.model.expert_model_parallel_size == 32
    assert cfg.model.expert_tensor_parallel_size == 1
    assert cfg.model.overlap_p2p_comm is True
    assert cfg.model.batch_p2p_comm is False
    assert cfg.model.seq_length == 8192
    assert cfg.train.global_batch_size == 256
    assert cfg.train.micro_batch_size == 1

    stages = cfg.model.hybrid_layer_pattern.split("|")
    assert [len(stage) for stage in stages] == [13, 14, 14, 14, 14, 14, 14, 11]
    assert "".join(stages) == NEMOTRON_3_ULTRA_HYBRID_LAYER_PATTERN

    assert cfg.ddp.use_megatron_fsdp is False
    assert cfg.ddp.use_distributed_optimizer is True
    assert cfg.ddp.num_distributed_optimizer_instances == 1

    assert cfg.model.cuda_graph_impl == "transformer_engine"
    assert cuda_graph_module_names(cfg.model) == ["attn", "mamba", "moe_router"]
    assert cfg.model.use_te_rng_tracker is True
    assert cfg.rng.te_rng_tracker is True

    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.moe_use_grouped_tensor is True
    assert cfg.model.moe_router_padding_for_quantization is True
    assert cfg.model.fine_grained_activation_offloading is True
    assert cfg.model.offload_modules == ["fused_group_mlp"]
    assert cfg.model.fine_grained_offloading_max_inflight_offloads == 1
    assert cfg.model.min_offloaded_tensor_size == 350_000_000
    assert cfg.model.recompute_granularity == "selective"
    assert cfg.model.recompute_modules == ["moe_act"]

    assert cfg.env_vars["CUDA_DEVICE_MAX_CONNECTIONS"] == 32
    assert cfg.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 0
    assert cfg.env_vars["NCCL_GRAPH_REGISTER"] == 0
    assert cfg.env_vars["NCCL_NVLS_ENABLE"] == 0
    assert cfg.env_vars["NVTE_CPU_OFFLOAD_V1"] == 1
    assert cfg.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1
    assert cfg.env_vars["TORCH_NCCL_AVOID_RECORD_STREAMS"] == 1
    assert cfg.env_vars["PYTORCH_CUDA_ALLOC_CONF"] == (
        "expandable_segments:True,graph_capture_record_stream_reuse:True"
    )
    assert cfg.env_vars.keys().isdisjoint(HYBRID_EP_ENV_NAMES)

    if is_nvfp4:
        assert cfg.mixed_precision.fp4 == "e2m1"
        assert cfg.mixed_precision.fp4_recipe == "nvfp4"
        assert cfg.mixed_precision.fp4_param_gather is True
        assert cfg.mixed_precision.first_last_layers_bf16 is True
        assert cfg.mixed_precision.num_layers_at_start_in_bf16 == 0
        assert cfg.mixed_precision.num_layers_at_end_in_bf16 == 16
        assert cfg.env_vars["NVTE_USE_FAST_MATH"] == 1
    else:
        assert cfg.mixed_precision.fp8 == "e4m3"
        assert cfg.mixed_precision.fp8_recipe == "mxfp8"
        assert "NVTE_USE_FAST_MATH" not in cfg.env_vars
