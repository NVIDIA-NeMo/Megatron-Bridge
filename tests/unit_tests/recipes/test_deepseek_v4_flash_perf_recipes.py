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

"""Regression tests for the DeepSeek V4 Flash performance recipes."""

from dataclasses import fields

import pytest
import torch

from megatron.bridge.perf_recipes.deepseek import (
    deepseek_v4_flash_pretrain_128gpu_b200_fp8mx_config,
    deepseek_v4_flash_pretrain_128gpu_b200_fp8mx_ncclep_config,
    deepseek_v4_flash_pretrain_128gpu_b300_fp8mx_config,
    deepseek_v4_flash_pretrain_128gpu_gb200_fp8mx_config,
    deepseek_v4_flash_pretrain_128gpu_gb300_fp8mx_config,
    deepseek_v4_flash_pretrain_128gpu_vrnvl72_fp8mx_config,
)
from megatron.bridge.perf_recipes.environment import HYBRID_EP_ENV_NAMES
from megatron.bridge.utils.cuda_graph import cuda_graph_module_names, is_full_iteration_cuda_graph
from tests.unit_tests.recipes.recipe_test_utils import patch_recipe_construction_dependencies


pytestmark = pytest.mark.unit

_FLASH_MOK_BACKEND_CONFIG = {
    "fwd_num_comm_sms": 40,
    "bwd_num_comm_sms": 40,
    "minibatch_size": 4096,
    "macrobatch_size": 32768,
    "schedule_capacity_multiplier": 0.0625,
    "all_gather_top_experts_chunk_bytes": 2048,
}


# GB300 and VRNVL72 hold a whole microbatch's routed rows (2 x 4096 tokens x top-6) in one MoK
# macrobatch.
_FLASH_GB300_MOK_BACKEND_CONFIG = {**_FLASH_MOK_BACKEND_CONFIG, "macrobatch_size": 49152}


def _assert_mok_experts(cfg, *, backend_config: dict[str, int | float] = _FLASH_MOK_BACKEND_CONFIG) -> None:
    """MoK replaces native dispatch, grouped MLP and combine, and rejects FC1 interleaving and stash."""
    assert cfg.model.moe_megakernel_backend == "mok"
    assert cfg.model.moe_megakernel_backend_config == backend_config
    assert cfg.model.moe_pad_experts_for_cuda_graph_inference is True
    assert cfg.model.moe_paged_stash is False
    assert cfg.model.moe_expert_rank_capacity_factor is None
    assert cfg.model.use_transformer_engine_op_fuser is False
    assert cfg.model.moe_mlp_glu_interleave_size is None
    assert cfg.model.moe_use_grouped_tensor is True
    assert cfg.model.moe_shared_expert_overlap is False
    assert cfg.model.tensor_model_parallel_size == 1
    assert cfg.model.expert_tensor_parallel_size == 1
    assert cfg.comm_overlap.overlap_moe_expert_parallel_comm is False
    assert cfg.comm_overlap.delay_wgrad_compute is False
    assert is_full_iteration_cuda_graph(cfg.model)
    assert cuda_graph_module_names(cfg.model) == []


@pytest.fixture(autouse=True)
def _keep_recipe_construction_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_recipe_construction_dependencies(monkeypatch)


def test_deepseek_v4_flash_128gpu_gb200_fp8mx_config() -> None:
    cfg = deepseek_v4_flash_pretrain_128gpu_gb200_fp8mx_config()

    assert cfg.model.tensor_model_parallel_size == 1
    assert cfg.model.pipeline_model_parallel_size == 1
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.expert_model_parallel_size == 32
    assert cfg.model.expert_tensor_parallel_size == 1
    assert cfg.model.sequence_parallel is False
    assert cfg.model.pipeline_model_parallel_layout is None
    assert "|" not in cfg.model.hybrid_layer_pattern
    assert len(cfg.model.hybrid_layer_pattern) == 86
    assert cfg.train.global_batch_size == 2048
    assert cfg.train.micro_batch_size == 1

    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.moe_use_grouped_tensor is True
    assert cfg.model.moe_router_force_load_balancing is True
    assert cfg.model.moe_flex_dispatcher_num_sms == 32
    assert cfg.model.moe_hybridep_num_sms is None
    assert cfg.model.moe_hybridep_num_sms_preprocessing == 108
    assert cfg.model.recompute_granularity == "selective"
    assert cfg.model.recompute_modules == ["mla_up_proj"]

    assert is_full_iteration_cuda_graph(cfg.model)
    assert cuda_graph_module_names(cfg.model) == []
    assert cfg.model.cuda_graph_warmup_steps == 3
    assert cfg.model.use_te_rng_tracker is True
    assert cfg.rng.te_rng_tracker is True
    assert cfg.rerun_state_machine.check_for_nan_in_loss is False
    assert cfg.ddp.check_for_nan_in_grad is False
    assert cfg.train.manual_gc is True
    assert cfg.train.manual_gc_interval == 500

    # Same MoK settings as GB300 and VRNVL72.
    _assert_mok_experts(cfg)

    assert cfg.model.csa_compress_rotary_base == 40_000
    assert cfg.model.rotary_scaling_factor == 4
    assert cfg.model.dsa_kernel_backend == "cudnn"
    assert cfg.model.dsa_indexer_loss_coeff == 0.01
    assert cfg.model.dsa_indexer_use_sparse_loss is True
    assert cfg.model.cross_entropy_fusion_impl == "native"
    assert cfg.model.quant_recipe is None
    assert cfg.model.moe_router_padding_for_fp8 is False
    assert cfg.model.moe_router_padding_for_quantization is True

    assert cfg.mixed_precision.fp8_param_gather is True
    assert cfg.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag is True
    assert cfg.optimizer.main_grads_dtype == torch.float32
    assert cfg.optimizer.main_params_dtype == torch.float32
    assert cfg.optimizer.exp_avg_dtype == torch.bfloat16
    assert cfg.optimizer.exp_avg_sq_dtype == torch.bfloat16
    assert cfg.optimizer.optimizer_offload_fraction == 1.0
    assert cfg.optimizer.offload_optimizer_states is False
    assert cfg.ddp.grad_reduce_in_fp32 is False
    assert cfg.ddp.average_in_collective is False
    assert cfg.comm_overlap.overlap_moe_expert_parallel_comm is False
    assert cfg.comm_overlap.delay_wgrad_compute is False

    assert cfg.checkpoint.load_optim is False
    assert cfg.checkpoint.load_rng is False
    assert cfg.checkpoint.save_optim is False
    assert cfg.env_vars["PYTORCH_CUDA_ALLOC_CONF"] == (
        "expandable_segments:True,graph_capture_record_stream_reuse:True"
    )
    assert cfg.env_vars["NCCL_GRAPH_REGISTER"] == 0
    assert cfg.env_vars["TORCH_NCCL_AVOID_RECORD_STREAMS"] == 0
    assert cfg.env_vars["CUDA_DEVICE_MAX_CONNECTIONS"] == 32
    assert cfg.env_vars["NVTE_FWD_LAYERNORM_SM_MARGIN"] == 20
    assert cfg.env_vars["NVTE_BWD_LAYERNORM_SM_MARGIN"] == 20
    assert cfg.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1
    assert cfg.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert cfg.env_vars.keys().isdisjoint(HYBRID_EP_ENV_NAMES)


def test_deepseek_v4_flash_128gpu_gb300_fp8mx_config() -> None:
    cfg = deepseek_v4_flash_pretrain_128gpu_gb300_fp8mx_config()

    assert cfg.model.tensor_model_parallel_size == 1
    assert cfg.model.pipeline_model_parallel_size == 1
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.expert_model_parallel_size == 64
    assert cfg.model.num_moe_experts % cfg.model.expert_model_parallel_size == 0
    assert cfg.train.global_batch_size == 2048
    assert cfg.train.micro_batch_size == 2
    # Selective granularity with no modules: nothing is recomputed.
    assert cfg.model.recompute_granularity == "selective"
    assert cfg.model.recompute_modules == []
    # GB300 builds on the shared HybridEP base and switches it to NCCL EP, as GB200 and VRNVL72 do.
    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.moe_flex_dispatcher_num_sms == 32
    assert cfg.model.moe_hybridep_num_sms is None
    assert is_full_iteration_cuda_graph(cfg.model)
    _assert_mok_experts(cfg, backend_config=_FLASH_GB300_MOK_BACKEND_CONFIG)
    # One macrobatch covers the routed rows a rank receives per microbatch under balanced routing.
    routed_rows = cfg.train.micro_batch_size * cfg.model.seq_length * cfg.model.moe_router_topk
    assert cfg.model.moe_megakernel_backend_config["macrobatch_size"] == routed_rows
    # Same manual GC interval as the GB200 entry point; the shared builder's is 10.
    assert cfg.train.manual_gc is True
    assert cfg.train.manual_gc_interval == 500
    assert cfg.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert cfg.env_vars.keys().isdisjoint(HYBRID_EP_ENV_NAMES)


def test_deepseek_v4_flash_128gpu_vrnvl72_fp8mx_matches_gb300_except_kernel_policy() -> None:
    vrnvl72_cfg = deepseek_v4_flash_pretrain_128gpu_vrnvl72_fp8mx_config()
    gb300_cfg = deepseek_v4_flash_pretrain_128gpu_gb300_fp8mx_config()

    _assert_mok_experts(vrnvl72_cfg, backend_config=_FLASH_GB300_MOK_BACKEND_CONFIG)
    # Rubin shares GB300's EP64 layout and 49152-row MoK macrobatch; it only drops the SwiGLU clamp.
    rubin_model_overrides = {"activation_func_clamp_value": None}
    assert vrnvl72_cfg.model.expert_model_parallel_size == 64
    assert vrnvl72_cfg.model.recompute_modules == []
    assert vrnvl72_cfg.train.manual_gc_interval == 500
    assert gb300_cfg.model.activation_func_clamp_value == 10.0
    assert vrnvl72_cfg.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1
    assert vrnvl72_cfg.env_vars["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] == 1
    # Both use NCCL EP.
    assert vrnvl72_cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert vrnvl72_cfg.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert vrnvl72_cfg.env_vars.keys().isdisjoint(HYBRID_EP_ENV_NAMES)
    assert gb300_cfg.model.moe_flex_dispatcher_backend == "ncclep"

    assert vars(vrnvl72_cfg.model) == {**vars(gb300_cfg.model), **rubin_model_overrides}
    # The environments differ only in Rubin's kernel policy.
    assert gb300_cfg.env_vars["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] == 0
    assert vrnvl72_cfg.env_vars == {**gb300_cfg.env_vars, "NVTE_ALLOW_NONDETERMINISTIC_ALGO": 1}
    for field in fields(vrnvl72_cfg):
        if field.name not in ("model", "env_vars"):
            assert getattr(vrnvl72_cfg, field.name) == getattr(gb300_cfg, field.name), field.name


def test_deepseek_v4_flash_128gpu_b300_fp8mx_config() -> None:
    cfg = deepseek_v4_flash_pretrain_128gpu_b300_fp8mx_config()

    assert cfg.model.tensor_model_parallel_size == 1
    assert cfg.model.pipeline_model_parallel_size == 4
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.expert_model_parallel_size == 8
    assert cfg.model.expert_tensor_parallel_size == 1
    assert cfg.model.pipeline_model_parallel_layout is not None
    assert cfg.train.global_batch_size == 2048
    assert cfg.train.micro_batch_size == 2
    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.batch_p2p_sync is False
    assert cfg.model.moe_paged_stash_buffer_size_factor_cuda == 1.5
    assert is_full_iteration_cuda_graph(cfg.model)
    # B300 keeps the native expert path of the shared GB300 base.
    assert cfg.model.moe_megakernel_backend is None
    assert cfg.model.moe_megakernel_backend_config is None
    assert cfg.model.moe_paged_stash is True
    assert cfg.model.moe_expert_rank_capacity_factor == 1.5
    assert cfg.model.use_transformer_engine_op_fuser is True
    assert cfg.model.moe_mlp_glu_interleave_size == 32
    assert cfg.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert cfg.env_vars.keys().isdisjoint(HYBRID_EP_ENV_NAMES)
    assert cfg.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1
    assert cfg.env_vars["NCCL_IGNORE_CPU_AFFINITY"] == 1


def test_deepseek_v4_flash_128gpu_b200_fp8mx_config() -> None:
    cfg = deepseek_v4_flash_pretrain_128gpu_b200_fp8mx_config()

    assert cfg.model.tensor_model_parallel_size == 1
    assert cfg.model.pipeline_model_parallel_size == 4
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.expert_model_parallel_size == 8
    assert cfg.model.expert_tensor_parallel_size == 1
    assert cfg.model.pipeline_model_parallel_layout is not None
    assert cfg.train.global_batch_size == 2048
    assert cfg.train.micro_batch_size == 1
    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.batch_p2p_sync is False
    assert cfg.model.cuda_graph_impl == "transformer_engine"
    assert cfg.model.cuda_graph_scope == ["attn", "moe_router", "moe_preprocess"]
    assert cfg.model.moe_pad_experts_for_cuda_graph_inference is False
    assert cfg.model.moe_paged_stash is False
    assert "mlp" in cfg.model.recompute_modules
    assert cfg.comm_overlap.delay_wgrad_compute is False
    assert cfg.comm_overlap.overlap_moe_expert_parallel_comm is False
    assert cfg.dist.distributed_timeout_minutes == 30
    assert cfg.env_vars["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"] == 8
    assert cfg.env_vars["NVLINK_DOMAIN_SIZE"] == 8
    assert cfg.env_vars["USE_MNNVL"] == 0
    assert cfg.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1


def test_deepseek_v4_flash_128gpu_b200_fp8mx_ncclep_config() -> None:
    cfg = deepseek_v4_flash_pretrain_128gpu_b200_fp8mx_ncclep_config()

    assert cfg.model.tensor_model_parallel_size == 1
    assert cfg.model.pipeline_model_parallel_size == 4
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.expert_model_parallel_size == 8
    assert cfg.model.expert_tensor_parallel_size == 1
    assert cfg.model.pipeline_model_parallel_layout is not None
    assert cfg.train.global_batch_size == 2048
    assert cfg.train.micro_batch_size == 1
    assert cfg.model.moe_token_dispatcher_type == "flex"
    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.batch_p2p_sync is False
    assert cfg.model.cuda_graph_impl == "transformer_engine"
    assert cfg.model.cuda_graph_scope == ["attn", "moe_router", "moe_preprocess"]
    assert cfg.model.moe_pad_experts_for_cuda_graph_inference is False
    assert cfg.model.moe_paged_stash is False
    assert "mlp" in cfg.model.recompute_modules
    assert cfg.comm_overlap.delay_wgrad_compute is False
    assert cfg.comm_overlap.overlap_moe_expert_parallel_comm is False
    assert cfg.dist.distributed_timeout_minutes == 30
    assert cfg.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert cfg.env_vars.keys().isdisjoint(HYBRID_EP_ENV_NAMES)
    assert cfg.env_vars["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    assert cfg.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1
