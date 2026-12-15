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

"""Tests for Qwen3.5-VL performance workload presets."""

import dataclasses
import importlib
import inspect
import math
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from megatron.core.transformer.transformer_block import get_num_layers_to_build

from megatron.bridge.models.qwen_vl.data.collate_fn import QWEN_VL_MAX_PIXELS, QWEN_VL_MIN_PIXELS
from megatron.bridge.perf_recipes.qwen_vl.common import _select_gdn_kernel_backend
from megatron.bridge.perf_recipes.qwen_vl.gb200.qwen35_vl import (
    qwen35_vl_35b_a3b_pretrain_8gpu_gb200_bf16_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_gb200_fp8cs_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_gb200_fp8mx_config,
)
from megatron.bridge.perf_recipes.qwen_vl.gb300.qwen35_vl import (
    _build_qwen35_vl_35b_a3b_gb300_bf16,
    _build_qwen35_vl_35b_a3b_gb300_fp8mx,
    _build_qwen35_vl_397b_a17b_gb300_fp8mx,
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_bf16_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8cs_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_config,
    qwen35_vl_122b_a10b_pretrain_32gpu_gb300_bf16_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_bf16_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8cs_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8mx_config,
)
from megatron.bridge.perf_recipes.qwen_vl.h100.qwen35_vl import (
    qwen35_vl_35b_a3b_pretrain_16gpu_h100_bf16_config,
    qwen35_vl_35b_a3b_pretrain_16gpu_h100_fp8cs_config,
    qwen35_vl_122b_a10b_pretrain_128gpu_h100_bf16_config,
    qwen35_vl_122b_a10b_pretrain_128gpu_h100_fp8cs_config,
)
from megatron.bridge.perf_recipes.qwen_vl.vrnvl72.qwen35_vl import (
    qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_bf16_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8cs_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8mx_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_bf16_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8cs_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8mx_config,
)
from megatron.bridge.utils.cuda_graph import cuda_graph_module_names
from tests.unit_tests.recipes.recipe_test_utils import (
    _OfflineModelProvider,
    discover_recipe_factories,
    patch_recipe_construction_dependencies,
    recipe_factory_id,
)


pytestmark = pytest.mark.unit

_PERF_SCRIPTS_DIR = Path(__file__).resolve().parents[4] / "scripts" / "performance"
if str(_PERF_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_PERF_SCRIPTS_DIR))


@pytest.mark.parametrize(
    ("recipe_fn", "expected_pp_size", "expected_vp_size"),
    [
        (
            qwen35_vl_122b_a10b_pretrain_128gpu_h100_bf16_config,
            8,
            2,
        ),
        (
            qwen35_vl_122b_a10b_pretrain_128gpu_h100_fp8cs_config,
            8,
            2,
        ),
    ],
)
def test_qwen35_vl_122b_h100_pipeline_layout(
    recipe_fn: Callable,
    expected_pp_size: int,
    expected_vp_size: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_recipe_construction_dependencies(monkeypatch)

    num_layers = 2 * 48  # Hybrid separates attention/GDN and MLP within each HF block.
    config = recipe_fn()
    pp_size = config.model.pipeline_model_parallel_size
    vp_size = config.model.virtual_pipeline_model_parallel_size

    assert num_layers % pp_size == 0
    assert vp_size is not None
    assert (num_layers // pp_size) % vp_size == 0
    assert pp_size == expected_pp_size
    assert vp_size == expected_vp_size


def test_qwen35_vl_35b_h100_fp8cs_pipeline_layout_builds_all_layers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 35B FP8-CS topology should allocate all 80 Hybrid layers (40 HF blocks)."""
    patch_recipe_construction_dependencies(monkeypatch)
    config = qwen35_vl_35b_a3b_pretrain_16gpu_h100_fp8cs_config()
    model = config.model
    allocation_config = SimpleNamespace(
        pipeline_model_parallel_layout=getattr(model, "pipeline_model_parallel_layout", None),
        num_layers_in_first_pipeline_stage=getattr(model, "num_layers_in_first_pipeline_stage", None),
        num_layers_in_last_pipeline_stage=getattr(model, "num_layers_in_last_pipeline_stage", None),
        account_for_embedding_in_pipeline_split=False,
        account_for_loss_in_pipeline_split=False,
        num_layers=80,
        pipeline_model_parallel_size=model.pipeline_model_parallel_size,
        virtual_pipeline_model_parallel_size=model.virtual_pipeline_model_parallel_size,
    )

    allocated_layers = sum(
        get_num_layers_to_build(allocation_config, vp_stage=vp_stage, pp_rank=pp_rank)
        for pp_rank in range(model.pipeline_model_parallel_size)
        for vp_stage in range(model.virtual_pipeline_model_parallel_size)
    )

    assert allocated_layers == 80


def test_qwen35_vl_35b_h100_measured_performance_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """The H100 factory should retain the measured 185-TFLOP execution policy."""
    patch_recipe_construction_dependencies(monkeypatch)

    config = qwen35_vl_35b_a3b_pretrain_16gpu_h100_bf16_config()

    assert config.model.tensor_model_parallel_size == 1
    assert config.model.pipeline_model_parallel_size == 2
    assert config.model.context_parallel_size == 1
    assert config.model.virtual_pipeline_model_parallel_size is None
    # Preserve the measured 17/23 HF-block split in Hybrid layer counts.
    assert config.model.num_layers_in_first_pipeline_stage == 2 * 17
    assert config.model.num_layers_in_last_pipeline_stage == 2 * 23
    assert config.model.expert_model_parallel_size == 8
    assert config.model.expert_tensor_parallel_size == 1
    assert config.model.sequence_parallel is False
    assert config.train.micro_batch_size == 1
    assert config.train.global_batch_size == 512

    assert config.model.moe_token_dispatcher_type == "flex"
    assert config.model.moe_flex_dispatcher_backend == "hybridep"
    assert config.model.moe_flex_dispatcher_num_sms == 16
    assert config.model.moe_hybridep_num_sms is None
    assert config.model.moe_hybridep_num_sms_preprocessing == 16
    assert config.model.moe_permute_fusion is True
    assert config.model.moe_permute_fusion_into_hybridep is True
    assert config.model.moe_router_force_load_balancing is True
    assert config.model.moe_shared_expert_overlap is False
    assert config.model.overlap_dispatch_backward_with_experts_wgrad is True

    assert config.model.recompute_granularity is None
    assert config.model.recompute_method is None
    assert config.model.recompute_num_layers is None
    assert config.model.recompute_modules == []
    assert config.model.cuda_graph_impl == "transformer_engine"
    assert cuda_graph_module_names(config.model) == ["attn", "moe_router", "moe_preprocess"]
    assert config.model.vision_cuda_graph_impl == "transformer_engine"
    assert config.model.vision_cuda_graph_scope == ["attn", "mlp"]
    assert config.model.max_vision_cuda_graph_seq_length == 784
    assert config.model.use_te_rng_tracker is True
    assert config.rng.te_rng_tracker is True

    assert config.optimizer.use_precision_aware_optimizer is True
    assert config.optimizer.main_params_dtype == torch.float32
    assert config.optimizer.main_grads_dtype == torch.float32
    assert config.optimizer.exp_avg_dtype == torch.bfloat16
    assert config.optimizer.exp_avg_sq_dtype == torch.bfloat16
    assert config.optimizer.overlap_param_gather is False
    assert config.optimizer.overlap_param_gather_with_optimizer_step is False
    assert config.ddp.overlap_grad_reduce is False
    assert config.ddp.overlap_param_gather is False
    assert config.comm_overlap.tp_comm_overlap is False
    assert config.comm_overlap.overlap_grad_reduce is False
    assert config.comm_overlap.overlap_param_gather is False
    assert config.comm_overlap.overlap_param_gather_with_optimizer_step is False
    assert config.comm_overlap.overlap_moe_expert_parallel_comm is False
    assert config.comm_overlap.delay_wgrad_compute is False
    assert config.model.batch_p2p_sync is False

    assert config.env_vars["CUDA_DEVICE_MAX_CONNECTIONS"] == 32
    assert config.env_vars["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"] == 8
    assert config.env_vars["NUM_OF_TOKENS_PER_CHUNK_COMBINE_API"] == 64
    assert config.env_vars["NUM_OF_TOKENS_PER_CHUNK_DISPATCH_API"] == 64
    assert config.env_vars["NUM_OF_TOKENS_PER_CHUNK_PREPROCESSING_API"] == 64
    assert config.env_vars["NVLINK_DOMAIN_SIZE"] == 8
    assert config.env_vars["USE_MNNVL"] == 0
    assert config.env_vars["NVTE_BWD_LAYERNORM_SM_MARGIN"] == 0
    assert config.env_vars["NVTE_FWD_LAYERNORM_SM_MARGIN"] == 0
    assert config.env_vars["NVTE_NORM_BWD_USE_CUDNN"] == 1
    assert config.env_vars["NVTE_NORM_FWD_USE_CUDNN"] == 1


@pytest.mark.parametrize(
    ("recipe_fn", "expected_micro_batch_size", "expected_graph_modules"),
    [
        (
            qwen35_vl_35b_a3b_pretrain_8gpu_gb200_bf16_config,
            2,
            [],
        ),
        (
            qwen35_vl_35b_a3b_pretrain_8gpu_gb200_fp8cs_config,
            3,
            [],
        ),
        (
            qwen35_vl_35b_a3b_pretrain_8gpu_gb200_fp8mx_config,
            3,
            ["moe_router", "moe_preprocess"],
        ),
    ],
)
def test_qwen35_vl_35b_gb200_measured_performance_defaults(
    recipe_fn: Callable,
    expected_micro_batch_size: int,
    expected_graph_modules: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real GB200 factories should retain their precision-specific defaults."""
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()

    assert config.train.micro_batch_size == expected_micro_batch_size
    assert config.train.global_batch_size == 480
    assert config.model.moe_router_force_load_balancing is True
    assert config.model.moe_flex_dispatcher_backend == "hybridep"
    expected_graph_impl = "transformer_engine" if expected_graph_modules else "none"
    assert config.model.cuda_graph_impl == expected_graph_impl
    assert config.model.cuda_graph_scope is None
    assert bool(config.model.cuda_graph_modules) is bool(expected_graph_modules)
    assert cuda_graph_module_names(config.model) == expected_graph_modules
    assert config.env_vars["NVTE_NORM_BWD_USE_CUDNN"] == 1
    assert config.env_vars["NVTE_NORM_FWD_USE_CUDNN"] == 1


def test_qwen35_vl_perf_recipes_enable_gdn_conv_fusion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Qwen3.5-VL perf recipes should fuse the GatedDeltaNet pre-gated-delta-rule path.

    The flag lives in ``_qwen35_vl_common`` so it applies to every Qwen3.5-VL perf
    recipe regardless of platform -- it selects Triton kernels, not a
    hardware-specific path.

    Skipped when the installed Megatron-Core predates
    ``gdn_pre_gated_delta_rule_fusion``; the recipe guards on the same condition,
    so on an older core the flag is intentionally not set. The assertion below
    starts running as soon as the core is bumped.
    """
    patch_recipe_construction_dependencies(monkeypatch)

    config = qwen35_vl_35b_a3b_pretrain_8gpu_gb200_bf16_config()

    if not hasattr(type(config.model), "gdn_pre_gated_delta_rule_fusion") and not hasattr(
        config.model, "gdn_pre_gated_delta_rule_fusion"
    ):
        pytest.skip("Megatron-Core does not expose gdn_pre_gated_delta_rule_fusion")

    assert config.model.gdn_pre_gated_delta_rule_fusion is True


def test_qwen35_vl_35b_vrnvl72_fp8mx_enables_cutedsl_grouped_mlp(monkeypatch: pytest.MonkeyPatch) -> None:
    """The VRNVL72 35B MXFP8 recipe should route the MoE experts through the CuTe DSL grouped MLP.

    Transformer Engine only matches the fused grouped MLP when the op fuser, the
    32-wide GLU interleaving and the NVTE_CUTEDSL_FUSED_GROUPED_MLP gate are all
    set. If any one is missing TE does not raise -- it silently falls back to the
    cuBLASLt grouped GEMM -- so assert all three together. The GB300 MXFP8 recipe
    runs MoK instead (test_qwen35_vl_gb300_fp8mx_runs_moe_on_mok).
    """
    patch_recipe_construction_dependencies(monkeypatch)

    config = qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8mx_config()

    assert config.model.use_transformer_engine_op_fuser is True
    assert config.model.moe_mlp_glu_interleave_size == 32
    assert config.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1
    assert getattr(config.model, "moe_megakernel_backend", None) is None

    # The fused kernel is MXFP8-only; the recipe must still select that recipe.
    assert config.mixed_precision.fp8 == "e4m3"
    assert config.mixed_precision.fp8_recipe == "mxfp8"

    # SwiGLU is a precondition of ForwardGroupedMLP_CuTeGEMMSwiGLU_MXFP8, and the
    # fused kernel additionally requires FC1/FC2 dims divisible by 64 with
    # fc1_out == 2 * fc2_in.
    assert config.model.gated_linear_unit is True
    assert config.model.hidden_size % 64 == 0
    assert config.model.moe_ffn_hidden_size % 64 == 0


def test_qwen35_vl_35b_gb300_bf16_does_not_enable_cutedsl_grouped_mlp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CuTe DSL grouped MLP is MXFP8-only, so the BF16 recipe must not enable it."""
    patch_recipe_construction_dependencies(monkeypatch)

    config = qwen35_vl_35b_a3b_pretrain_8gpu_gb300_bf16_config()

    assert config.model.use_transformer_engine_op_fuser is False
    assert "NVTE_CUTEDSL_FUSED_GROUPED_MLP" not in config.env_vars


# GB300 recipes whose MoE layers run on the MoK megakernel: the MXFP8 35B-A3B and 397B-A17B benchmarks, the two the
# megakernel was measured with on Qwen3.5-VL. MoK does not support FP8 current scaling; the BF16, 122B and other
# platforms' recipes, including the VRNVL72 recipes built on GB300 bases, keep the native dispatcher.
_MOK_RECIPES = (
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8mx_config,
)


@pytest.mark.parametrize(
    "recipe_fn",
    [
        qwen35_vl_35b_a3b_pretrain_8gpu_gb300_bf16_config,
        qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8cs_config,
        qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_config,
        qwen35_vl_397b_a17b_pretrain_64gpu_gb300_bf16_config,
        qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8cs_config,
        qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8mx_config,
    ],
)
def test_qwen35_vl_gb300_enables_attn_partial_cuda_graph(recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    """The GB300 35B/397B benchmarks must capture ``attn`` alongside the MoE graphs.

    The native recipes graph the MoE router and preprocessing; the MoK recipes graph the whole MoE layer (``moe``),
    because MoK rejects a graph that ends between the router and the megakernel.

    This has to be asserted on the FINAL config, not on the assignment in the
    recipe body: ``_qwen35_vl_post`` runs afterwards and sets
    ``cuda_graph_impl="none"`` plus ``clear_cuda_graph_modules``, so a module list
    declared before it is dead code. ``_enable_partial_cuda_graphs`` re-enables the
    graphs after that hook.

    ``attn`` is the module that carries the win: at 397B under forced load
    balancing it moved the step from 390.5 to 580.2 TFLOP/s/GPU with GPU kernel
    time unchanged, the gain being per-launch CPU overhead removed by replay.
    """
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()

    assert config.model.cuda_graph_impl == "transformer_engine"
    # set_cuda_graph_modules writes cuda_graph_modules and nulls cuda_graph_scope;
    # MCore asserts if both are set at once.
    assert config.model.cuda_graph_scope is None
    expected_modules = {"attn", "moe"} if recipe_fn in _MOK_RECIPES else {"attn", "moe_router", "moe_preprocess"}
    assert set(cuda_graph_module_names(config.model)) == expected_modules
    # Graphs require the TE RNG tracker. `_benchmark_common` derives these flags from
    # the cuda_graph_impl value at its own call time, so re-enabling graphs later must
    # set them explicitly or model build asserts. Assert on the FINAL config.
    assert config.model.use_te_rng_tracker is True
    assert config.rng.te_rng_tracker is True


def test_qwen35_vl_122b_gb300_keeps_cuda_graphs_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 122B GB300 benchmark is deliberately NOT part of the attn-graph change."""
    patch_recipe_construction_dependencies(monkeypatch)

    config = qwen35_vl_122b_a10b_pretrain_32gpu_gb300_bf16_config()

    assert config.model.cuda_graph_impl == "none"
    assert cuda_graph_module_names(config.model) == []


@pytest.mark.parametrize(
    "recipe_fn",
    [
        qwen35_vl_397b_a17b_pretrain_64gpu_gb300_bf16_config,
        qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8cs_config,
        qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8mx_config,
        qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8cs_config,
    ],
)
def test_qwen35_vl_397b_hybridep_domain_matches_expert_parallel_size(
    recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The GB300 397B recipes and the VRNVL72 FP8-CS alias state the HybridEP env inline.

    HybridEP asserts that the EP group size is divisible by
    ``NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN``, and the launcher only re-derives
    that env when a CLI override changes EP, so the two must stay in sync here.
    The VRNVL72 397B BF16 and MXFP8 recipes run NCCL EP and carry no HybridEP env.
    The GB300 MXFP8 recipe runs MoK, which builds no dispatcher, and keeps the HybridEP
    settings for the native path (see _enable_mok_megakernel), so they must still match.
    """
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()

    assert config.model.moe_flex_dispatcher_backend == "hybridep"
    assert config.env_vars["NUM_OF_HYBRID_EP_RANKS_PER_NVLINK_DOMAIN"] == config.model.expert_model_parallel_size


# Qwen3.5-VL vision patching (``patch_size`` and ``merge_size`` in the HF preprocessor config).
_QWEN35_VL_PATCH_SIZE = 16
_QWEN35_VL_MERGE_SIZE = 2


def _vision_patches_per_mock_image(config) -> int:
    """Vision patches that one mock image becomes on the Qwen-VL data path.

    The collate resizes every image twice: ``qwen_vl_utils.process_vision_info`` first snaps it to a multiple of
    ``image_patch_size * SPATIAL_MERGE_SIZE`` (28) within its default pixel bounds, then the HF processor resizes it
    with transformers' ``smart_resize`` at factor 32 within QWEN_VL_MIN_PIXELS and QWEN_VL_MAX_PIXELS. The collate
    passes no ``image_patch_size``, so the default of ``process_vision_info`` applies.
    """
    from qwen_vl_utils import vision_process
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    image_patch_size = inspect.signature(vision_process.process_vision_info).parameters["image_patch_size"].default
    # The mock builder reads ``image_size`` as (width, height).
    width, height = config.dataset.image_size
    height, width = vision_process.smart_resize(
        height, width, factor=image_patch_size * vision_process.SPATIAL_MERGE_SIZE
    )
    height, width = smart_resize(
        height,
        width,
        factor=_QWEN35_VL_PATCH_SIZE * _QWEN35_VL_MERGE_SIZE,
        min_pixels=QWEN_VL_MIN_PIXELS,
        max_pixels=QWEN_VL_MAX_PIXELS,
    )
    return (height // _QWEN35_VL_PATCH_SIZE) * (width // _QWEN35_VL_PATCH_SIZE)


def _assert_vision_graph_covers_one_microbatch(config) -> None:
    """The vision CUDA graph cap must equal the vision patches per microbatch of the recipe's mock data.

    A longer vision sequence than the cap stops the run, and a shorter one is padded to the cap on every graph replay.
    """
    assert config.model.vision_cuda_graph_impl == "transformer_engine"
    assert config.model.vision_cuda_graph_scope == ["attn", "mlp"]
    assert config.model.max_vision_cuda_graph_seq_length == (
        config.train.micro_batch_size * config.dataset.num_images * _vision_patches_per_mock_image(config)
    )


def _assert_cutedsl_grouped_mlp(config) -> None:
    """The op fuser, the 32-wide GLU interleaving and the env gate only take effect together, under MXFP8."""
    assert config.model.use_transformer_engine_op_fuser is True
    assert config.model.moe_mlp_glu_interleave_size == 32
    assert config.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1
    assert config.mixed_precision.fp8 == "e4m3"
    assert config.mixed_precision.fp8_recipe == "mxfp8"


def test_qwen35_vl_35b_vrnvl72_fp8mx_uses_the_vrnvl72_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The VRNVL72 35B MXFP8 benchmark runs EP 4 with the kernel settings measured there, under forced balancing."""
    patch_recipe_construction_dependencies(monkeypatch)

    config = qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8mx_config()

    assert config.model.tensor_model_parallel_size == 1
    assert config.model.pipeline_model_parallel_size == 1
    assert config.model.context_parallel_size == 1
    assert config.model.expert_model_parallel_size == 4
    assert config.model.expert_tensor_parallel_size == 1
    assert config.train.micro_batch_size == 4
    assert config.train.global_batch_size == 1024
    assert config.model.moe_router_force_load_balancing is True
    assert config.dataset.num_workers == 8

    _assert_cutedsl_grouped_mlp(config)
    # No recompute, like the GB300 base.
    assert getattr(config.model, "recompute_granularity", None) is None
    assert config.model.recompute_modules == []
    assert config.model.use_grouped_gemm_for_shared_expert is True
    assert config.model.moe_shared_expert_glu_interleave_size == 32

    assert config.model.moe_flex_dispatcher_backend == "ncclep"
    assert config.model.moe_use_grouped_tensor is True
    assert config.model.overlap_dispatch_backward_with_experts_wgrad is True
    assert config.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert not any(name.startswith(("NUM_OF_HYBRID_EP_", "NUM_OF_TOKENS_PER_CHUNK_")) for name in config.env_vars)

    assert config.model.cuda_graph_impl == "transformer_engine"
    assert set(cuda_graph_module_names(config.model)) == {"attn", "moe_router", "moe_preprocess"}
    _assert_vision_graph_covers_one_microbatch(config)

    assert config.env_vars["NVTE_FWD_LAYERNORM_SM_MARGIN"] == 0
    assert config.env_vars["NVTE_BWD_LAYERNORM_SM_MARGIN"] == 0
    assert config.env_vars["NVTE_NORM_FWD_USE_CUDNN"] == 1
    assert config.env_vars["NVTE_NORM_BWD_USE_CUDNN"] == 1
    assert (
        config.env_vars["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True,graph_capture_record_stream_reuse:True"
    )
    assert config.env_vars["TORCH_NCCL_AVOID_RECORD_STREAMS"] == 0


def test_qwen35_vl_397b_vrnvl72_fp8mx_uses_the_vrnvl72_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The VRNVL72 397B MXFP8 benchmark adds the CuTe DSL grouped MLP and the kernel settings measured on VRNVL72."""
    patch_recipe_construction_dependencies(monkeypatch)

    config = qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8mx_config()

    assert config.model.expert_model_parallel_size == 32
    assert config.train.micro_batch_size == 1
    assert config.train.global_batch_size == 1024
    assert config.model.moe_router_force_load_balancing is True

    _assert_cutedsl_grouped_mlp(config)
    assert config.model.recompute_granularity == "selective"
    assert config.model.recompute_modules == ["gdn_norm_out"]
    assert config.model.moe_flex_dispatcher_backend == "ncclep"
    assert config.model.moe_use_grouped_tensor is True
    # Built on the GB300 MXFP8 base, not the tuned GB300 recipe: the Adam moments stay in FP32.
    assert config.optimizer.use_precision_aware_optimizer is False
    assert getattr(config.model, "use_grouped_gemm_for_shared_expert", False) is False
    assert getattr(config.model, "overlap_dispatch_backward_with_experts_wgrad", False) is False

    assert config.model.cuda_graph_impl == "transformer_engine"
    assert set(cuda_graph_module_names(config.model)) == {"attn", "moe_router", "moe_preprocess"}
    _assert_vision_graph_covers_one_microbatch(config)

    assert config.env_vars["NCCL_EP_HT_EM_PULL_PUSH"] == 1
    assert not any(name.startswith(("NUM_OF_HYBRID_EP_", "NUM_OF_TOKENS_PER_CHUNK_")) for name in config.env_vars)
    assert config.env_vars["NVTE_FWD_LAYERNORM_SM_MARGIN"] == 16
    assert config.env_vars["NVTE_BWD_LAYERNORM_SM_MARGIN"] == 16
    assert "NVTE_NORM_FWD_USE_CUDNN" not in config.env_vars


@pytest.mark.parametrize(
    ("recipe_fn", "gb300_recipe_fn"),
    [
        (qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_bf16_config, _build_qwen35_vl_35b_a3b_gb300_bf16),
        (qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8cs_config, qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8cs_config),
        (qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_bf16_config, qwen35_vl_397b_a17b_pretrain_64gpu_gb300_bf16_config),
        (
            qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8cs_config,
            qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8cs_config,
        ),
    ],
    ids=recipe_factory_id,
)
def test_qwen35_vl_vrnvl72_bf16_fp8cs_aliases_skip_the_vrnvl72_mxfp8_settings(
    recipe_fn: Callable, gb300_recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the MXFP8 VRNVL72 recipes were measured; the BF16 and FP8-CS aliases keep their GB300 layout and FLA."""
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()
    gb300_config = gb300_recipe_fn()

    assert config.model.expert_model_parallel_size == gb300_config.model.expert_model_parallel_size
    assert config.train.micro_batch_size == gb300_config.train.micro_batch_size
    assert config.train.global_batch_size == gb300_config.train.global_batch_size
    assert config.model.recompute_modules == gb300_config.model.recompute_modules
    assert config.model.use_transformer_engine_op_fuser == gb300_config.model.use_transformer_engine_op_fuser
    assert getattr(config.model, "vision_cuda_graph_impl", "none") == "none"
    assert config.env_vars["NVTE_FWD_LAYERNORM_SM_MARGIN"] == 20
    assert "NVTE_CUTEDSL_FUSED_GROUPED_MLP" not in config.env_vars


_MISSING = object()


@pytest.mark.parametrize(
    ("recipe_fn", "gb300_recipe_fn"),
    [
        (qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8mx_config, _build_qwen35_vl_35b_a3b_gb300_fp8mx),
        (qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8mx_config, _build_qwen35_vl_397b_a17b_gb300_fp8mx),
    ],
    ids=recipe_factory_id,
)
def test_qwen35_vl_vrnvl72_fp8mx_model_settings_exist_on_the_provider(
    recipe_fn: Callable, gb300_recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every model field the VRNVL72 MXFP8 recipes change from GB300 exists on the real Qwen3.5-VL MoE provider.

    The tests above read the fields back from ``_OfflineModelProvider``, which accepts any attribute. A field that
    Megatron-Core or the provider renamed would leave the recipe on the old path while those tests pass.
    """
    from megatron.bridge.models.qwen_vl.qwen35_vl_provider import Qwen35VLMoEModelProvider

    patch_recipe_construction_dependencies(monkeypatch)

    model = recipe_fn().model
    gb300_model = gb300_recipe_fn().model
    changed = {
        name
        for name in vars(model).keys() | vars(gb300_model).keys()
        if getattr(model, name, _MISSING) != getattr(gb300_model, name, _MISSING)
    }

    assert "max_vision_cuda_graph_seq_length" in changed
    provider_fields = {field.name for field in dataclasses.fields(Qwen35VLMoEModelProvider)}
    assert changed <= provider_fields, sorted(changed - provider_fields)


def test_qwen35_vl_397b_gb300_fp8mx_uses_the_tuned_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The default GB300 397B MXFP8 benchmark adds the tuned settings to its MXFP8 base, on real provider fields."""
    from megatron.bridge.models.qwen_vl.qwen35_vl_provider import Qwen35VLMoEModelProvider

    patch_recipe_construction_dependencies(monkeypatch)

    config = qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8mx_config()
    base = _build_qwen35_vl_397b_a17b_gb300_fp8mx()

    assert config.model.moe_megakernel_backend == "mok"
    assert config.model.use_transformer_engine_op_fuser is False
    assert getattr(config.model, "moe_mlp_glu_interleave_size", None) is None
    assert config.model.vision_cuda_graph_impl == "transformer_engine"
    assert config.model.vision_cuda_graph_scope == ["attn", "mlp"]
    # The cap covers the real-data vision sequences at MBS 1, so the mock images fit under it.
    assert config.model.max_vision_cuda_graph_seq_length == 1029
    assert config.model.max_vision_cuda_graph_seq_length >= (
        config.train.micro_batch_size * config.dataset.num_images * _vision_patches_per_mock_image(config)
    )
    assert config.model.recompute_granularity == "selective"
    assert config.model.recompute_modules == ["core_attn", "gdn_norm_out"]

    assert config.optimizer.use_precision_aware_optimizer is True
    assert config.optimizer.main_params_dtype == torch.float32
    assert config.optimizer.main_grads_dtype == torch.float32
    assert config.optimizer.exp_avg_dtype == torch.bfloat16
    assert config.optimizer.exp_avg_sq_dtype == torch.bfloat16
    # FP32 main parameters and gradients are the defaults, so only the moments change.
    optimizer_changed = {
        name
        for name in vars(config.optimizer).keys() | vars(base.optimizer).keys()
        if getattr(config.optimizer, name, _MISSING) != getattr(base.optimizer, name, _MISSING)
    }
    assert optimizer_changed == {"use_precision_aware_optimizer", "exp_avg_dtype", "exp_avg_sq_dtype"}

    # The environment is the base's plus exactly these settings.
    assert config.env_vars == {
        **base.env_vars,
        "NUM_OF_TOKENS_PER_CHUNK_DISPATCH_API": 128,
        "NUM_OF_TOKENS_PER_CHUNK_PREPROCESSING_API": 128,
        "NVTE_FWD_LAYERNORM_SM_MARGIN": 16,
        "NVTE_BWD_LAYERNORM_SM_MARGIN": 16,
        "NVTE_GROUPED_LINEAR_SINGLE_PARAM": 1,
    }

    # Only these model fields differ from the MXFP8 base, and the real provider declares each of them.
    changed = {
        name
        for name in vars(config.model).keys() | vars(base.model).keys()
        if getattr(config.model, name, _MISSING) != getattr(base.model, name, _MISSING)
    }
    assert changed == {
        "cuda_graph_modules",
        "max_vision_cuda_graph_seq_length",
        "moe_megakernel_backend",
        "moe_megakernel_backend_config",
        "moe_single_grouped_weight",
        "moe_use_grouped_tensor",
        "recompute_granularity",
        "recompute_modules",
        "vision_cuda_graph_impl",
        "vision_cuda_graph_scope",
    }
    provider_fields = {field.name for field in dataclasses.fields(Qwen35VLMoEModelProvider)}
    assert changed <= provider_fields, sorted(changed - provider_fields)


# GB300 recipes that run GatedDeltaNet on cuDNN once Megatron-Core exposes gdn_kernel_backend.
_GB300_CUDNN_GDN_RECIPES = (
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_bf16_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8cs_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_bf16_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8cs_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8mx_config,
)
# VRNVL72 recipes that keep the GB300 base's cuDNN GDN backend: 35B/397B MXFP8 and 397B BF16.
_VRNVL72_CUDNN_GDN_RECIPES = (
    qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8mx_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_bf16_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8mx_config,
)
# The remaining VRNVL72 BF16 and FP8-CS aliases keep FLA until cuDNN GDN is measured at those model sizes and
# precisions.
_VRNVL72_FLA_ALIASES = (
    qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_bf16_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8cs_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8cs_config,
)
_QWEN35_VL_PERF_RECIPES = tuple(
    factory
    for factory in discover_recipe_factories(importlib.import_module("megatron.bridge.perf_recipes.qwen_vl"))
    if factory.__name__.startswith("qwen35_vl_")
)


@pytest.fixture
def megatron_core_with_gdn_kernel_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the offline provider the field NVIDIA/Megatron-LM#6645 adds, with Megatron-Core's default."""
    monkeypatch.setattr(_OfflineModelProvider, "gdn_kernel_backend", "fla", raising=False)


@pytest.mark.usefixtures("megatron_core_with_gdn_kernel_backend")
@pytest.mark.parametrize("recipe_fn", _GB300_CUDNN_GDN_RECIPES, ids=recipe_factory_id)
def test_qwen35_vl_gb300_runs_gdn_on_cudnn(recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    """The GB300 35B/397B benchmarks run GatedDeltaNet on Transformer Engine's cuDNN kernel.

    Asserted on the FINAL config: the FP8-CS and MXFP8 recipes switch precision after building the BF16 base,
    and the backend must survive that.
    """
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()

    assert config.model.gdn_kernel_backend == "transformer_engine"


@pytest.mark.usefixtures("megatron_core_with_gdn_kernel_backend")
@pytest.mark.parametrize("recipe_fn", _QWEN35_VL_PERF_RECIPES, ids=recipe_factory_id)
def test_qwen35_vl_cudnn_gdn_is_limited_to_selected_recipes(
    recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the GB300 35B/397B recipes and VRNVL72 35B/397B MXFP8 and 397B BF16 recipes leave FLA.

    On GB300, cuDNN GDN was measured with MXFP8; the BF16 and FP8-CS recipes inherit the shared builder's setting.
    VRNVL72 also keeps that backend for the 397B BF16 benchmark.

    122B, B200, B300 and GB200 were not measured, the remaining VRNVL72 BF16 and FP8-CS aliases reset to FLA, and
    H100 is SM90, outside cuDNN's fast GDN engine.
    """
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()

    expected = "transformer_engine" if recipe_fn in _GB300_CUDNN_GDN_RECIPES + _VRNVL72_CUDNN_GDN_RECIPES else "fla"
    assert config.model.gdn_kernel_backend == expected


@pytest.mark.parametrize(
    "recipe_fn",
    _GB300_CUDNN_GDN_RECIPES + _VRNVL72_CUDNN_GDN_RECIPES + _VRNVL72_FLA_ALIASES,
    ids=recipe_factory_id,
)
def test_qwen35_vl_gdn_kernel_backend_not_invented_on_older_core(
    recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the Megatron-Core field the recipes must not create it: it would be silently unused."""
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()

    assert not hasattr(config.model, "gdn_kernel_backend")


def test_select_gdn_kernel_backend_assigns_only_declared_fields() -> None:
    """The guard on a dataclass, as on a real provider: assign a declared field, never invent one."""

    @dataclasses.dataclass
    class WithField:
        gdn_kernel_backend: str = "fla"

    @dataclasses.dataclass
    class WithFactoryField:  # no class attribute, only an instance one
        gdn_kernel_backend: str = dataclasses.field(default_factory=lambda: "fla")

    @dataclasses.dataclass
    class WithoutField:
        pass

    for model in (WithField(), WithFactoryField()):
        cfg = SimpleNamespace(model=model)
        _select_gdn_kernel_backend(cfg, "transformer_engine")
        assert cfg.model.gdn_kernel_backend == "transformer_engine"

    without_field = SimpleNamespace(model=WithoutField())
    _select_gdn_kernel_backend(without_field, "transformer_engine")
    assert not hasattr(without_field.model, "gdn_kernel_backend")


def test_megatron_core_gdn_kernel_backend_contract() -> None:
    """Megatron-Core's ``TransformerConfig.gdn_kernel_backend`` accepts ``"transformer_engine"``.

    ``_select_gdn_kernel_backend`` relies on that field (NVIDIA/Megatron-LM#6645, re-land NVIDIA/Megatron-LM#7583),
    and its guard turns a missing field into a no-op, so an upstream rename would leave the recipes on FLA without
    any error. Fail when Megatron-Core ships Transformer Engine GDN support without the field, and pin the default
    that ``megatron_core_with_gdn_kernel_backend`` gives the offline provider.
    """
    from megatron.core.transformer.transformer_config import TransformerConfig

    if "gdn_kernel_backend" not in {field.name for field in dataclasses.fields(TransformerConfig)}:
        try:
            from megatron.core.extensions import transformer_engine as mcore_te
        except ImportError:
            mcore_te = None
        assert not (hasattr(mcore_te, "TEGatedDeltaNetAttention") or hasattr(mcore_te, "HAVE_TE_GDN")), (
            "Megatron-Core has Transformer Engine GDN but no TransformerConfig.gdn_kernel_backend; "
            "update _select_gdn_kernel_backend"
        )
        pytest.skip("Megatron-Core predates TransformerConfig.gdn_kernel_backend (NVIDIA/Megatron-LM#6645)")

    defaults = {field.name: field.default for field in dataclasses.fields(TransformerConfig)}
    assert defaults["gdn_kernel_backend"] == "fla", (
        "megatron_core_with_gdn_kernel_backend simulates the 'fla' default; update it, and pin 'fla' in the recipes "
        "that must keep FLA"
    )
    config = TransformerConfig(
        num_layers=1, hidden_size=128, num_attention_heads=2, gdn_kernel_backend="transformer_engine"
    )
    assert config.gdn_kernel_backend == "transformer_engine"


def test_qwen35_vl_perf_recipe_discovery_covers_the_cudnn_gdn_recipes() -> None:
    """The recipe matrix above must keep finding every recipe the cuDNN GDN tests reason about."""
    discovered = set(_QWEN35_VL_PERF_RECIPES)
    assert set(_GB300_CUDNN_GDN_RECIPES + _VRNVL72_CUDNN_GDN_RECIPES + _VRNVL72_FLA_ALIASES) <= discovered
    platforms = {factory.__module__.split(".")[-2] for factory in discovered}
    assert {"b200", "b300", "gb200", "gb300", "h100", "vrnvl72"} <= platforms
    assert any("122b" in factory.__name__ for factory in discovered)


# Benchmarks that restore a library recipe's execution policy keep that recipe's RoPE setting.
_LIBRARY_EXECUTION_POLICY_RECIPES = frozenset({"qwen35_vl_35b_a3b_pretrain_16gpu_h100_bf16_config"})


@pytest.mark.parametrize("recipe_fn", _QWEN35_VL_PERF_RECIPES, ids=recipe_factory_id)
def test_qwen35_vl_perf_recipes_fuse_rope(recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    """The benchmarks keep _benchmark_common's RoPE fusion: MRoPE and the vision 2D RoPE use the fused kernel."""
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()

    assert config.model.apply_rope_fusion is (recipe_fn.__name__ not in _LIBRARY_EXECUTION_POLICY_RECIPES)


# Benchmarks whose language-model graphs come from _enable_partial_cuda_graphs: the GB300 35B/397B recipes and the
# VRNVL72 recipes built on them. The MoK recipes (_MOK_RECIPES) keep one graph per position: pairing has not been
# validated with the megakernel.
_HYBRID_GRAPH_PAIR_RECIPES = (
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_bf16_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8cs_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_bf16_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8cs_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_bf16_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8cs_config,
    qwen35_vl_35b_a3b_pretrain_8gpu_vrnvl72_fp8mx_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_bf16_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8cs_config,
    qwen35_vl_397b_a17b_pretrain_64gpu_vrnvl72_fp8mx_config,
)


@pytest.fixture
def megatron_core_with_cuda_graph_pairs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the offline provider Megatron-Core's cuda_graph_pair_hybrid_layers field, with its default."""
    monkeypatch.setattr(_OfflineModelProvider, "cuda_graph_pair_hybrid_layers", False, raising=False)


@pytest.mark.usefixtures("megatron_core_with_cuda_graph_pairs")
@pytest.mark.parametrize("recipe_fn", _QWEN35_VL_PERF_RECIPES, ids=recipe_factory_id)
def test_qwen35_vl_perf_recipes_pair_hybrid_graphs(recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    """Benchmarks that graph attention per layer capture each Hybrid block once when Megatron-Core can pair them.

    Asserted on the FINAL config, as the precision variants rebuild on the BF16 bases. The other benchmarks either
    graph no attention or restore a library recipe's execution policy, and keep one graph per position.
    """
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()

    paired = recipe_fn in _HYBRID_GRAPH_PAIR_RECIPES
    assert config.model.cuda_graph_pair_hybrid_layers is paired
    if paired:
        assert config.model.cuda_graph_impl == "transformer_engine"
        assert set(cuda_graph_module_names(config.model)) == {"attn", "moe_router", "moe_preprocess"}


@pytest.mark.parametrize("recipe_fn", _HYBRID_GRAPH_PAIR_RECIPES + _MOK_RECIPES, ids=recipe_factory_id)
def test_qwen35_vl_hybrid_graph_pairs_not_invented_on_older_core(
    recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the Megatron-Core field the recipes must not create it: it would be silently unused."""
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()

    assert not hasattr(config.model, "cuda_graph_pair_hybrid_layers")


def test_qwen35_vl_perf_recipe_discovery_covers_the_graph_pair_recipes() -> None:
    """The recipe matrix must keep finding every recipe the graph-pairing tests reason about."""
    assert set(_HYBRID_GRAPH_PAIR_RECIPES) <= set(_QWEN35_VL_PERF_RECIPES)
    assert set(_MOK_RECIPES) <= set(_QWEN35_VL_PERF_RECIPES)
    assert not set(_HYBRID_GRAPH_PAIR_RECIPES) & set(_MOK_RECIPES)


# MoE shapes of the Qwen3.5-VL checkpoints (Hugging Face text config: num_experts, num_experts_per_tok, hidden_size,
# moe_intermediate_size). The offline provider does not carry them.
_QWEN35_VL_MOE_SHAPES = {
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_config: (256, 8, 2048, 512),
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8mx_config: (512, 10, 4096, 1024),
}
# Options of mok.functional.MoKConfig in the supported MoK builds; Megatron-Core passes the dict to it as keywords.
_MOK_CONFIG_OPTIONS = frozenset(
    {
        "all_gather_top_experts_chunk_bytes",
        "bwd_num_comm_sms",
        "fwd_num_comm_sms",
        "macrobatch_size",
        "minibatch_size",
        "schedule_capacity_multiplier",
    }
)
# MoK pads each local expert's routed rows to a multiple of this.
_MOK_EXPERT_ROW_ALIGNMENT = 256


# MoKConfig options each MoK recipe passes (the recipes explain each value).
_MOK_BACKEND_CONFIGS = {
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_config: {
        "schedule_capacity_multiplier": 1.25,
        "macrobatch_size": 163840,
        "minibatch_size": 8192,
        "fwd_num_comm_sms": 36,
        "bwd_num_comm_sms": 36,
    },
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8mx_config: {
        "schedule_capacity_multiplier": 0.125,
        "macrobatch_size": 49152,
        "minibatch_size": 4096,
        "fwd_num_comm_sms": 40,
        "bwd_num_comm_sms": 36,
    },
}
# Whether the recipe's schedule holds any routing at its EP size, not only forced load balancing.
_MOK_TRAP_PROOF = {
    qwen35_vl_35b_a3b_pretrain_8gpu_gb300_fp8mx_config: True,
    qwen35_vl_397b_a17b_pretrain_64gpu_gb300_fp8mx_config: False,
}


@pytest.mark.parametrize("recipe_fn", _MOK_RECIPES, ids=recipe_factory_id)
def test_qwen35_vl_gb300_fp8mx_runs_moe_on_mok(recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    """The GB300 MXFP8 benchmarks run the MoE layers on MoK, with the settings MoK requires.

    Megatron-Core checks most of these only when it finalizes the config or builds the model, which these offline
    tests never do, so assert them on the FINAL recipe.
    """
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()
    model = config.model

    assert model.moe_megakernel_backend == "mok"
    assert model.moe_megakernel_backend_config == _MOK_BACKEND_CONFIGS[recipe_fn]
    assert set(model.moe_megakernel_backend_config) <= _MOK_CONFIG_OPTIONS

    # MoK replaces the CuTe DSL grouped MLP and rejects its op fuser and GLU-interleaved FC1 weights.
    assert model.use_transformer_engine_op_fuser is False
    assert getattr(model, "moe_mlp_glu_interleave_size", None) is None
    assert getattr(model, "moe_shared_expert_glu_interleave_size", None) is None
    assert not getattr(model, "use_grouped_gemm_for_shared_expert", False)
    assert "NVTE_CUTEDSL_FUSED_GROUPED_MLP" not in config.env_vars

    # Single grouped expert weights take effect only with Transformer Engine's env gate.
    assert model.moe_use_grouped_tensor is True
    assert model.moe_single_grouped_weight is True
    assert config.env_vars["NVTE_GROUPED_LINEAR_SINGLE_PARAM"] == 1

    # MXFP8 with FP8 parameters; single grouped MXFP8 weights also need the reused gradient buffer.
    assert config.mixed_precision.fp8 == "e4m3"
    assert config.mixed_precision.fp8_recipe == "mxfp8"
    assert config.mixed_precision.fp8_param_gather is True
    assert config.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag is True

    assert model.tensor_model_parallel_size == 1
    assert model.expert_tensor_parallel_size == 1
    assert model.pipeline_model_parallel_size == 1
    assert model.expert_model_parallel_size in {1, 4, 8, 16, 32, 64}

    # The MoE layers route no padding token: the padded mock batches carry a padding mask, as real-data runs do.
    assert config.dataset.return_padding_mask is True
    assert config.dataset.pad_to_max_length is True
    assert config.dataset.enable_in_batch_packing is False

    # The whole MoE layer (router and MoK) in one TE graph per layer. Megatron-Core captures it with the padding
    # mask that reaches the layer in the eager warm-up steps (forced load balancing is exempt from that requirement).
    assert model.cuda_graph_impl == "transformer_engine"
    assert set(cuda_graph_module_names(model)) == {"attn", "moe"}
    assert model.use_te_rng_tracker is True
    assert config.rng.te_rng_tracker is True
    assert model.moe_router_force_load_balancing is True

    # Overlaps and recomputation that MoK does not support.
    assert not getattr(model, "overlap_dispatch_backward_with_experts_wgrad", False)
    assert not getattr(model, "moe_shared_expert_overlap", False)
    assert not config.comm_overlap.overlap_moe_expert_parallel_comm
    assert not config.comm_overlap.delay_wgrad_compute
    assert not {"moe", "shared_experts"} & set(model.recompute_modules or [])


@pytest.mark.parametrize("recipe_fn", _MOK_RECIPES, ids=recipe_factory_id)
def test_qwen35_vl_mok_backend_config_fits_the_benchmark_routing(
    recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MoK's schedule and buffers hold every routed row of the benchmark's mock data under forced load balancing.

    The recipes mask the padding positions, so a rank routes far fewer rows; the bounds here hold even with every
    position routed (mask off). A rank then receives on average tokens x top-k rows per MoE layer, plus up to 255
    rows of padding per local expert. MoK traps on the device when a
    rank receives more rows than its schedule capacity, tokens x top-k x max(2, ceil(EP x multiplier)), and replays
    the backward once per extra macrobatch. Change the MoK options together with the batch, sequence or EP size.
    """
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()
    model = config.model
    options = model.moe_megakernel_backend_config
    num_experts, topk, hidden_size, ffn_hidden_size = _QWEN35_VL_MOE_SHAPES[recipe_fn]
    ep = model.expert_model_parallel_size
    local_tokens = config.dataset.seq_length * config.train.micro_batch_size // model.context_parallel_size

    # MoK's shape rules.
    assert local_tokens >= 512 and local_tokens % 256 == 0
    assert hidden_size % 256 == 0 and ffn_hidden_size % 256 == 0
    assert num_experts % ep == 0
    # MoKConfig's own rules, which MoK checks only on the first MoE forward.
    assert options["minibatch_size"] % 256 == 0
    assert options["macrobatch_size"] % options["minibatch_size"] == 0
    for name in ("fwd_num_comm_sms", "bwd_num_comm_sms"):
        assert options[name] > 0 and options[name] % 2 == 0

    mean_rows = local_tokens * topk
    max_rows = mean_rows + (num_experts // ep) * (_MOK_EXPERT_ROW_ALIGNMENT - 1)
    capacity_factor = max(2, math.ceil(ep * options["schedule_capacity_multiplier"]))

    # One macrobatch holds a rank's rows, so the backward runs in one pass.
    assert options["macrobatch_size"] >= max_rows
    # The schedule holds at least three times the most a rank receives under forced load balancing.
    assert mean_rows * capacity_factor >= 3 * max_rows
    # A trap-proof schedule also holds every route of the EP group on one rank, so any routing fits.
    assert (mean_rows * capacity_factor >= ep * mean_rows + max_rows - mean_rows) is _MOK_TRAP_PROOF[recipe_fn]


@pytest.mark.parametrize("recipe_fn", _QWEN35_VL_PERF_RECIPES, ids=recipe_factory_id)
def test_qwen35_vl_mok_is_limited_to_the_gb300_mxfp8_recipes(
    recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the GB300 MXFP8 35B/397B benchmarks run MoK; every other recipe, VRNVL72 included, keeps its dispatcher.

    The padding mask that the MoK recipes request from their mock data is limited to them as well.
    """
    patch_recipe_construction_dependencies(monkeypatch)

    config = recipe_fn()
    model = config.model

    if recipe_fn in _MOK_RECIPES:
        assert model.moe_megakernel_backend == "mok"
        assert config.dataset.return_padding_mask is True
    else:
        assert getattr(model, "moe_megakernel_backend", None) is None
        assert getattr(model, "moe_megakernel_backend_config", None) is None
        assert getattr(config.dataset, "return_padding_mask", False) is False


def test_megatron_core_mok_contract() -> None:
    """Megatron-Core's TransformerConfig has the MoK fields and the ``moe`` graph module that the recipes set.

    ``_enable_mok_megakernel`` assigns them without a guard: a Megatron-Core without them must fail here, not leave
    the benchmarks on the native path.
    """
    from megatron.core.transformer.enums import CudaGraphModule
    from megatron.core.transformer.transformer_config import TransformerConfig

    fields = {field.name for field in dataclasses.fields(TransformerConfig)}
    assert {
        "moe_megakernel_backend",
        "moe_megakernel_backend_config",
        "moe_single_grouped_weight",
        "moe_use_grouped_tensor",
    } <= fields
    assert "moe" in CudaGraphModule.__members__


@pytest.mark.parametrize("recipe_fn", _MOK_RECIPES, ids=recipe_factory_id)
def test_mok_accepts_the_recipe_backend_config(recipe_fn: Callable, monkeypatch: pytest.MonkeyPatch) -> None:
    """The installed MoK accepts every option the recipe passes; Megatron-Core otherwise raises at model build."""
    try:
        from mok.functional import MoKConfig
    except (ImportError, OSError, RuntimeError) as exc:
        pytest.skip(f"mok is not importable here: {exc}")
    patch_recipe_construction_dependencies(monkeypatch)

    options = recipe_fn().model.moe_megakernel_backend_config

    # MoKConfig is a dataclass: an option it does not know raises TypeError here, as in Megatron-Core's backend.
    MoKConfig(**options)


def test_installed_mok_has_the_shared_expert_gate() -> None:
    """The installed MoK takes Qwen3.5's shared-expert output gate, which Megatron-Core passes into the kernel.

    MoK builds before QiZhangNV/mixture-of-kittens 7a8cfb7 accept the same MoKConfig options but have no gate, so
    every Qwen3.5 MoK recipe raises a TypeError at its first MoE forward. This fails in an image that ships such a
    build (see ``MOK_COMMIT`` in ``docker/Dockerfile.ci``).
    """
    try:
        from mok.functional import forward
    except (ImportError, OSError, RuntimeError) as exc:
        pytest.skip(f"mok is not importable here: {exc}")

    assert "shared_output_gate_weight" in inspect.signature(forward).parameters, (
        "Qwen3.5 needs a MoK with the in-kernel shared-expert output gate "
        "(QiZhangNV/mixture-of-kittens 7a8cfb7 or later)"
    )
