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

"""Contract tests for the deterministic DeepSeek-V4-Flash GB200 recipes."""

import dataclasses
import importlib.util
import sys
from pathlib import Path

import pytest

import megatron.bridge.recipes as recipes
from megatron.bridge.models.deepseek.deepseek_v4_data import FixedTHDMockDatasetConfig
from megatron.bridge.recipes.deepseek.gb200 import deepseek_v4 as gb200_deepseek_v4
from megatron.bridge.recipes.utils.environment_utils import COMMON_RECIPE_ENV_VARS, DETERMINISM_ENV_VARS
from tests.unit_tests.recipes.recipe_test_utils import DeepSeekV4BuilderOnlyBridge, patch_recipe_module_global


pytestmark = pytest.mark.unit

_BF16_DET = "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config"

# (base recipe, deterministic recipe)
_RECIPE_PAIRS = [
    ("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config", _BF16_DET),
    (
        "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_config",
        "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_deterministic_config",
    ),
    (
        "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_config",
        "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_deterministic_config",
    ),
    (
        "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config",
        "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_deterministic_config",
    ),
]

# Variants of the BF16 PP=8 deterministic recipe: (recipe, model fields that differ from it).
_TOPOLOGY_VARIANTS = [
    ("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_ep4_deterministic_config", {"expert_model_parallel_size": 4}),
    (
        "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_vpp_deterministic_config",
        {
            "pipeline_model_parallel_size": 4,
            "virtual_pipeline_model_parallel_size": 4,
            "expert_model_parallel_size": 16,
        },
    ),
    (
        "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_packed_cp_deterministic_config",
        {
            "pipeline_model_parallel_size": 4,
            "context_parallel_size": 2,
            "attention_cp_layout": "contiguous",
            "linear_cp_layout": "contiguous",
            "calculate_per_token_loss": True,
        },
    ),
]

# Fields that follow from the pipeline topology rather than being set by the variant itself.
_TOPOLOGY_DERIVED_FIELDS = {"hybrid_layer_pattern", "pipeline_model_parallel_layout"}

_DETERMINISTIC_RECIPES = [det for _, det in _RECIPE_PAIRS] + [name for name, _ in _TOPOLOGY_VARIANTS]

# The only model fields the deterministic recipes may change relative to their base recipe.
_DETERMINISM_MODEL_FIELDS = {
    "deterministic_mode",
    "cross_entropy_loss_fusion",
    "moe_router_aux_loss_fusion",
    "use_fused_mhc",
    "mhc_norm_eps_inside_sqrt",
    "mhc_fused_backend",
}


def _build(name: str, monkeypatch: pytest.MonkeyPatch, *, fused_mhc_supported: bool = True):
    recipe = getattr(gb200_deepseek_v4, name)
    patch_recipe_module_global(monkeypatch, recipe, "AutoBridge", DeepSeekV4BuilderOnlyBridge)
    patch_recipe_module_global(
        monkeypatch, recipe, "deepseek_v4_supports_blackwell_fused_kernels", lambda: fused_mhc_supported
    )
    return recipe()


def _changed_model_fields(base, other) -> set[str]:
    # The model config keeps its Transformer settings in a nested ``transformer`` dataclass, so compare
    # those field by field and the remaining model-level fields separately.
    outer = {
        name
        for name, value in vars(base.model).items()
        if name != "transformer" and vars(other.model).get(name) != value
    }
    nested = {
        field.name
        for field in dataclasses.fields(base.model.transformer)
        if getattr(base.model.transformer, field.name) != getattr(other.model.transformer, field.name)
    }
    return outer | nested


def _assert_cutile_mhc(cfg) -> None:
    assert cfg.model.use_fused_mhc is True
    assert cfg.model.mhc_norm_eps_inside_sqrt is False
    assert cfg.model.mhc_fused_backend == "cutile"


@pytest.mark.parametrize(("base_name", "det_name"), _RECIPE_PAIRS)
def test_deterministic_recipe_is_base_plus_determinism_overrides(
    base_name: str, det_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _build(base_name, monkeypatch)
    cfg = _build(det_name, monkeypatch)

    assert cfg.model.deterministic_mode is True
    assert cfg.model.cross_entropy_loss_fusion is False
    assert cfg.model.moe_router_aux_loss_fusion is False
    assert cfg.comm_overlap.tp_comm_overlap is False
    _assert_cutile_mhc(cfg)

    # Determinism-relevant base settings the recipes keep on purpose.
    for field in (
        "moe_router_fusion",
        "moe_permute_fusion",
        "moe_grouped_gemm",
        "moe_token_dispatcher_type",
        "moe_flex_dispatcher_backend",
        "dsa_kernel_backend",
        "dsa_indexer_loss_coeff",
        "dsa_indexer_use_sparse_loss",
        "cuda_graph_impl",
        "context_parallel_size",
        "pipeline_model_parallel_size",
        "virtual_pipeline_model_parallel_size",
        "expert_model_parallel_size",
    ):
        assert getattr(cfg.model, field) == getattr(base.model, field), field
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.dsa_kernel_backend == "cudnn"

    # Every other model field is the base recipe's. Fields that differ between two builds of the base
    # (objects without value equality) are left out.
    unstable = _changed_model_fields(base, _build(base_name, monkeypatch))
    changed = _changed_model_fields(base, cfg) - unstable
    assert {"deterministic_mode", "cross_entropy_loss_fusion"} <= changed
    assert changed <= _DETERMINISM_MODEL_FIELDS
    assert cfg.train.global_batch_size == base.train.global_batch_size
    assert cfg.train.micro_batch_size == base.train.micro_batch_size
    assert type(cfg.dataset) is type(base.dataset)
    assert cfg.mixed_precision == base.mixed_precision

    # The base recipe's environment, with the determinism values taking precedence.
    base_env = {k: v for k, v in base.env_vars.items() if k != "NVTE_ALLOW_NONDETERMINISTIC_ALGO"}
    assert cfg.env_vars == {**base_env, **DETERMINISM_ENV_VARS}
    assert COMMON_RECIPE_ENV_VARS.items() <= cfg.env_vars.items()
    assert cfg.env_vars["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] == "0"


@pytest.mark.parametrize(("base_name", "det_name"), _RECIPE_PAIRS)
def test_deterministic_recipe_param_gather_overlap(
    base_name: str, det_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _build(det_name, monkeypatch)
    # Before MCore #7337 mHC reads its projection weight without waiting for an overlapped parameter
    # all-gather. Only the MXFP8 library recipe, which requires a newer MCore, keeps the overlap.
    overlap = det_name == "deepseek_v4_flash_pretrain_64gpu_gb200_fp8mx_library_deterministic_config"
    assert cfg.ddp.overlap_param_gather is overlap
    assert cfg.optimizer.overlap_param_gather is overlap
    assert cfg.comm_overlap.overlap_param_gather in (overlap, None)


# Megatron-LM #10418 adds OptimizerConfig.deterministic_mode; #10429 adds the DDP config field.
_DETERMINISTIC_MODE_SUB_CONFIGS = ["optimizer", "ddp"]


@pytest.mark.parametrize("sub_config", _DETERMINISTIC_MODE_SUB_CONFIGS)
@pytest.mark.parametrize("det_name", _DETERMINISTIC_RECIPES)
def test_deterministic_recipe_sets_sub_config_deterministic_mode_if_supported(
    det_name: str, sub_config: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = getattr(_build(det_name, monkeypatch), sub_config)
    if any(field.name == "deterministic_mode" for field in dataclasses.fields(config)):
        assert config.deterministic_mode is True
    else:
        # The installed Megatron-Core predates the Megatron-LM PR that adds the field: no attribute is added.
        assert not hasattr(config, "deterministic_mode")


@pytest.mark.parametrize("sub_config", _DETERMINISTIC_MODE_SUB_CONFIGS)
def test_determinism_overrides_set_sub_config_deterministic_mode(
    sub_config: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Stand in for a Megatron-Core that has the field by adding it to the config class.
    cfg = _build("deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config", monkeypatch)
    config = getattr(cfg, sub_config)
    with_field = dataclasses.make_dataclass(
        f"{type(config).__name__}WithDeterministicMode",
        [("deterministic_mode", bool, dataclasses.field(default=False))],
        bases=(type(config),),
    )
    setattr(
        cfg,
        sub_config,
        with_field(**{field.name: getattr(config, field.name) for field in dataclasses.fields(config) if field.init}),
    )
    assert getattr(cfg, sub_config).deterministic_mode is False

    gb200_deepseek_v4._apply_deepseek_v4_determinism_overrides(cfg)

    assert getattr(cfg, sub_config).deterministic_mode is True


@pytest.mark.parametrize(("det_name", "expected"), _TOPOLOGY_VARIANTS)
def test_deterministic_topology_variant_only_changes_topology(
    det_name: str, expected: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    ref = _build(_BF16_DET, monkeypatch)
    cfg = _build(det_name, monkeypatch)

    for field, value in expected.items():
        assert getattr(cfg.model, field) == value, field
    unstable = _changed_model_fields(ref, _build(_BF16_DET, monkeypatch))
    changed = _changed_model_fields(ref, cfg) - unstable
    assert changed <= set(expected) | _TOPOLOGY_DERIVED_FIELDS
    assert cfg.env_vars == ref.env_vars
    assert cfg.ddp.overlap_param_gather is False
    _assert_cutile_mhc(cfg)

    if cfg.model.context_parallel_size > 1:
        # Per-token loss normalization; Megatron-Core requires it without in-collective averaging.
        assert cfg.ddp.average_in_collective is False
        assert isinstance(cfg.dataset, FixedTHDMockDatasetConfig)
        assert cfg.dataset.seq_length == cfg.model.seq_length
        assert cfg.dataset.vocab_size == cfg.model.vocab_size
    else:
        assert cfg.ddp.average_in_collective == ref.ddp.average_in_collective
        assert type(cfg.dataset) is type(ref.dataset)


@pytest.mark.parametrize("det_name", _DETERMINISTIC_RECIPES)
@pytest.mark.parametrize("fused_mhc_supported", [True, False])
def test_deterministic_recipe_pins_mhc_regardless_of_build_host(
    det_name: str, fused_mhc_supported: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _build(det_name, monkeypatch, fused_mhc_supported=fused_mhc_supported)
    ref = _build(det_name, monkeypatch, fused_mhc_supported=not fused_mhc_supported)

    assert cfg.model.use_fused_mhc is ref.model.use_fused_mhc
    assert cfg.model.mhc_norm_eps_inside_sqrt is ref.model.mhc_norm_eps_inside_sqrt
    assert cfg.model.mhc_fused_backend == ref.model.mhc_fused_backend
    cfg.model.validate()
    # Fused mHC rejects mhc_norm_eps_inside_sqrt, and an explicit backend requires fused mHC; only
    # finalize() checks both. The cuDNN DSA kernels need a Blackwell device at finalize(); the mHC
    # checks do not. The MXFP8 recipes pad router outputs for FP8, which needs the FP8 setting that the
    # mixed-precision config copies onto the model only at launch.
    cfg.model.dsa_kernel_backend = "none"
    cfg.model.moe_router_padding_for_fp8 = False
    cfg.model.finalize()


@pytest.mark.parametrize("det_name", _DETERMINISTIC_RECIPES)
def test_deterministic_recipe_is_exported(det_name: str) -> None:
    recipe = getattr(gb200_deepseek_v4, det_name)
    assert getattr(recipes, det_name) is recipe
    assert getattr(recipes.deepseek, det_name) is recipe


def test_packed_cp_recipe_uses_dsv4_step(monkeypatch: pytest.MonkeyPatch) -> None:
    path = Path(__file__).resolve().parents[3] / "scripts" / "training" / "recipe_metadata.py"
    spec = importlib.util.spec_from_file_location("dsv4_det_recipe_metadata", path)
    metadata = importlib.util.module_from_spec(spec)
    # The module's dataclasses resolve their string annotations through sys.modules[cls.__module__].
    monkeypatch.setitem(sys.modules, spec.name, metadata)
    spec.loader.exec_module(metadata)

    assert (
        metadata.RECIPE_FORWARD_STEPS["deepseek_v4_flash_pretrain_64gpu_gb200_bf16_packed_cp_deterministic_config"]
        == "dsv4_step"
    )
