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

import pytest

import megatron.bridge.recipes as recipes
from megatron.bridge.recipes.deepseek.gb200 import deepseek_v4 as gb200_deepseek_v4
from megatron.bridge.recipes.utils.environment_utils import COMMON_RECIPE_ENV_VARS, DETERMINISM_ENV_VARS
from tests.unit_tests.recipes.recipe_test_utils import DeepSeekV4BuilderOnlyBridge, patch_recipe_module_global


pytestmark = pytest.mark.unit

# (base recipe, deterministic recipe)
_RECIPE_PAIRS = [
    (
        "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_config",
        "deepseek_v4_flash_pretrain_64gpu_gb200_bf16_deterministic_config",
    ),
    (
        "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_config",
        "deepseek_v4_flash_proxy_pretrain_8gpu_gb200_bf16_deterministic_config",
    ),
]
_DETERMINISTIC_RECIPES = [det for _, det in _RECIPE_PAIRS]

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
    assert cfg.model.use_fused_mhc is True
    assert cfg.model.mhc_norm_eps_inside_sqrt is False
    assert cfg.model.mhc_fused_backend == "triton"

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
    ):
        assert getattr(cfg.model, field) == getattr(base.model, field), field
    assert cfg.model.context_parallel_size == 1
    assert cfg.model.dsa_kernel_backend == "cudnn"
    assert cfg.model.dsa_indexer_use_sparse_loss is True

    # Every other model field is the base recipe's. Fields that differ between two builds of the base
    # (objects without value equality) are left out.
    unstable = _changed_model_fields(base, _build(base_name, monkeypatch))
    changed = _changed_model_fields(base, cfg) - unstable
    assert {"deterministic_mode", "cross_entropy_loss_fusion", "mhc_fused_backend"} <= changed
    assert changed <= _DETERMINISM_MODEL_FIELDS
    assert cfg.train.global_batch_size == base.train.global_batch_size
    assert cfg.train.micro_batch_size == base.train.micro_batch_size

    # The base recipe's environment, with the determinism values taking precedence.
    base_env = {k: v for k, v in base.env_vars.items() if k != "NVTE_ALLOW_NONDETERMINISTIC_ALGO"}
    assert cfg.env_vars == {**base_env, **DETERMINISM_ENV_VARS}
    assert COMMON_RECIPE_ENV_VARS.items() <= cfg.env_vars.items()
    assert cfg.env_vars["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] == "0"


@pytest.mark.parametrize("det_name", _DETERMINISTIC_RECIPES)
@pytest.mark.parametrize("fused_mhc_supported", [True, False])
def test_deterministic_recipe_pins_fused_mhc_regardless_of_build_host(
    det_name: str, fused_mhc_supported: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _build(det_name, monkeypatch, fused_mhc_supported=fused_mhc_supported)

    assert cfg.model.use_fused_mhc is True
    assert cfg.model.mhc_norm_eps_inside_sqrt is False
    assert cfg.model.mhc_fused_backend == "triton"
    cfg.model.validate()
    # Fused mHC rejects mhc_norm_eps_inside_sqrt, and an explicit backend requires fused mHC; only
    # finalize() checks both. The cuDNN DSA kernels need a Blackwell device at finalize(); the mHC
    # checks do not.
    cfg.model.dsa_kernel_backend = "none"
    cfg.model.finalize()


@pytest.mark.parametrize("det_name", _DETERMINISTIC_RECIPES)
def test_deterministic_recipe_is_exported(det_name: str) -> None:
    recipe = getattr(gb200_deepseek_v4, det_name)
    assert getattr(recipes, det_name) is recipe
    assert getattr(recipes.deepseek, det_name) is recipe
