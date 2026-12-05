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

"""Offline tests for the Nemotron 3.5 Super VL 64-GPU GB300 MXFP8 benchmark recipe.

The benchmark is the library recipe of the same name on text-only mock rows, for 50 steps and without checkpoints.
These tests pin that difference: a change to the library recipe reaches the benchmark without an edit here, and a
new benchmark-only setting has to be added to this file on purpose.
"""

import dataclasses
import importlib
import inspect

import pytest

from megatron.bridge.models.nemotron_omni.nemotron_omni_config import NemotronOmniModelConfig
from megatron.bridge.perf_recipes.environment import COMMON_PERF_ENV_VARS, HYBRID_EP_ENV_NAMES
from megatron.bridge.training.config import ConfigContainer, MockGPTDatasetConfig
from tests.unit_tests.recipes.recipe_test_utils import patch_recipe_construction_dependencies


pytestmark = pytest.mark.unit

# Import at collection time: the offline-construction fixture patches ``AutoBridge`` in every recipe module that is
# already loaded, so a lazy import inside a test would escape the patch.
_BENCHMARK_PACKAGE = importlib.import_module("megatron.bridge.perf_recipes.nemotronh_multimodal")
_BENCHMARK_MODULE = importlib.import_module(
    "megatron.bridge.perf_recipes.nemotronh_multimodal.gb300.nemotron_35_super_vl"
)
_LIBRARY_MODULE = importlib.import_module("megatron.bridge.recipes.nemotronh_multimodal.gb300.nemotron_35_super_vl")

_RECIPE_NAME = "nemotron_35_super_vl_pretrain_64gpu_gb300_fp8mx_config"
_BENCHMARK = getattr(_BENCHMARK_MODULE, _RECIPE_NAME)
_LIBRARY = getattr(_LIBRARY_MODULE, _RECIPE_NAME)

# The settings the benchmark may set differently from the library recipe, by config section. The dataset is replaced
# as a whole. A field listed here that the library recipe already sets to the benchmark's value is not a difference.
_BENCHMARK_ONLY_FIELDS = {
    "model": {"image_token_index"},
    "tokenizer": {"use_tokenizer_vocab_size"},
    "train": {"train_iters"},
    "scheduler": {"lr_decay_iters"},
    "checkpoint": {"save", "load", "async_save"},
}


@pytest.fixture(autouse=True)
def _keep_recipe_construction_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_recipe_construction_dependencies(monkeypatch)


def _changed_attributes(base: object, cfg: object) -> set[str]:
    """Return the attribute names whose value differs, counting an attribute only one side has."""
    return {
        name for name in vars(base).keys() | vars(cfg).keys() if getattr(base, name, None) != getattr(cfg, name, None)
    }


def test_benchmark_is_its_own_factory_in_the_benchmark_package() -> None:
    assert _BENCHMARK is not _LIBRARY
    assert _BENCHMARK.__module__ == _BENCHMARK_MODULE.__name__
    assert inspect.signature(_BENCHMARK).parameters == {}
    assert getattr(_BENCHMARK_PACKAGE, _RECIPE_NAME) is _BENCHMARK


def test_benchmark_is_the_library_recipe_plus_mock_data_and_run_control() -> None:
    cfg = _BENCHMARK()
    base = _LIBRARY()

    for section, allowed in _BENCHMARK_ONLY_FIELDS.items():
        assert _changed_attributes(getattr(base, section), getattr(cfg, section)) <= allowed, section
    # Everything else, including the precision and the process environment, is the library recipe's.
    owned = {*_BENCHMARK_ONLY_FIELDS, "dataset"}
    for section in (field.name for field in dataclasses.fields(ConfigContainer) if field.name not in owned):
        assert getattr(cfg, section) == getattr(base, section), section


def test_benchmark_keeps_the_execution_settings_that_benchmark_common_would_change() -> None:
    cfg = _BENCHMARK()

    assert cfg.model.moe_flex_dispatcher_backend == "ncclep"
    assert cfg.model.moe_router_force_load_balancing is False
    assert cfg.model.use_transformer_engine_op_fuser is True
    assert cfg.mixed_precision.grad_reduce_in_fp32 is True
    assert cfg.ddp.grad_reduce_in_fp32 is True


def test_benchmark_reads_text_only_mock_rows() -> None:
    cfg = _BENCHMARK()

    assert isinstance(cfg.dataset, MockGPTDatasetConfig)
    assert cfg.dataset.seq_length == cfg.model.seq_length == 8192
    assert cfg.tokenizer.tokenizer_type == "NullTokenizer"
    assert cfg.tokenizer.use_tokenizer_vocab_size is False
    # Mock token ids, the end-of-document id included, stay below the tokenizer's vocabulary size, so no row
    # contains the image placeholder and no row is treated as carrying an image.
    assert cfg.model.image_token_index == 131000
    assert cfg.tokenizer.vocab_size <= cfg.model.image_token_index


def test_image_token_override_is_declared_by_the_real_model_config() -> None:
    """The offline model config accepts any attribute, so check the name against the real dataclass."""
    assert "image_token_index" in {field.name for field in dataclasses.fields(NemotronOmniModelConfig)}


def test_benchmark_runs_fifty_steps_without_checkpoints() -> None:
    cfg = _BENCHMARK()

    assert cfg.train.train_iters == 50
    assert cfg.scheduler.lr_decay_iters == 50
    # Megatron-Core's scheduler requires the warmup to end before the decay does.
    assert cfg.scheduler.lr_warmup_iters < cfg.scheduler.lr_decay_iters
    assert cfg.checkpoint.save is None
    assert cfg.checkpoint.load is None
    assert cfg.checkpoint.async_save is False


def test_benchmark_environment_is_the_library_environment() -> None:
    cfg = _BENCHMARK()
    base = _LIBRARY()

    # The benchmark has to restate its environment inline (test_perf_recipe_environment.py); a library change that
    # the benchmark does not repeat fails here.
    assert cfg.env_vars == base.env_vars
    assert COMMON_PERF_ENV_VARS.items() <= cfg.env_vars.items()
    assert cfg.env_vars.keys().isdisjoint(HYBRID_EP_ENV_NAMES)


def test_each_call_returns_an_independent_environment() -> None:
    first, second = _BENCHMARK(), _BENCHMARK()

    first.env_vars["SENTINEL"] = 1

    assert first.env_vars is not second.env_vars
    assert "SENTINEL" not in second.env_vars
