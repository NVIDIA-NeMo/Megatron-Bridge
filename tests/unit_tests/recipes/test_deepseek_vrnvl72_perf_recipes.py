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

"""Tests for DeepSeek V3 VRNVL72 performance recipe topology."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from scripts.common.benchmark_parallelism import data_parallel_size, topology_from_config


pytestmark = pytest.mark.unit


def _load_vrnvl72_recipe_module(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    common = ModuleType("megatron.bridge.perf_recipes.deepseek.common")
    common.ConfigContainer = SimpleNamespace
    common._benchmark_common = lambda _cfg: None
    common._deepseek_v3_common = lambda _cfg: None
    common._enable_deepseek_full_iteration = lambda _cfg: None
    common._perf_precision = lambda _precision: SimpleNamespace()
    common.deepseek_v3_pretrain_config = lambda: SimpleNamespace(
        model=SimpleNamespace(expert_tensor_parallel_size=1),
        train=SimpleNamespace(),
        ddp=SimpleNamespace(),
        comm_overlap=SimpleNamespace(),
    )
    common.set_deepseek_v3_pipeline_model_parallel_layout = lambda _model: None
    monkeypatch.setitem(sys.modules, common.__name__, common)

    gb300 = ModuleType("megatron.bridge.perf_recipes.deepseek.gb300.deepseek_v3")
    for precision in ("bf16", "fp8cs", "fp8mx", "nvfp4"):
        setattr(gb300, f"deepseek_v3_pretrain_256gpu_gb300_{precision}_config", lambda: SimpleNamespace())
        # HybridEP base builders shared with the VRNVL72 aliases (the GB300 configs add NCCL EP on top).
        setattr(gb300, f"_build_deepseek_v3_gb300_{precision}", lambda: SimpleNamespace())
    monkeypatch.setitem(sys.modules, gb300.__name__, gb300)

    environment = ModuleType("megatron.bridge.perf_recipes.environment")
    environment.COMMON_PERF_ENV_VARS = {}
    monkeypatch.setitem(sys.modules, environment.__name__, environment)

    path = Path(__file__).resolve().parents[3] / "src/megatron/bridge/perf_recipes/deepseek/vrnvl72/deepseek_v3.py"
    spec = importlib.util.spec_from_file_location("_deepseek_vrnvl72_recipe_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("recipe_factory_name", "pipeline_parallel", "virtual_pipeline_parallel", "expert_parallel", "data_parallel"),
    (
        ("deepseek_v3_pretrain_128gpu_vrnvl72_bf16_config", 2, 8, 64, 64),
        ("deepseek_v3_pretrain_128gpu_vrnvl72_fp8cs_config", 2, 8, 64, 64),
        ("deepseek_v3_pretrain_128gpu_vrnvl72_fp8mx_config", 2, 8, 64, 64),
        # NVFP4 runs the PP=4 x VP=4, EP=32 topology that the benchmark launcher selects for 128 GPUs.
        ("deepseek_v3_pretrain_128gpu_vrnvl72_nvfp4_config", 4, 4, 32, 32),
    ),
)
def test_deepseek_v3_128gpu_vrnvl72_topology_is_valid(
    recipe_factory_name: str,
    pipeline_parallel: int,
    virtual_pipeline_parallel: int,
    expert_parallel: int,
    data_parallel: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = _load_vrnvl72_recipe_module(monkeypatch)
    recipe_factory = getattr(module, recipe_factory_name)
    cfg = recipe_factory()

    assert cfg.model.pipeline_model_parallel_size == pipeline_parallel
    assert cfg.model.virtual_pipeline_model_parallel_size == virtual_pipeline_parallel
    assert cfg.model.pipeline_model_parallel_size * cfg.model.virtual_pipeline_model_parallel_size == 16
    assert cfg.model.expert_model_parallel_size == expert_parallel
    assert data_parallel_size(num_gpus=128, topology=topology_from_config(cfg.model)) == data_parallel


def test_deepseek_v3_128gpu_vrnvl72_nvfp4_uses_gb300_execution_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 128-GPU NVFP4 recipe runs the full-iteration graph path of the GB300 NVFP4 recipe."""
    module = _load_vrnvl72_recipe_module(monkeypatch)
    cfg = module.deepseek_v3_pretrain_128gpu_vrnvl72_nvfp4_config()

    # Full-iteration capture replaces the partial Transformer Engine graph; only the MLA up projections recompute.
    assert cfg.model.recompute_modules == ["mla_up_proj"]
    assert getattr(cfg.model, "cuda_graph_impl", None) != "transformer_engine"
    assert not hasattr(cfg.model, "cuda_graph_scope")

    assert cfg.mixed_precision.fp8_dot_product_attention is True
    assert cfg.model.mla_down_proj_fusion is True
    assert cfg.model.moe_use_grouped_tensor is True

    # NCCL EP with a rank capacity factor under NVFP4 requires the CuTe DSL grouped GEMM.
    assert cfg.env_vars["NVTE_CUTEDSL_FUSED_GROUPED_MLP"] == 1
    assert cfg.env_vars["NVTE_DPA_FP8_RECIPE"] == "MXFP8BlockScaling"
    assert cfg.env_vars["NVTE_DPA_FP8_FORMAT"] == "E4M3"
    assert "graph_capture_record_stream_reuse:True" in cfg.env_vars["PYTORCH_CUDA_ALLOC_CONF"]
    assert cfg.env_vars["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] == 1
