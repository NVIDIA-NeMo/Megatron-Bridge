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

"""Guard the Kimi K3 benchmark geometry, serialization and native FLOPs contract."""

from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import pytest

from megatron.bridge.models.hybrid import BridgeHybridMLAModelConfig
from megatron.bridge.models.transformer_config import MLATransformerConfig
from megatron.bridge.perf_recipes.kimi.gb300.kimi_k3 import (
    _FULL_DECODER_PATTERN,
    _MTP_PATTERN,
    _PROXY_DECODER_PATTERN,
    _kimi_k3_config,
    kimi_k3_pretrain_64gpu_gb300_fp8mx_proxy_config,
    kimi_k3_pretrain_256gpu_gb300_fp8mx_config,
)
from megatron.bridge.perf_recipes.kimi.vrnvl72.kimi_k3 import (
    kimi_k3_pretrain_64gpu_vrnvl72_fp8mx_proxy_config,
    kimi_k3_pretrain_256gpu_vrnvl72_fp8mx_config,
)
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.utils.activation_map import callable_to_str, str_to_callable


pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        "attn_res_norm_fusion" not in {f.name for f in fields(MLATransformerConfig)},
        reason="Kimi K3 benchmarks require the pinned MCore dev configuration.",
    ),
]

_ALL_FACTORIES = [
    kimi_k3_pretrain_64gpu_gb300_fp8mx_proxy_config,
    kimi_k3_pretrain_256gpu_gb300_fp8mx_config,
    kimi_k3_pretrain_64gpu_vrnvl72_fp8mx_proxy_config,
    kimi_k3_pretrain_256gpu_vrnvl72_fp8mx_config,
]


@pytest.mark.parametrize("factory", _ALL_FACTORIES)
def test_model_serialization_preserves_situ_and_backend(factory: Callable[[], ConfigContainer]) -> None:
    model = factory().model
    serialized = model.as_dict()
    restored = BridgeHybridMLAModelConfig.from_dict(serialized)
    assert serialized["transformer"]["activation_func"] == "situlu"
    assert callable_to_str(restored.activation_func) == "situlu"
    assert restored.activation_func is str_to_callable("situlu")
    assert restored.hybrid_layer_pattern == model.hybrid_layer_pattern
    assert restored.moe_megakernel_backend == "mok"
    assert restored.moe_megakernel_backend_config == {"shared_expert_mode": "native"}
    assert restored.attention_output_gate_fusion
    assert restored.mtp_num_layers == model.mtp_num_layers
    assert restored.pipeline_model_parallel_size == model.pipeline_model_parallel_size
    assert restored.deallocate_pipeline_outputs


def test_proxy_retains_width_but_has_one_stage_and_no_mtp() -> None:
    cfg = kimi_k3_pretrain_64gpu_gb300_fp8mx_proxy_config()
    assert cfg.model.num_layers == 48
    assert cfg.model.hybrid_layer_pattern.count("K") == 18
    assert cfg.model.hybrid_layer_pattern.count("+") == 6
    assert cfg.model.hybrid_layer_pattern.count("E") == 24
    assert (
        cfg.model.tensor_model_parallel_size,
        cfg.model.pipeline_model_parallel_size,
        cfg.model.expert_model_parallel_size,
        cfg.model.expert_tensor_parallel_size,
        cfg.model.context_parallel_size,
    ) == (1, 1, 64, 1, 1)
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.mtp_num_layers is None
    assert cfg.model.hidden_size == 7168
    assert cfg.model.num_moe_experts == 896
    assert cfg.model.moe_router_topk == 16
    assert cfg.model.moe_ffn_hidden_size == 3072
    assert (cfg.train.global_batch_size, cfg.train.micro_batch_size) == (2048, 1)
    assert cfg.optimizer.optimizer == "muon"
    assert cfg.optimizer.chunked_optimizer_state_offload
    assert cfg.optimizer.optimizer_state_offload_chunk_size_mb == 256
    assert cfg.optimizer.adam_beta2 == 0.999
    assert cfg.mixed_precision.grad_reduce_in_fp32
    assert cfg.ddp.grad_reduce_in_fp32
    assert not cfg.ddp.average_in_collective
    assert cfg.scheduler.start_weight_decay == cfg.scheduler.end_weight_decay == 0.1
    assert cfg.mixed_precision.fp8_recipe == "mxfp8"
    assert cfg.mixed_precision.fp8_param_gather
    assert cfg.dataset.seq_length == cfg.model.seq_length == 8192
    assert not cfg.dataset.create_attention_mask
    assert cfg.model.moe_router_force_load_balancing


@pytest.mark.parametrize("factory", _ALL_FACTORIES)
def test_native_hybrid_flops_forwards_actual_token_statistics(
    monkeypatch: pytest.MonkeyPatch, factory: Callable[[], ConfigContainer]
) -> None:
    from megatron.training import training

    from megatron.bridge.training.utils.flop_utils import num_floating_point_operations

    cfg = factory()
    calls: list[tuple[object, int, dict[str, int | None]]] = []

    def native_counter(model: object, batch_size: int, **kwargs: int | None) -> int:
        calls.append((model, batch_size, kwargs))
        return 123456

    monkeypatch.setattr(training, "num_floating_point_operations", native_counter)
    actual = num_floating_point_operations(cfg, batch_size=2, seqlen_sum=1000, seqlen_squared_sum=520000)
    assert actual == 123456
    assert calls == [
        (
            cfg.model,
            2,
            {"sequence_length": 8192, "total_real_tokens_in_batch": 1000, "seqlen_squared_sum_in_batch": 520000},
        )
    ]


@pytest.mark.parametrize(
    ("name", "num_gpus"),
    [
        ("kimi_k3_pretrain_64gpu_gb300_fp8mx_proxy_config", 64),
        ("kimi_k3_pretrain_256gpu_gb300_fp8mx_config", 256),
        ("kimi_k3_pretrain_64gpu_vrnvl72_fp8mx_proxy_config", 64),
        ("kimi_k3_pretrain_256gpu_vrnvl72_fp8mx_config", 256),
    ],
)
def test_public_recipe_loader_selects_mxfp8(monkeypatch: pytest.MonkeyPatch, name: str, num_gpus: int) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "scripts" / "training"))
    from recipe_metadata import resolved_benchmark_recipe_metadata
    from recipe_runner import load_recipe

    cfg = load_recipe(name)
    metadata = resolved_benchmark_recipe_metadata(name)
    assert metadata.family == "kimi"
    assert metadata.num_gpus == num_gpus
    assert cfg.mixed_precision.fp8_recipe == "mxfp8"
    assert cfg.optimizer.optimizer == "muon"


def test_full_geometry_and_pipeline_batch() -> None:
    cfg = kimi_k3_pretrain_256gpu_gb300_fp8mx_config()
    model = cfg.model
    stages = model.hybrid_layer_pattern.split("/")[0].split("|")
    assert [len(stage) for stage in stages] == [48, 48, 48, 42]
    assert sum(stage.count("K") + stage.count("+") for stage in stages) == 93
    assert model.num_layers == 186
    assert model.hybrid_layer_pattern.endswith("/+E")
    assert model.mtp_num_layers == 1
    assert model.mtp_loss_scaling_factor == 0.1
    assert (model.hidden_size, model.vocab_size, model.num_moe_experts) == (7168, 163840, 896)
    assert (
        model.tensor_model_parallel_size,
        model.pipeline_model_parallel_size,
        model.expert_model_parallel_size,
        model.expert_tensor_parallel_size,
        model.context_parallel_size,
    ) == (1, 4, 64, 1, 1)
    assert model.virtual_pipeline_model_parallel_size is None
    assert cfg.train.global_batch_size == 2048
    assert cfg.train.micro_batch_size == 1
    assert cfg.train.global_batch_size // (cfg.train.micro_batch_size * 64) == 32
    assert cfg.dataset.seq_length == model.seq_length == 8192
    assert cfg.optimizer.optimizer == "muon"
    assert model.moe_megakernel_backend == "mok"
    assert cfg.mixed_precision.fp8_recipe == "mxfp8"
    assert cfg.env_vars["TORCH_DIST_USE_NCCL2"] == 0


@pytest.mark.parametrize(
    ("vrnvl72_factory", "gb300_factory", "vrnvl72_only_env"),
    [
        (kimi_k3_pretrain_64gpu_vrnvl72_fp8mx_proxy_config, kimi_k3_pretrain_64gpu_gb300_fp8mx_proxy_config, {}),
        (
            kimi_k3_pretrain_256gpu_vrnvl72_fp8mx_config,
            kimi_k3_pretrain_256gpu_gb300_fp8mx_config,
            {"FLA_TILELANG": 0},
        ),
    ],
)
def test_vrnvl72_differs_from_gb300_only_in_process_environment(
    vrnvl72_factory: Callable[[], ConfigContainer],
    gb300_factory: Callable[[], ConfigContainer],
    vrnvl72_only_env: dict[str, int],
) -> None:
    vrnvl72 = vrnvl72_factory()
    gb300 = gb300_factory()
    assert vrnvl72.env_vars["CUDA_DEVICE_MAX_CONNECTIONS"] == 32
    assert vrnvl72.env_vars["TORCH_DIST_USE_NCCL2"] == 0
    assert vrnvl72.env_vars["NVTE_NORM_FWD_USE_CUDNN"] == vrnvl72.env_vars["NVTE_NORM_BWD_USE_CUDNN"] == 1
    assert vrnvl72.env_vars.items() >= vrnvl72_only_env.items()
    assert vrnvl72_only_env.keys().isdisjoint(gb300.env_vars)
    ignored = {"CUDA_DEVICE_MAX_CONNECTIONS", *vrnvl72_only_env}
    assert {name: value for name, value in vrnvl72.env_vars.items() if name not in ignored} == {
        name: value for name, value in gb300.env_vars.items() if name not in ignored
    }
    vrnvl72.env_vars = gb300.env_vars
    assert vrnvl72.to_dict() == gb300.to_dict()


@pytest.mark.parametrize("pp_blocks", [(93,), (24, 24, 24, 21)])
@pytest.mark.parametrize("mtp_pattern", [None, "+E"])
def test_full_model_layout_and_mtp_are_independent(pp_blocks: tuple[int, ...], mtp_pattern: str | None) -> None:
    reference = kimi_k3_pretrain_256gpu_gb300_fp8mx_config()
    cfg = _kimi_k3_config(decoder_pattern=_FULL_DECODER_PATTERN, pp_blocks=pp_blocks, mtp_pattern=mtp_pattern)
    model = cfg.model
    reference_model = reference.model
    assert type(model) is BridgeHybridMLAModelConfig
    assert isinstance(reference_model, BridgeHybridMLAModelConfig)
    assert model.hybrid_layer_pattern is not None
    assert reference_model.hybrid_layer_pattern is not None
    decoder = model.hybrid_layer_pattern.split("/")[0]
    expected_decoder = reference_model.hybrid_layer_pattern.split("/")[0].replace("|", "")
    assert decoder.replace("|", "") == expected_decoder
    assert [len(stage) // 2 for stage in decoder.split("|")] == list(pp_blocks)
    assert model.num_layers == 186
    assert model.attn_res_block_layers == 24
    assert model.pipeline_model_parallel_size == len(pp_blocks)
    assert model.mtp_num_layers == (1 if mtp_pattern is not None else None)
    if mtp_pattern is None:
        assert "/" not in model.hybrid_layer_pattern
    else:
        assert model.hybrid_layer_pattern.endswith("/+E")
    if len(pp_blocks) == 1:
        assert "|" not in model.hybrid_layer_pattern

    # Only layout and MTP may differ from the full PP4 benchmark; shared tuning stays intact.
    reference_model.hybrid_layer_pattern = model.hybrid_layer_pattern
    reference_model.pipeline_model_parallel_size = model.pipeline_model_parallel_size
    reference_model.mtp_num_layers = model.mtp_num_layers
    assert cfg.to_dict() == reference.to_dict()


def test_proxy_can_enable_mtp_without_changing_decoder_depth() -> None:
    reference = kimi_k3_pretrain_64gpu_gb300_fp8mx_proxy_config()
    cfg = _kimi_k3_config(decoder_pattern=_PROXY_DECODER_PATTERN, pp_blocks=(24,), mtp_pattern=_MTP_PATTERN)
    model = cfg.model
    reference_model = reference.model
    assert isinstance(model, BridgeHybridMLAModelConfig)
    assert isinstance(reference_model, BridgeHybridMLAModelConfig)
    assert reference_model.hybrid_layer_pattern is not None
    assert model.hybrid_layer_pattern == reference_model.hybrid_layer_pattern + "/+E"
    assert model.mtp_num_layers == 1
    assert model.num_layers == 48
    reference_model.hybrid_layer_pattern += "/+E"
    reference_model.mtp_num_layers = 1
    assert cfg.to_dict() == reference.to_dict()


@pytest.mark.parametrize("pp_blocks", [(), (92,), (0, 93)])
def test_rejects_layouts_that_do_not_cover_the_full_decoder(pp_blocks: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="Kimi K3"):
        _kimi_k3_config(decoder_pattern=_FULL_DECODER_PATTERN, pp_blocks=pp_blocks, mtp_pattern=_MTP_PATTERN)


@pytest.mark.parametrize("mtp_pattern", ["", "+E+E"])
def test_rejects_unsupported_mtp_patterns(mtp_pattern: str) -> None:
    with pytest.raises(ValueError, match="MTP1"):
        _kimi_k3_config(decoder_pattern=_FULL_DECODER_PATTERN, pp_blocks=(93,), mtp_pattern=mtp_pattern)
