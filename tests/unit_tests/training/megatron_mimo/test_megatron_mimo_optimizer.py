# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Per-module optimizer selection without changing Core's parameter routing."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from megatron.core.optimizer.optimizer_config import OptimizerConfig

from megatron.bridge.training.setup_megatron_mimo import _mimo_module_optimizer_config, get_mimo_optimizer


pytestmark = pytest.mark.unit


def _component(*, layer_wise: bool | None, overlap: bool = False) -> torch.nn.Module:
    module = torch.nn.Linear(2, 2)
    if layer_wise is not None:
        for param in module.parameters():
            param.is_managed_by_layer_wise_optimizer = layer_wise
    module.ddp_config = SimpleNamespace(overlap_param_gather=overlap, num_distributed_optimizer_instances=1)
    module.pg_collection = SimpleNamespace(intra_dist_opt=object())
    return module


@pytest.mark.parametrize("optimizer_name", ["muon", "adaptive_muon"])
@pytest.mark.parametrize("overlap", [False, True])
def test_all_fallback_domain_uses_distributed_adam(optimizer_name, overlap):
    config = OptimizerConfig(optimizer=optimizer_name, use_layer_wise_distributed_optimizer=True, lr=0.002)
    module = _component(layer_wise=False, overlap=overlap)
    with patch("megatron.bridge.training.setup_megatron_mimo.dist.all_reduce") as reduce:
        result = _mimo_module_optimizer_config(config, module, module.pg_collection)
    assert result.optimizer == "adam"
    assert result.use_distributed_optimizer
    assert not result.use_layer_wise_distributed_optimizer
    assert result.overlap_param_gather is overlap
    assert result.lr == config.lr
    assert result.adam_beta1 == config.adam_beta1
    assert result.adam_beta2 == config.adam_beta2
    assert result.adam_eps == config.adam_eps
    assert result.weight_decay == config.weight_decay
    assert config.optimizer == optimizer_name
    assert config.use_layer_wise_distributed_optimizer
    assert not config.overlap_param_gather
    assert reduce.call_args.kwargs == {
        "op": torch.distributed.ReduceOp.MAX,
        "group": module.pg_collection.intra_dist_opt,
    }


@pytest.mark.parametrize("optimizer_name", ["muon", "adaptive_muon"])
def test_all_fallback_domain_drops_compact_layer_wise_layout(optimizer_name):
    config = OptimizerConfig(
        optimizer=optimizer_name,
        use_layer_wise_distributed_optimizer=True,
        layer_wise_param_layout="compact",
        lr=0.002,
    )
    module = _component(layer_wise=False)
    with patch("megatron.bridge.training.setup_megatron_mimo.dist.all_reduce"):
        result = _mimo_module_optimizer_config(config, module, module.pg_collection)
    assert result.optimizer == "adam"
    assert not result.use_layer_wise_distributed_optimizer
    # Core's OptimizerConfig.validate() rejects "compact" without the layer-wise optimizer.
    assert result.layer_wise_param_layout == "padded"
    assert config.layer_wise_param_layout == "compact"


@pytest.mark.parametrize("layer_wise,remote_matrix", [(True, False), (None, False), (False, True)])
def test_keep_muon_for_local_or_remote_matrices_or_missing_routing_tags(layer_wise, remote_matrix):
    config = OptimizerConfig(optimizer="muon", use_layer_wise_distributed_optimizer=True)
    module = _component(layer_wise=layer_wise)

    def reduce(flag, **kwargs):
        if remote_matrix:
            flag.fill_(1)

    with patch("megatron.bridge.training.setup_megatron_mimo.dist.all_reduce", side_effect=reduce):
        result = _mimo_module_optimizer_config(config, module, module.pg_collection)
    assert result.optimizer == "muon"
    assert result.use_layer_wise_distributed_optimizer


@pytest.mark.parametrize(
    "kwargs", [{"optimizer": "adam"}, {"optimizer": "muon"}, {"optimizer": "muon", "muon_scalar_optimizer": "lion"}]
)
def test_other_optimizer_paths_are_not_rerouted(kwargs):
    config = OptimizerConfig(**kwargs, use_layer_wise_distributed_optimizer="muon_scalar_optimizer" in kwargs)
    module = _component(layer_wise=False, overlap=True)
    with patch("megatron.bridge.training.setup_megatron_mimo.dist.all_reduce") as reduce:
        result = _mimo_module_optimizer_config(config, module, module.pg_collection)
    reduce.assert_not_called()
    assert result.optimizer == config.optimizer
    assert result.muon_scalar_optimizer == config.muon_scalar_optimizer
    assert result.overlap_param_gather


def test_factory_keeps_module_local_groups_and_inactive_modules():
    config = OptimizerConfig(optimizer="muon", use_layer_wise_distributed_optimizer=True)
    language = _component(layer_wise=True)
    vision = _component(layer_wise=False, overlap=True)
    frozen = _component(layer_wise=False).requires_grad_(False)
    local = SimpleNamespace(is_current_rank_in_grid=lambda: True)
    remote = SimpleNamespace(is_current_rank_in_grid=lambda: False)
    model = SimpleNamespace(
        language_model=language,
        modality_submodules={"vision": vision, "frozen": frozen, "remote": None},
        mimo_config=SimpleNamespace(
            module_to_grid_map={"language": local, "vision": local, "frozen": local, "remote": remote}
        ),
    )
    with (
        patch("megatron.bridge.training.setup_megatron_mimo.dist.all_reduce") as reduce,
        patch(
            "megatron.core.optimizer.get_megatron_optimizer",
            side_effect=lambda **kwargs: Mock(config=kwargs["config"]),
        ) as build,
    ):
        result = get_mimo_optimizer(model, config)
    assert build.call_count == reduce.call_count == 2
    for call, component, optimizer_name in zip(build.call_args_list, [language, vision], ["muon", "adam"]):
        assert call.kwargs["config"].optimizer == optimizer_name
        assert call.kwargs["config"].overlap_param_gather == component.ddp_config.overlap_param_gather
        assert call.kwargs["model_chunks"] == [component]
        assert call.kwargs["pg_collection"] is component.pg_collection
        assert call.kwargs["param_group_process_group"] is component.pg_collection.intra_dist_opt
        assert not call.kwargs["use_gloo_process_groups"]
    assert result.config is config
    assert result.module_infos["language"].is_active
    assert result.module_infos["vision"].is_active
    for name in ("frozen", "remote"):
        assert not result.module_infos[name].is_active
        assert result.module_infos[name].optimizer is None
        assert result.module_infos[name].pg_collection is None
