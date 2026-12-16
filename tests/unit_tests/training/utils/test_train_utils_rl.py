# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

from types import SimpleNamespace
from unittest.mock import patch

import torch

from megatron.bridge.training.utils.train_utils import LinearForLastLayer, freeze_moe_router, make_value_model


def test_linear_for_last_layer_matches_megatron_output_contract():
    layer = LinearForLastLayer(input_size=3, output_size=2, sequence_parallel=False)
    output, bias = layer(torch.ones(4, 3), weight=torch.empty(0), runtime_gather_output=True)

    assert output.shape == (4, 2)
    assert output.dtype == torch.float32
    assert bias is None


def test_linear_for_last_layer_accepts_megatron_output_dtype_kwarg():
    # GPTModel/HybridModel pass output_dtype=None outside inference mode.
    layer = LinearForLastLayer(input_size=3, output_size=2, sequence_parallel=False)
    output, bias = layer(torch.ones(4, 3), weight=None, runtime_gather_output=None, output_dtype=None)

    assert output.shape == (4, 2)
    assert output.dtype == torch.float32
    assert bias is None


def test_linear_for_last_layer_output_dtype_overrides_default():
    layer = LinearForLastLayer(input_size=3, output_size=2, sequence_parallel=False)
    output, _ = layer(torch.ones(4, 3), output_dtype=torch.bfloat16)

    assert output.dtype == torch.bfloat16


def test_linear_for_last_layer_output_dtype_fp32_without_output_in_fp32():
    layer = LinearForLastLayer(input_size=3, output_size=2, sequence_parallel=False, output_in_fp32=False).to(
        torch.bfloat16
    )
    input_ = torch.ones(4, 3, dtype=torch.bfloat16)

    default_output, _ = layer(input_)
    fp32_output, _ = layer(input_, output_dtype=torch.float32)

    assert default_output.dtype == torch.bfloat16
    assert fp32_output.dtype == torch.float32


def test_linear_for_last_layer_gathers_sequence_parallel_output():
    tp_group = object()
    layer = LinearForLastLayer(
        input_size=3,
        output_size=2,
        sequence_parallel=True,
        tp_group=tp_group,
    )
    gathered = torch.randn(8, 2)

    with patch(
        "megatron.bridge.models.common.heads.tensor_parallel.gather_from_sequence_parallel_region",
        return_value=gathered,
    ) as gather:
        output, _ = layer(torch.ones(4, 3))

    assert output is gathered
    assert layer.weight.sequence_parallel is True
    gather.assert_called_once()
    assert gather.call_args.kwargs == {
        "tensor_parallel_output_grad": False,
        "group": tp_group,
    }


def test_freeze_moe_router_freezes_router_and_shared_expert_gate():
    router = SimpleNamespace(weight=torch.nn.Parameter(torch.ones(1)), bias=torch.nn.Parameter(torch.ones(1)))
    shared = SimpleNamespace(
        gate_weight=torch.nn.Parameter(torch.ones(1)),
        gate_bias=torch.nn.Parameter(torch.ones(1)),
    )
    model = SimpleNamespace(
        decoder=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(router=router, shared_experts=shared))])
    )

    result = freeze_moe_router(model)

    assert result == [model]
    assert not router.weight.requires_grad
    assert not router.bias.requires_grad
    assert not shared.gate_weight.requires_grad
    assert not shared.gate_bias.requires_grad


def test_make_value_model_replaces_output_layer_on_last_pipeline_stage():
    model = SimpleNamespace(output_layer=None)

    with (
        patch(
            "megatron.bridge.models.common.heads.parallel_state.get_pipeline_model_parallel_world_size",
            return_value=1,
        ),
        patch(
            "megatron.bridge.models.common.heads.parallel_state.get_virtual_pipeline_model_parallel_world_size",
            return_value=None,
        ),
        patch(
            "megatron.bridge.models.common.heads.parallel_state.is_pipeline_last_stage",
            return_value=True,
        ),
    ):
        result = make_value_model(hidden_size=4, sequence_parallel=False)(model)

    assert result == [model]
    assert isinstance(model.output_layer, LinearForLastLayer)
    assert model.output_layer.in_features == 4
    assert model.output_layer.out_features == 1
