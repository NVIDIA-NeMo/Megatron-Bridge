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

"""Packed NVFP4 grouped expert linears: storage, grouped GEMM parity, checkpoint sharding, LoRA wrapping and the
contract a training run must meet to use them."""

import logging
from types import SimpleNamespace

import pytest
import torch
from megatron.core import process_groups_config
from megatron.core.transformer.module import convert_module_to_dtype_except_fp32_marked
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules
from torch import nn

from megatron.bridge.models.common.nvfp4_grouped_linear import (
    PACKED_EXPERT_PARAM_PREFIXES,
    NVFP4ColumnParallelGroupedLinear,
    NVFP4GroupedLinear,
    NVFP4GroupedMM,
    NVFP4RowParallelGroupedLinear,
    has_packed_experts,
    nvfp4_grouped_mlp_submodules,
    packed_expert_replicas,
    validate_packed_expert_config,
)
from megatron.bridge.models.conversion.quantization_utils import NVFP4_BLOCK_SIZE, dequantize_nvfp4, quantize_nvfp4
from megatron.bridge.models.transformer_config import TransformerConfig


pytestmark = pytest.mark.unit

E, HIDDEN, INTER = 2, 64, 48
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _fake_pg_collection():
    """Single-process groups: every group is ``None`` (size 1, rank 0) without initializing torch.distributed."""
    return SimpleNamespace(expt_tp=None, tp=None, ep=None, expt_dp=None, pp=None, dp=None, dp_cp=None)


def _config(**overrides) -> TransformerConfig:
    kwargs = dict(
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_ffn_hidden_size=INTER,
        gated_linear_unit=True,
        add_bias_linear=False,
        use_cpu_initialization=True,
        bf16=False,
        params_dtype=torch.float32,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        moe_router_topk=2,
    )
    kwargs.update(overrides)
    config = TransformerConfig(**kwargs)
    config.finalize()
    config._pg_collection = _fake_pg_collection()
    return config


def _fc1(config=None, num_experts=E):
    config = config or _config()
    return NVFP4ColumnParallelGroupedLinear(
        num_experts,
        HIDDEN,
        2 * INTER,
        config=config,
        init_method=None,
        bias=False,
        skip_bias_add=False,
        is_expert=True,
        tp_comm_buffer_name="fc1",
        pg_collection=config._pg_collection,
        name="decoder.layers.0.mlp.experts.linear_fc1",
    )


def _fc2(config=None, num_experts=E):
    config = config or _config()
    return NVFP4RowParallelGroupedLinear(
        num_experts,
        INTER,
        HIDDEN,
        config=config,
        init_method=None,
        bias=False,
        skip_bias_add=True,
        is_expert=True,
        tp_comm_buffer_name="fc2",
        pg_collection=config._pg_collection,
    )


def _random_weights(module, seed=0):
    torch.manual_seed(seed)
    return [torch.randn(module.out_features, module.in_features) for _ in range(module.num_gemms)]


def test_constructor_registers_frozen_packed_parameters():
    fc1 = _fc1()
    names = [name for name, _ in fc1.named_parameters()]
    assert names == [f"{prefix}{i}" for prefix in PACKED_EXPERT_PARAM_PREFIXES for i in range(E)]
    assert fc1.packed_parameter_names() == tuple(names)
    for expert in range(E):
        packed, block, row = (getattr(fc1, f"{prefix}{expert}") for prefix in PACKED_EXPERT_PARAM_PREFIXES)
        assert packed.dtype == torch.uint8 and packed.shape == (2 * INTER, HIDDEN // 2)
        assert block.dtype == torch.float8_e4m3fn and block.shape == (2 * INTER, HIDDEN // NVFP4_BLOCK_SIZE)
        assert row.dtype == torch.float32 and row.shape == (2 * INTER,)
        for param in (packed, block, row):
            assert not param.requires_grad
            assert param.allreduce is True  # EP=1, ETP=TP: dense data-parallel topology
            assert param.tensor_model_parallel and param.partition_dim == 0
        assert not hasattr(packed, "keep_in_fp32") and block.keep_in_fp32 and row.keep_in_fp32
    assert fc1.in_features == HIDDEN and fc1.out_features == 2 * INTER and fc1.num_gemms == E
    assert fc1.parallel_mode == "column" and fc1.use_bias is False and fc1.tp_size == 1
    assert "nvfp4" in repr(fc1)

    fc2 = _fc2()
    assert fc2.parallel_mode == "row" and fc2.in_features == INTER and fc2.out_features == HIDDEN
    assert fc2.weight_packed0.partition_dim == 1 and fc2.weight_block_scale0.partition_dim == 1
    assert not fc2.weight_global_scale0.tensor_model_parallel


def test_constructor_supports_core_without_global_group_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    pg_collection = _fake_pg_collection()
    monkeypatch.delattr(process_groups_config, "warn_global_process_group_fallback", raising=False)
    monkeypatch.setattr(
        process_groups_config.ProcessGroupCollection,
        "use_mpu_process_groups",
        classmethod(lambda cls: pg_collection),
    )
    with caplog.at_level(logging.WARNING):
        module = NVFP4ColumnParallelGroupedLinear(E, HIDDEN, 2 * INTER, config=_config())
    assert module._pg_collection is pg_collection
    assert "global process groups" in caplog.text
    assert module.weight_packed0.shape == (2 * INTER, HIDDEN // 2)


def test_expert_parallel_parameters_use_the_expert_data_parallel_topology():
    fc1 = _fc1(_config(expert_model_parallel_size=2))
    assert all(param.allreduce is False for param in fc1.parameters())
    assert fc1.explicit_expert_comm


def test_constructor_rejects_unsupported_options():
    config = _config()
    kwargs = dict(
        config=config, init_method=None, skip_bias_add=False, is_expert=True, pg_collection=config._pg_collection
    )
    with pytest.raises(NotImplementedError, match="no bias"):
        NVFP4ColumnParallelGroupedLinear(E, HIDDEN, 2 * INTER, bias=True, **kwargs)
    with pytest.raises(NotImplementedError, match="virtual expert"):
        NVFP4ColumnParallelGroupedLinear(E, HIDDEN, 2 * INTER, bias=False, num_virtual_experts=1, **kwargs)
    with pytest.raises(ValueError, match="multiple of 16"):
        NVFP4ColumnParallelGroupedLinear(E, HIDDEN + 8, 2 * INTER, bias=False, **kwargs)
    with pytest.raises(ValueError, match="parallel_mode"):
        NVFP4GroupedLinear(E, HIDDEN, 2 * INTER, parallel_mode="duplicated", bias=False, **kwargs)
    with pytest.raises(ValueError, match="is_expert"):
        NVFP4GroupedLinear(E, HIDDEN, 2 * INTER, parallel_mode="column", bias=False, config=config, is_expert=False)


def test_pack_weights_matches_the_modelopt_layout_per_row_group():
    fc1 = _fc1()
    weights = _random_weights(fc1)
    fc1.pack_weights(weights, row_scale_groups=2)
    for expert, weight in enumerate(weights):
        row = getattr(fc1, f"weight_global_scale{expert}")
        gate, up = torch.chunk(weight, 2, dim=0)
        # One tensor scale per half (gate rows before up rows), repeated per row.
        assert torch.equal(row[:INTER], row[:1].expand(INTER)) and torch.equal(
            row[INTER:], row[INTER:][:1].expand(INTER)
        )
        assert row[0] != row[INTER]
        torch.testing.assert_close(row[0], gate.abs().amax() / (6.0 * 448.0), rtol=0, atol=0)
        torch.testing.assert_close(row[INTER], up.abs().amax() / (6.0 * 448.0), rtol=0, atol=0)
    decoded = fc1.dequantize_weights(torch.float32)
    for expert, weight in enumerate(weights):
        scale = (
            getattr(fc1, f"weight_block_scale{expert}").float() * getattr(fc1, f"weight_global_scale{expert}")[:, None]
        )
        err = (decoded[expert] - weight).abs().view(2 * INTER, -1, NVFP4_BLOCK_SIZE)
        assert torch.all(err <= scale.unsqueeze(-1) + 1e-6)
    with pytest.raises(ValueError, match="expected 2 expert weights"):
        fc1.pack_weights(weights[:1])
    with pytest.raises(ValueError, match="does not match"):
        fc1.pack_weights([w.t() for w in weights])


@pytest.mark.parametrize("device", DEVICES)
def test_forward_backward_match_the_dequantized_reference(device):
    device = torch.device(device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    fc1 = _fc1(num_experts=3)
    fc1.pack_weights(_random_weights(fc1), row_scale_groups=2)
    fc1.to(device)
    weights = [w.to(dtype) for w in fc1.dequantize_weights(dtype)]
    torch.manual_seed(1)
    x = torch.randn(10, HIDDEN, dtype=dtype, device=device, requires_grad=True)
    splits = [4, 0, 6]  # expert 1 receives no tokens
    out, bias = fc1(x, splits)
    assert bias is None and out.dtype == dtype and out.shape == (10, 2 * INTER)

    x_ref = x.detach().clone().requires_grad_(True)
    if device.type == "cuda":
        offs = torch.tensor([4, 4, 10], dtype=torch.int32, device=device)
        ref = torch._grouped_mm(x_ref, torch.stack(weights).transpose(-2, -1), offs=offs)
    else:
        ref = torch.cat([x_ref[:4] @ weights[0].t(), x_ref[4:] @ weights[2].t()])
    grad_out = torch.randn_like(out)
    out.backward(grad_out)
    ref.backward(grad_out)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)
    assert all(param.grad is None for param in fc1.parameters())

    # The tensor form of the splits and the autograd function are accepted too.
    out_tensor, _ = fc1(x, torch.tensor(splits))
    assert torch.equal(out_tensor, out)
    with pytest.raises(ValueError, match="expects 3 expert splits"):
        fc1(x, [10])


def test_no_routed_tokens(monkeypatch):
    """A rank without routed tokens returns empty tensors of the right shape without decoding its experts."""
    import megatron.bridge.models.common.nvfp4_grouped_linear as module

    decoded = []
    original = module._dequantize_experts
    monkeypatch.setattr(
        module, "_dequantize_experts", lambda *args, **kwargs: decoded.append(1) or original(*args, **kwargs)
    )
    fc2 = _fc2()
    fc2.pack_weights(_random_weights(fc2))
    x = torch.empty(0, INTER, requires_grad=True)
    out, _ = fc2(x, [0, 0])
    assert out.shape == (0, HIDDEN) and out.dtype == x.dtype
    out.sum().backward()
    assert x.grad is not None and x.grad.shape == (0, INTER) and x.grad.dtype == x.dtype
    assert decoded == []  # neither forward nor backward dequantized an expert
    # Tokens on one expert still decode once per pass.
    x = torch.randn(3, INTER, requires_grad=True)
    out, _ = fc2(x, [3, 0])
    out.sum().backward()
    assert decoded == [1, 1]


def test_grouped_mm_function_handles_the_expert_tuple_arguments():
    torch.manual_seed(0)
    packed, scales, global_scale = quantize_nvfp4(torch.randn(E, HIDDEN, INTER))
    x = torch.randn(5, INTER, requires_grad=True)
    offs = torch.tensor([2, 5], dtype=torch.int32)
    out = NVFP4GroupedMM.apply(x, offs, tuple(packed), tuple(scales), tuple(global_scale))
    w = dequantize_nvfp4(packed, scales, global_scale, dtype=torch.float32)
    ref = torch.cat([x[:2] @ w[0].t(), x[2:] @ w[1].t()])
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    out.sum().backward()
    assert x.grad.shape == x.shape


def test_float16_module_conversion_keeps_the_packed_dtypes():
    fc1 = _fc1()
    wrapper = nn.Module()
    wrapper.experts = fc1
    wrapper.other = nn.Linear(4, 4)
    convert_module_to_dtype_except_fp32_marked(wrapper, torch.bfloat16)
    assert wrapper.other.weight.dtype == torch.bfloat16
    assert {p.dtype for p in fc1.parameters()} == {torch.uint8, torch.float8_e4m3fn, torch.float32}


@pytest.fixture
def single_rank_parallel_state():
    """A 1x1 model-parallel state (gloo on CPU, NCCL on GPU) for code that reads groups from parallel_state."""
    import socket

    import torch.distributed as dist
    from megatron.core import parallel_state

    created = not dist.is_initialized()
    if created:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=1)
    parallel_state.initialize_model_parallel(1, 1)
    yield parallel_state
    parallel_state.destroy_model_parallel()
    if created:
        dist.destroy_process_group()


def test_sharded_state_dict_prepends_the_expert_axis(single_rank_parallel_state):
    fc1 = _fc1()
    metadata = {"dp_cp_group": single_rank_parallel_state.get_data_parallel_group(with_context_parallel=True)}
    sharded = fc1.sharded_state_dict(prefix="linear_fc1.", metadata=metadata)
    assert set(sharded) == {f"linear_fc1.{prefix}{i}" for prefix in PACKED_EXPERT_PARAM_PREFIXES for i in range(E)}
    for expert in range(E):
        for prefix in PACKED_EXPERT_PARAM_PREFIXES:
            sh_ten = sharded[f"linear_fc1.{prefix}{expert}"]
            param = getattr(fc1, f"{prefix}{expert}")
            assert sh_ten.key == f"linear_fc1.{prefix}"
            assert sh_ten.data is param
            assert sh_ten.global_shape == (E, *param.shape)
            assert sh_ten.global_offset[0] == expert
            assert sh_ten.axis_fragmentations[0] == E
            assert sh_ten.replica_id == (0, 0, 0)
            assert sh_ten.dtype == param.dtype
    singleton = fc1.sharded_state_dict(prefix="linear_fc1.", metadata={**metadata, "singleton_local_shards": True})
    assert singleton["linear_fc1.weight_packed1"].key == "1.linear_fc1.weight_packed"
    assert singleton["linear_fc1.weight_packed1"].global_shape == fc1.weight_packed1.shape


def test_nvfp4_grouped_mlp_submodules_swaps_only_the_linears():
    activation = object()
    submodules = GroupedMLPSubmodules(linear_fc1=object(), linear_fc2=object(), activation_func=activation)
    packed = nvfp4_grouped_mlp_submodules(submodules)
    assert packed.linear_fc1 is NVFP4ColumnParallelGroupedLinear
    assert packed.linear_fc2 is NVFP4RowParallelGroupedLinear
    assert packed.activation_func is activation


def test_has_packed_experts():
    model = nn.Module()
    model.linear = nn.Linear(2, 2)
    assert not has_packed_experts(model) and not has_packed_experts([model])
    model.experts = _fc1()
    assert has_packed_experts(model) and has_packed_experts([model])


class _ExpertModel(nn.Module):
    """``decoder.layers.0.mlp.experts.linear_fc{1,2}`` holding packed experts, the names LoRA matches."""

    def __init__(self, config):
        super().__init__()
        experts = nn.Module()
        experts.linear_fc1 = _fc1(config)
        experts.linear_fc2 = _fc2(config)
        mlp = nn.Module()
        mlp.experts = experts
        layer = nn.Module()
        layer.mlp = mlp
        self.decoder = nn.Module()
        self.decoder.layers = nn.ModuleList([layer])


def test_dora_refuses_packed_experts():
    """DoRA reads ``to_wrap.weight`` for its magnitude; packed experts hold codes and scales instead."""
    from megatron.bridge.peft.dora import DoRA
    from megatron.bridge.peft.utils import is_packed_expert_linear

    model = _ExpertModel(_config())
    assert is_packed_expert_linear(model.decoder.layers[0].mlp.experts.linear_fc1)
    assert not is_packed_expert_linear(nn.Linear(2, 2))
    with pytest.raises(NotImplementedError, match="DoRA cannot wrap .*linear_fc1"):
        DoRA(target_modules=["linear_fc1", "linear_fc2"], dim=4, alpha=8)(model, training=True)


@pytest.mark.parametrize("params_dtype", [torch.float32, torch.bfloat16])
def test_lora_wraps_packed_experts_with_per_expert_adapters(params_dtype):
    from megatron.bridge.peft.lora import LoRA
    from megatron.bridge.peft.lora_layers import LoRALinear
    from megatron.bridge.peft.utils import GroupedExpertLinearAdapter, adapter_params_dtype

    config = _config(params_dtype=params_dtype)
    model = _ExpertModel(config)
    fc1, fc2 = model.decoder.layers[0].mlp.experts.linear_fc1, model.decoder.layers[0].mlp.experts.linear_fc2
    fc1.pack_weights(_random_weights(fc1), row_scale_groups=2)
    fc2.pack_weights(_random_weights(fc2, seed=1))
    assert adapter_params_dtype(fc1) == params_dtype
    model = LoRA(target_modules=["linear_fc1", "linear_fc2"], dim=4, alpha=8, share_expert_adapters=False)(
        model, training=True
    )
    wrapped_fc1 = model.decoder.layers[0].mlp.experts.linear_fc1
    wrapped_fc2 = model.decoder.layers[0].mlp.experts.linear_fc2
    for wrapped, base, in_features, out_features, input_is_parallel in (
        (wrapped_fc1, fc1, HIDDEN, 2 * INTER, False),
        (wrapped_fc2, fc2, INTER, HIDDEN, True),
    ):
        assert isinstance(wrapped, LoRALinear) and wrapped.to_wrap is base
        adapter = wrapped.adapter
        assert isinstance(adapter, GroupedExpertLinearAdapter)
        assert adapter.input_is_parallel is input_is_parallel
        assert adapter.linear_in.weight.dtype == params_dtype and adapter.linear_out.weight.dtype == params_dtype
        assert adapter.linear_in.weight.shape == (E, 4, in_features)
        assert adapter.linear_out.weight.shape == (E, out_features, 4)
        assert adapter.linear_in.weight.requires_grad and adapter.linear_out.weight.requires_grad
    assert all(not p.requires_grad for p in fc1.parameters())

    x = torch.randn(6, HIDDEN, dtype=params_dtype)
    base_out, _ = fc1(x, [2, 4])
    out, bias = wrapped_fc1(x, [2, 4])
    assert bias is None and torch.equal(out, base_out)  # LoRA B starts at zero
    with torch.no_grad():
        wrapped_fc1.adapter.linear_out.weight.normal_(std=0.1)
    out, _ = wrapped_fc1(x, [2, 4])
    adapter_out = wrapped_fc1.adapter(x, [2, 4])
    torch.testing.assert_close(out, base_out + adapter_out)
    out.float().sum().backward()
    assert wrapped_fc1.adapter.linear_in.weight.grad is not None


# ---------------------------------------------------------------------------
# The run contract: ConfigContainer hands validate_packed_expert_config the facts of the run.
# ---------------------------------------------------------------------------


def _transformer(**overrides) -> SimpleNamespace:
    """The transformer-config fields the contract reads, as a Beam config with packed experts sets them."""
    fields = dict(
        expert_weight_format="nvfp4",
        expert_tensor_parallel_size=1,
        expert_model_parallel_size=8,
        pipeline_model_parallel_size=1,
        tensor_model_parallel_size=1,
        context_parallel_size=1,
        fp8=None,
        fp4=None,
        bf16=True,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _export(tmp_path, name="export", **kwargs) -> str:
    from tests.unit_tests.models.test_nvfp4_quantization_utils import write_nvfp4_export

    directory = tmp_path / name
    if not directory.exists():
        write_nvfp4_export(directory, **kwargs)
    return str(directory)


def _validate(tmp_path, config=None, **run):
    """Check the v1 contract (a PEFT run with plain DDP on 8 ranks from the export) with the given overrides."""
    facts = dict(has_peft=True, use_megatron_fsdp=False, use_torch_fsdp2=False, world_size=8)
    facts.update(run)
    facts.setdefault("pretrained_checkpoint", _export(tmp_path))
    validate_packed_expert_config(config or _transformer(), **facts)


def test_validate_packed_expert_config_accepts_the_contract(tmp_path):
    warnings_seen: list[str] = []
    _validate(tmp_path, warn=warnings_seen.append)
    assert warnings_seen == []


def test_validate_packed_expert_config_leaves_bf16_experts_unconstrained(tmp_path):
    bf16_dir = _export(tmp_path, "bf16", quant_algo=None, expert_dtype=torch.bfloat16)
    configs = (
        _transformer(expert_weight_format="bf16"),
        _transformer(expert_weight_format="bf16", expert_tensor_parallel_size=2, fp8="hybrid", bf16=False),
    )
    for pretrained in (bf16_dir, None):
        for config in configs:
            _validate(tmp_path, config, has_peft=False, use_megatron_fsdp=True, pretrained_checkpoint=pretrained)
    # A config without the field keeps its experts in bf16.
    config = _transformer()
    del config.expert_weight_format
    _validate(tmp_path, config, has_peft=False, pretrained_checkpoint=None)


def test_validate_packed_expert_config_refuses_an_nvfp4_export_for_bf16_experts(tmp_path):
    """The bf16 control arm cannot run against the NVFP4 export (no dequantize-on-load)."""
    with pytest.raises(ValueError, match="is an NVFP4 export"):
        _validate(tmp_path, _transformer(expert_weight_format="bf16"), has_peft=False)


@pytest.mark.parametrize(
    "config,run,match",
    [
        ({}, {"has_peft": False}, "requires a PEFT config"),
        ({}, {"use_megatron_fsdp": True}, "plain DDP"),
        ({}, {"use_torch_fsdp2": True}, "plain DDP"),
        ({"expert_tensor_parallel_size": 2}, {}, "expert_tensor_parallel_size=1"),
        ({"fp8": "hybrid"}, {}, "fp8/fp4"),
        ({"fp4": "e2m1"}, {}, "fp8/fp4"),
        ({"bf16": False}, {}, "bf16"),
        ({}, {"pretrained_checkpoint": None}, "HuggingFace directory"),
    ],
)
def test_validate_packed_expert_config_rejections(tmp_path, config, run, match):
    with pytest.raises(ValueError, match=match):
        _validate(tmp_path, _transformer(**config), **run)


def test_validate_packed_expert_config_needs_the_nvfp4_export_as_base(tmp_path):
    """Only the experts-only NVFP4 export loads into the packed parameters: no bf16 or Megatron-native base."""
    bf16_dir = _export(tmp_path, "bf16", quant_algo=None, expert_dtype=torch.bfloat16)
    megatron_dir = tmp_path / "iter_0000010"
    megatron_dir.mkdir()
    for pretrained in (bf16_dir, str(megatron_dir), str(tmp_path / "missing"), "org/model"):
        with pytest.raises(ValueError, match="HuggingFace directory of that export"):
            _validate(tmp_path, pretrained_checkpoint=pretrained)
    # The quantization metadata may sit in config.json instead of hf_quant_config.json.
    _validate(tmp_path, pretrained_checkpoint=_export(tmp_path, "config_json", config_json_quant=True))


def test_replica_warning_follows_the_expert_grid(tmp_path):
    """Replicas come from the expert grid (ETP x EP x PP), not from the dense data-parallel size."""
    warnings_seen: list[str] = []

    def check(world_size, **layout):
        warnings_seen.clear()
        _validate(tmp_path, _transformer(**layout), world_size=world_size, warn=warnings_seen.append)
        return warnings_seen

    # 16 ranks, TP2, EP8, ETP1, PP1: the dense DP size equals EP, yet every expert has two replicas.
    assert packed_expert_replicas(_transformer(tensor_model_parallel_size=2), 16) == 2
    assert len(check(16, tensor_model_parallel_size=2, expert_model_parallel_size=8)) == 1
    assert "replicated on 2 expert-data-parallel ranks" in warnings_seen[0]
    assert "expert_model_parallel_size=8" in warnings_seen[0]
    # EP spanning the ranks of each pipeline stage: no replica.
    assert check(8, expert_model_parallel_size=8) == []
    assert check(32, expert_model_parallel_size=32) == []
    assert check(32, expert_model_parallel_size=16, pipeline_model_parallel_size=2) == []
    # Pipeline stages count once: 32 ranks, EP8, PP2 leave two replicas.
    assert packed_expert_replicas(_transformer(pipeline_model_parallel_size=2), 32) == 2
    assert "replicated on 2" in check(32, expert_model_parallel_size=8, pipeline_model_parallel_size=2)[0]
    # A world size the expert grid does not divide is left to Megatron-Core's own check.
    assert packed_expert_replicas(_transformer(), 12) == 0
    assert check(12, expert_model_parallel_size=8) == []


def test_replica_warning_defaults_to_the_module_logger(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="megatron.bridge.models.common.nvfp4_grouped_linear"):
        _validate(tmp_path, world_size=16)
    assert any("replicated on 2 expert-data-parallel ranks" in record.getMessage() for record in caplog.records)
