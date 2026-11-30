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

"""Beam with NVFP4-resident experts: config switch, layer spec, ModelOpt mappings, refusals."""

import re
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from megatron.bridge.models.beam.beam_bridge import BeamBridge, _nvfp4_expert_mappings, keeps_experts_packed
from megatron.bridge.models.beam.beam_config import BeamTransformerConfig
from megatron.bridge.models.beam.beam_mappings import (
    NVFP4GlobalScaleMapping,
    NVFP4PackedExpertMapping,
    NVFP4PackedGatedMLPMapping,
)
from megatron.bridge.models.beam.modeling_beam import (
    BEAM_FEATURE_FIELDS,
    beam_hybrid_stack_spec,
    validate_expert_weight_format,
)
from megatron.bridge.models.common.nvfp4_grouped_linear import (
    NVFP4ColumnParallelGroupedLinear,
    NVFP4RowParallelGroupedLinear,
    has_packed_experts,
)
from megatron.bridge.models.conversion.model_bridge import _megatron_local_name_to_global
from megatron.bridge.models.conversion.param_mapping import AutoMapping, GatedMLPMapping
from megatron.bridge.peft.dora import DoRA
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.utils.common_utils import extract_expert_number_from_param
from tests.unit_tests.models.beam.test_beam_bridge import BEAM_CFG
from tests.unit_tests.models.common.test_nvfp4_grouped_linear import single_rank_parallel_state  # noqa: F401


pytestmark = pytest.mark.unit

FP8 = torch.float8_e4m3fn


@pytest.fixture
def hf_config():
    cfg = Mock(spec=list(BEAM_CFG.keys()))
    for k, v in BEAM_CFG.items():
        setattr(cfg, k, v)
    return cfg


def _nvfp4_config(**overrides):
    base = dict(
        expert_weight_format="nvfp4",
        num_moe_experts=8,
        moe_grouped_gemm=True,
        expert_tensor_parallel_size=1,
        fp8=None,
        fp4=None,
        moe_use_grouped_tensor=False,
        use_transformer_engine_op_fuser=False,
        add_bias_linear=False,
        moe_virtual_expert_load_balance=False,
        moe_paged_stash=False,
        moe_latent_size=None,
        moe_single_grouped_weight=False,
        moe_mlp_glu_interleave_size=None,
        fine_grained_activation_offloading=False,
        offload_modules=(),
        hidden_size=128,
        moe_ffn_hidden_size=64,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


class TestConfigSwitch:
    def test_field_declared_with_bf16_default(self):
        assert "expert_weight_format" in BEAM_FEATURE_FIELDS
        assert BeamTransformerConfig.__dataclass_fields__["expert_weight_format"].default == "bf16"

    def test_bf16_accepts_everything(self):
        validate_expert_weight_format(SimpleNamespace(expert_weight_format="bf16"))

    @pytest.mark.parametrize(
        "override,match",
        [
            (dict(expert_weight_format="mxfp4"), "must be one of"),
            (dict(num_moe_experts=None), "routed experts"),
            (dict(moe_grouped_gemm=False), "moe_grouped_gemm=True"),
            (dict(expert_tensor_parallel_size=2), "expert_tensor_parallel_size=1"),
            (dict(fp8="hybrid"), "fp8/fp4"),
            (dict(fp4="e2m1"), "fp8/fp4"),
            (dict(moe_use_grouped_tensor=True), "grouped_tensor"),
            (dict(use_transformer_engine_op_fuser=True), "op_fuser"),
            (dict(add_bias_linear=True), "no bias"),
            (dict(moe_virtual_expert_load_balance=True), "virtual_expert"),
            (dict(moe_paged_stash=True), "paged_stash"),
            (dict(moe_latent_size=32), "latent"),
            (dict(moe_single_grouped_weight=True), "single_grouped"),
            (dict(moe_mlp_glu_interleave_size=16), "glu_interleave"),
            (dict(fine_grained_activation_offloading=True, offload_modules=("expert_fc1",)), "offloading"),
            (dict(moe_ffn_hidden_size=40), "divisible by 16"),
        ],
    )
    def test_nvfp4_rejections(self, override, match):
        with pytest.raises(ValueError, match=match):
            validate_expert_weight_format(_nvfp4_config(**override))

    def test_nvfp4_accepts_the_supported_layout(self):
        validate_expert_weight_format(_nvfp4_config())

    def test_model_config_proxies_the_field_to_the_transformer_config(self, hf_config):
        cfg = BeamBridge().hf_config_to_model_config(hf_config)
        assert cfg.transformer.expert_weight_format == "bf16"
        cfg.expert_weight_format = "nvfp4"
        assert cfg.transformer.expert_weight_format == "nvfp4"


def _experts_submodules(spec):
    mlp = spec.submodules.moe_layer.submodules.mlp
    return mlp.keywords["submodules"].experts.keywords["submodules"]


class TestLayerSpec:
    def test_bf16_spec_keeps_te_grouped_linears(self, hf_config):
        cfg = BeamBridge().hf_config_to_model_config(hf_config)
        cfg.finalize()
        grouped = _experts_submodules(beam_hybrid_stack_spec(cfg.transformer))
        assert grouped.linear_fc1 is not NVFP4ColumnParallelGroupedLinear
        assert grouped.linear_fc2 is not NVFP4RowParallelGroupedLinear

    def test_nvfp4_spec_swaps_the_expert_linears(self, hf_config):
        cfg = BeamBridge().hf_config_to_model_config(hf_config)
        cfg.expert_weight_format = "nvfp4"
        cfg.finalize()  # runs validate_beam_config, including the packed-expert checks
        spec = beam_hybrid_stack_spec(cfg.transformer)
        grouped = _experts_submodules(spec)
        assert grouped.linear_fc1 is NVFP4ColumnParallelGroupedLinear
        assert grouped.linear_fc2 is NVFP4RowParallelGroupedLinear
        assert spec.submodules.moe_layer.submodules.mlp.keywords["submodules"].router.__name__ == "BeamTopKRouter"
        # Dense layers are untouched.
        assert "NVFP4" not in repr(spec.submodules.mlp_layer.submodules.mlp)

    def test_nvfp4_spec_rejects_unsupported_layouts(self, hf_config):
        cfg = BeamBridge().hf_config_to_model_config(hf_config)
        cfg.expert_weight_format = "nvfp4"
        cfg.expert_tensor_parallel_size = 2
        with pytest.raises(ValueError, match="expert_tensor_parallel_size=1"):
            cfg.finalize()


class TestMappings:
    def test_registry_resolves_packed_expert_parameters(self, hf_config):
        bridge = BeamBridge()
        bridge.hf_config = hf_config
        registry = bridge.mapping_registry()
        # Beam layer 1 is sparse: attention at decoder.layers.2, MoE at decoder.layers.3.
        fc1 = "decoder.layers.3.mlp.experts.linear_fc1"
        fc2 = "decoder.layers.3.mlp.experts.linear_fc2"
        hf = "model.layers.1.mlp.experts.5"

        codes = registry.megatron_to_hf_lookup(f"{fc1}.weight_packed5")
        assert isinstance(codes, NVFP4PackedGatedMLPMapping) and isinstance(codes, GatedMLPMapping)
        assert codes.hf_param == {"gate": f"{hf}.gate_proj.weight", "up": f"{hf}.up_proj.weight"}
        scales = registry.megatron_to_hf_lookup(f"{fc1}.weight_block_scale5")
        assert isinstance(scales, NVFP4PackedGatedMLPMapping)
        assert scales.hf_param == {"gate": f"{hf}.gate_proj.weight_scale", "up": f"{hf}.up_proj.weight_scale"}
        rows = registry.megatron_to_hf_lookup(f"{fc1}.weight_global_scale5")
        assert isinstance(rows, NVFP4GlobalScaleMapping) and rows.is_expert
        assert rows.hf_param == {"gate": f"{hf}.gate_proj.weight_scale_2", "up": f"{hf}.up_proj.weight_scale_2"}

        assert isinstance(registry.megatron_to_hf_lookup(f"{fc2}.weight_packed5"), NVFP4PackedExpertMapping)
        assert isinstance(registry.megatron_to_hf_lookup(f"{fc2}.weight_packed5"), AutoMapping)
        assert isinstance(registry.megatron_to_hf_lookup(f"{fc2}.weight_block_scale5"), NVFP4PackedExpertMapping)
        assert registry.megatron_to_hf_lookup(f"{fc2}.weight_packed5").hf_param == f"{hf}.down_proj.weight"
        assert registry.megatron_to_hf_lookup(f"{fc2}.weight_block_scale5").hf_param == f"{hf}.down_proj.weight_scale"
        down = registry.megatron_to_hf_lookup(f"{fc2}.weight_global_scale5")
        assert isinstance(down, NVFP4GlobalScaleMapping)
        assert down.hf_param == {"down": f"{hf}.down_proj.weight_scale_2"}

        # The bf16 mappings stay registered: the adapter export resolves its HF base names through them.
        bf16 = registry.megatron_to_hf_lookup(f"{fc1}.weight5")
        assert isinstance(bf16, GatedMLPMapping) and bf16.hf_param["gate"] == f"{hf}.gate_proj.weight"
        assert registry.megatron_to_hf_lookup(f"{fc2}.weight5").hf_param == f"{hf}.down_proj.weight"
        # Dense layers never get packed-expert mappings.
        assert registry.megatron_to_hf_lookup("decoder.layers.1.mlp.linear_fc1.weight_packed0") is None

    def test_six_mappings_per_moe_layer(self):
        mappings = _nvfp4_expert_mappings("decoder.layers.3", "model.layers.1")
        assert len(mappings) == 6
        assert all(".experts.linear_fc" in m.megatron_param for m in mappings)

    def test_global_scale_mapping_expands_and_collapses(self):
        rows = 4
        module = nn.Module()
        module.weight_global_scale0 = nn.Parameter(torch.zeros(2 * rows), requires_grad=False)
        mapping = NVFP4GlobalScaleMapping(
            "mlp.linear_fc1.weight_global_scale3", {"gate": "g.weight_scale_2", "up": "u.weight_scale_2"}
        )
        expanded = mapping.hf_to_megatron({"gate": torch.tensor(0.5), "up": torch.tensor([[0.25]])}, module)
        assert expanded.dtype == torch.float32
        assert torch.equal(expanded, torch.tensor([0.5] * rows + [0.25] * rows))
        exported = mapping.megatron_to_hf(expanded, module)
        assert set(exported) == {"g.weight_scale_2", "u.weight_scale_2"}
        assert exported["g.weight_scale_2"].shape == () and exported["g.weight_scale_2"].item() == 0.5
        assert exported["u.weight_scale_2"].item() == 0.25
        with pytest.raises(ValueError, match="differ"):
            mapping.megatron_to_hf(torch.arange(8.0), module)
        for bad in (torch.tensor(0.0), torch.tensor(float("nan")), torch.ones(2)):
            with pytest.raises(ValueError):
                mapping.hf_to_megatron({"gate": bad, "up": torch.tensor(1.0)}, module)
        with pytest.raises(ValueError, match="ordered dict"):
            NVFP4GlobalScaleMapping("x.weight_global_scale0", "flat.name")

    def test_global_scale_mapping_resolves_wildcards(self):
        mapping = NVFP4GlobalScaleMapping(
            "decoder.layers.*.mlp.experts.linear_fc2.weight_global_scale*",
            {"down": "model.layers.*.mlp.experts.*.down_proj.weight_scale_2"},
        )
        resolved = mapping.resolve(("3", "7"))
        assert isinstance(resolved, NVFP4GlobalScaleMapping)
        assert resolved.megatron_param == "decoder.layers.3.mlp.experts.linear_fc2.weight_global_scale7"
        assert resolved.hf_param == {"down": "model.layers.3.mlp.experts.7.down_proj.weight_scale_2"}

    def test_fp8_hook_passes_nvfp4_scales_through(self):
        scale = torch.tensor([[1.5, 2.0]], dtype=FP8)
        state = {
            "model.layers.0.mlp.experts.0.gate_proj.weight_scale": scale,
            "model.layers.0.mlp.experts.0.gate_proj.weight_scale_2": torch.tensor(0.01),
            "model.layers.0.mlp.experts.0.gate_proj.weight": torch.tensor([[1, 2]], dtype=torch.uint8),
        }
        bridge = BeamBridge()
        out = bridge.maybe_modify_loaded_hf_weight(
            {"gate": "model.layers.0.mlp.experts.0.gate_proj.weight_scale"}, state
        )
        assert out["gate"].dtype == FP8 and torch.equal(out["gate"].view(torch.uint8), scale.view(torch.uint8))
        assert (
            bridge.maybe_modify_loaded_hf_weight("model.layers.0.mlp.experts.0.gate_proj.weight", state).dtype
            == torch.uint8
        )
        # A genuine FP8 weight without its per-channel scale is still rejected.
        state["model.layers.0.self_attn.q_proj.weight"] = scale
        with pytest.raises(ValueError, match="weight_scale is missing"):
            bridge.maybe_modify_loaded_hf_weight("model.layers.0.self_attn.q_proj.weight", state)


class _Group:
    def __init__(self, size, rank):
        self._size, self._rank = size, rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


class TestExpertNumbering:
    @pytest.mark.parametrize(
        "local,expected",
        [
            (
                "decoder.layers.3.mlp.experts.linear_fc1.weight_packed2",
                "decoder.layers.3.mlp.experts.linear_fc1.weight_packed6",
            ),
            (
                "decoder.layers.3.mlp.experts.linear_fc1.weight_block_scale0",
                "decoder.layers.3.mlp.experts.linear_fc1.weight_block_scale4",
            ),
            (
                "decoder.layers.3.mlp.experts.linear_fc2.weight_global_scale3",
                "decoder.layers.3.mlp.experts.linear_fc2.weight_global_scale7",
            ),
            ("decoder.layers.3.mlp.experts.linear_fc2.weight1", "decoder.layers.3.mlp.experts.linear_fc2.weight5"),
            (
                "decoder.layers.3.mlp.experts.linear_fc1.adapter.linear_in.weight",
                "decoder.layers.3.mlp.experts.linear_fc1.adapter.linear_in.weight",
            ),
            (
                "decoder.layers.3.mlp.experts.linear_fc1.weight_quantizer._amax",
                "decoder.layers.3.mlp.experts.linear_fc1.weight_quantizer._amax",
            ),
        ],
    )
    def test_local_to_global_renumbers_packed_parameters(self, local, expected):
        config = SimpleNamespace(num_moe_experts=8)
        with (
            patch("megatron.bridge.models.conversion.model_bridge._get_pp_group", return_value=_Group(1, 0)),
            patch("megatron.bridge.models.conversion.model_bridge._get_ep_group", return_value=_Group(2, 1)),
            # torch.distributed is not initialized here, so size the stub groups directly.
            patch(
                "megatron.bridge.models.conversion.model_bridge.get_pg_size",
                side_effect=lambda group=None: 1 if group is None else group.size(),
            ),
        ):
            assert _megatron_local_name_to_global([nn.Module()], config, local) == expected

    def test_extract_expert_number_from_packed_names(self):
        assert extract_expert_number_from_param("decoder.layers.3.mlp.experts.linear_fc1.weight_packed12") == 12
        assert extract_expert_number_from_param("decoder.layers.3.mlp.experts.linear_fc1.weight_block_scale3") == 3
        assert extract_expert_number_from_param("decoder.layers.3.mlp.experts.linear_fc2.weight_global_scale0") == 0


def _packed_model():
    from tests.unit_tests.models.common.test_nvfp4_grouped_linear import _fc1

    model = nn.Module()
    model.experts = _fc1()
    return model


class _Bf16GroupedLinear(nn.Module):
    """Stand-in for a TE grouped linear: one frozen bf16 ``weight{i}`` per local expert."""

    def __init__(self, num_experts, out_features, in_features, partition_dim):
        super().__init__()
        self.num_gemms = num_experts
        self.tensor_model_parallel = True
        self.partition_dim = partition_dim
        for expert in range(num_experts):
            weight = torch.randn(out_features, in_features, dtype=torch.bfloat16)
            self.register_parameter(f"weight{expert}", nn.Parameter(weight, requires_grad=False))


def _bf16_expert_model(num_experts, quantized_proj):
    """Beam's first MoE layer (``decoder.layers.3``) with bf16 experts, its attention output projection
    (``decoder.layers.2``) quantized by ModelOpt, and a Beam config."""
    from tests.unit_tests.models.common.test_nvfp4_grouped_linear import HIDDEN, INTER

    torch.manual_seed(0)
    experts = nn.Module()
    experts.linear_fc1 = _Bf16GroupedLinear(num_experts, 2 * INTER, HIDDEN, partition_dim=0)
    experts.linear_fc2 = _Bf16GroupedLinear(num_experts, HIDDEN, INTER, partition_dim=1)
    mlp = nn.Module()
    mlp.experts = experts
    moe_layer = nn.Module()
    moe_layer.mlp = mlp
    quantized_proj.tensor_model_parallel = True
    quantized_proj.partition_dim = 1
    attention_layer = nn.Module()
    attention_layer.self_attention = nn.Module()
    attention_layer.self_attention.linear_proj = quantized_proj
    model = nn.Module()
    model.decoder = nn.Module()
    model.decoder.layers = nn.ModuleDict({"2": attention_layer, "3": moe_layer})
    model.config = SimpleNamespace(
        expert_weight_format="bf16",
        num_moe_experts=num_experts,
        pipeline_model_parallel_size=1,
        share_embeddings_and_output_weights=False,
    )
    return model


class TestRefusals:
    def test_full_export_is_refused_for_packed_experts(self):
        model = _packed_model()  # no Beam config: the modules decide
        assert keeps_experts_packed(model) and keeps_experts_packed([model])
        with pytest.raises(NotImplementedError, match="packed"):
            list(BeamBridge().stream_weights_megatron_to_hf(model, hf_pretrained=None))
        with pytest.raises(NotImplementedError, match="packed"):
            list(BeamBridge().stream_weights_megatron_to_hf([model], hf_pretrained=None, merge_adapter_weights=False))

    def test_beam_nvfp4_full_export_refused_on_every_pipeline_stage(self, monkeypatch):
        """A dense-only stage refuses like the expert stage, before the task build's cross-pipeline gather."""
        config = SimpleNamespace(expert_weight_format="nvfp4")
        dense_stage = nn.Module()
        dense_stage.linear = nn.Linear(2, 2)
        dense_stage.config = config
        expert_stage = _packed_model()
        expert_stage.config = config
        assert not has_packed_experts(dense_stage) and has_packed_experts(expert_stage)
        assert keeps_experts_packed([dense_stage]) and keeps_experts_packed([expert_stage])

        def entered_collective(*_args, **_kwargs):
            raise AssertionError("the export entered the cross-pipeline parameter gather")

        monkeypatch.setattr(BeamBridge, "_megatron_global_param_names_all_pp_ranks", entered_collective)
        monkeypatch.setattr(BeamBridge, "build_conversion_tasks", entered_collective)
        bridge = BeamBridge()
        for stage in (dense_stage, expert_stage):
            with pytest.raises(NotImplementedError, match="packed"):
                list(bridge.stream_weights_megatron_to_hf([stage], hf_pretrained=None))
            # The grouped ModelOpt export shares the hook.
            with pytest.raises(NotImplementedError, match="packed"):
                list(bridge._stream_weight_groups_megatron_to_hf([stage], hf_pretrained=None))
        # With bf16 experts the hook lets the base streamer proceed (into the patched task build).
        dense_stage.config = SimpleNamespace(expert_weight_format="bf16")
        with pytest.raises(AssertionError, match="cross-pipeline"):
            list(bridge.stream_weights_megatron_to_hf([dense_stage], hf_pretrained=SimpleNamespace()))

    def test_beam_bf16_grouped_modelopt_export(self, single_rank_parallel_state):
        """Ordinary bf16 Beam experts export through AutoBridge's grouped ModelOpt path (no custom streamer)."""
        mtq = pytest.importorskip("modelopt.torch.quantization")
        pytest.importorskip("modelopt.torch.export.quantized_weight_export")  # what the export plan captures
        try:
            import modelopt.torch.quantization.plugins.megatron  # noqa: F401  (calibration imports it)
        except Exception as error:  # a Transformer Engine stub without nn.Module classes
            pytest.skip(f"ModelOpt's Megatron plugin is unavailable: {error}")
        from transformers import PretrainedConfig

        from megatron.bridge.models.conversion.auto_bridge import AutoBridge
        from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge

        assert BeamBridge.stream_weights_megatron_to_hf is MegatronModelBridge.stream_weights_megatron_to_hf
        num_experts = BEAM_CFG["num_experts"]
        hidden = BEAM_CFG["hidden_size"]
        pretrained = PretrainedConfig()
        pretrained.update(dict(BEAM_CFG))
        proj = mtq.quantize(
            nn.Linear(hidden, hidden, bias=False),
            mtq.FP8_DEFAULT_CFG,
            lambda candidate: candidate(torch.ones(2, hidden)),
        )
        model = _bf16_expert_model(num_experts, proj)
        bridge = AutoBridge(pretrained)
        assert isinstance(bridge._model_bridge, BeamBridge)

        groups = list(bridge.export_hf_weight_groups_modelopt([model], cpu=True, show_progress=False))
        exported = {name: weight for group in groups for name, weight in group}
        experts = model.decoder.layers["3"].mlp.experts
        hf = "model.layers.1.mlp.experts"
        for expert in range(num_experts):
            gate, up = torch.chunk(getattr(experts.linear_fc1, f"weight{expert}"), 2, dim=0)
            assert torch.equal(exported[f"{hf}.{expert}.gate_proj.weight"], gate)
            assert torch.equal(exported[f"{hf}.{expert}.up_proj.weight"], up)
            assert torch.equal(
                exported[f"{hf}.{expert}.down_proj.weight"], getattr(experts.linear_fc2, f"weight{expert}")
            )
        assert exported["model.layers.1.self_attn.o_proj.weight"].dtype == torch.float8_e4m3fn
        assert "model.layers.1.self_attn.o_proj.weight_scale" in exported
        assert len(groups) == 2 * num_experts + 1

    def test_import_validates_the_export_once(self, tmp_path):
        from tests.unit_tests.models.test_nvfp4_quantization_utils import write_nvfp4_export

        model = _packed_model()
        bridge = BeamBridge()
        write_nvfp4_export(tmp_path, quant_algo="FP8", group_size=None)
        hf = SimpleNamespace(model_name_or_path=str(tmp_path))
        with pytest.raises(ValueError, match="quant_algo='FP8'"):
            bridge.build_conversion_tasks(hf, [model])
        write_nvfp4_export(tmp_path)
        with patch.object(
            type(bridge).__mro__[1], "build_conversion_tasks", return_value=["tasks"], autospec=True
        ) as parent:
            assert bridge.build_conversion_tasks(hf, [model]) == ["tasks"]
            assert bridge.build_conversion_tasks(hf, [model]) == ["tasks"]
            assert parent.call_count == 2
        assert bridge._validated_nvfp4_sources == {str(tmp_path)}
        # Non-local sources are checked tensor by tensor during the import instead.
        with patch.object(type(bridge).__mro__[1], "build_conversion_tasks", return_value=[], autospec=True):
            bridge.build_conversion_tasks(SimpleNamespace(model_name_or_path="org/model"), [model])

    def test_bf16_models_skip_the_validation(self, tmp_path):
        model = nn.Module()
        model.linear = nn.Linear(2, 2)
        with patch.object(
            type(BeamBridge()).__mro__[1], "build_conversion_tasks", return_value=[], autospec=True
        ) as parent:
            BeamBridge().build_conversion_tasks(SimpleNamespace(model_name_or_path=str(tmp_path)), [model])
            parent.assert_called_once()

    def test_bf16_models_refuse_an_nvfp4_source(self, tmp_path):
        """bf16 experts cannot start from an NVFP4 export, whatever the source type (no dequantize-on-load)."""
        from megatron.bridge.models.hf_pretrained.state import DictStateSource
        from tests.unit_tests.models.test_nvfp4_quantization_utils import write_nvfp4_export

        model = nn.Module()
        model.linear = nn.Linear(2, 2)
        model.config = SimpleNamespace(expert_weight_format="bf16")
        bridge = BeamBridge()
        state = write_nvfp4_export(tmp_path / "export")
        with pytest.raises(ValueError, match="NVFP4-packed routed experts"):
            bridge.build_conversion_tasks(SimpleNamespace(model_name_or_path=str(tmp_path / "export")), [model])
        # An in-memory source with a Hub-style id is recognized by its tensor names.
        in_memory = SimpleNamespace(
            model_name_or_path="org/model", state=SimpleNamespace(source=DictStateSource(state))
        )
        with pytest.raises(ValueError, match="NVFP4-packed routed experts"):
            bridge.build_conversion_tasks(in_memory, [model])
        bf16_state = write_nvfp4_export(tmp_path / "bf16", quant_algo=None, expert_dtype=torch.bfloat16)
        bf16_source = SimpleNamespace(
            model_name_or_path="org/model", state=SimpleNamespace(source=DictStateSource(bf16_state))
        )
        with patch.object(type(bridge).__mro__[1], "build_conversion_tasks", return_value=[], autospec=True) as parent:
            bridge.build_conversion_tasks(bf16_source, [model])
            parent.assert_called_once()
        # The packed model of a dense-only pipeline stage validates the export like the expert stages.
        with patch.object(type(bridge).__mro__[1], "build_conversion_tasks", return_value=[], autospec=True):
            model.config = SimpleNamespace(expert_weight_format="nvfp4")
            bridge.build_conversion_tasks(SimpleNamespace(model_name_or_path=str(tmp_path / "export")), [model])
            assert bridge._validated_nvfp4_sources == {str(tmp_path / "export")}


def _packed_expert_model(num_experts=2):
    """``decoder.layers.3.mlp.experts.linear_fc{1,2}`` (Beam's first MoE layer) with packed experts and a Beam config."""
    from tests.unit_tests.models.common.test_nvfp4_grouped_linear import _config, _fc1, _fc2

    config = _config(num_moe_experts=num_experts)
    experts = nn.Module()
    experts.linear_fc1 = _fc1(config, num_experts)
    experts.linear_fc2 = _fc2(config, num_experts)
    mlp = nn.Module()
    mlp.experts = experts
    layer = nn.Module()
    layer.mlp = mlp
    model = nn.Module()
    model.decoder = nn.Module()
    model.decoder.layers = nn.ModuleDict({"3": layer})
    model.config = SimpleNamespace(
        expert_weight_format="nvfp4",
        num_moe_experts=num_experts,
        pipeline_model_parallel_size=1,
        share_embeddings_and_output_weights=False,
    )
    return model


def _modelopt_expert_state(num_experts=2, hf_layer=1):
    """ModelOpt NVFP4 tensors of ``num_experts`` routed experts of one HF layer, from random bf16 weights."""
    from megatron.bridge.models.conversion.quantization_utils import quantize_nvfp4_modelopt
    from tests.unit_tests.models.common.test_nvfp4_grouped_linear import HIDDEN, INTER

    torch.manual_seed(1)
    state = {}
    for expert in range(num_experts):
        for projection, (out_dim, in_dim) in (
            ("gate_proj", (INTER, HIDDEN)),
            ("up_proj", (INTER, HIDDEN)),
            ("down_proj", (HIDDEN, INTER)),
        ):
            prefix = f"model.layers.{hf_layer}.mlp.experts.{expert}.{projection}"
            packed, scale, scale_2 = quantize_nvfp4_modelopt(torch.randn(out_dim, in_dim))
            state[f"{prefix}.weight"] = packed
            state[f"{prefix}.weight_scale"] = scale
            state[f"{prefix}.weight_scale_2"] = scale_2
    return state


def _in_memory_source(state, model_name_or_path="org/model"):
    """An HF source with a Hub-style id whose tensors live in memory (never a local directory)."""
    from transformers import PretrainedConfig

    from megatron.bridge.models.hf_pretrained.state import StateDict

    config = PretrainedConfig()
    config.update(dict(BEAM_CFG))
    return SimpleNamespace(model_name_or_path=model_name_or_path, state=StateDict(dict(state)), config=config)


class TestImportValidation:
    def test_beam_nvfp4_import_rejects_wrong_dtype_and_asymmetric_gate_up(self, single_rank_parallel_state, tmp_path):
        """Every expert tensor is checked for dtype and shape before fusion or conversion, for every source type."""
        from tests.unit_tests.models.common.test_nvfp4_grouped_linear import HIDDEN, INTER
        from tests.unit_tests.models.test_nvfp4_quantization_utils import write_nvfp4_export

        hf = "model.layers.1.mlp.experts"
        state = _modelopt_expert_state()
        bridge = BeamBridge()

        # 1. A Hub-style in-memory source loads bit for bit when every tensor has the ModelOpt dtype and shape.
        model = _packed_expert_model()
        bridge.load_weights_hf_to_megatron(_in_memory_source(state), [model])
        experts = model.decoder.layers["3"].mlp.experts
        for expert in range(2):
            fused = torch.cat([state[f"{hf}.{expert}.gate_proj.weight"], state[f"{hf}.{expert}.up_proj.weight"]])
            assert torch.equal(getattr(experts.linear_fc1, f"weight_packed{expert}"), fused)
            assert torch.equal(
                getattr(experts.linear_fc2, f"weight_packed{expert}"), state[f"{hf}.{expert}.down_proj.weight"]
            )
            assert torch.equal(
                getattr(experts.linear_fc1, f"weight_global_scale{expert}"),
                torch.cat(
                    [
                        state[f"{hf}.{expert}.gate_proj.weight_scale_2"].expand(INTER),
                        state[f"{hf}.{expert}.up_proj.weight_scale_2"].expand(INTER),
                    ]
                ),
            )

        # 2. The same source with fp32 codes: previously 1.75 landed as the byte 1; now the import refuses.
        model = _packed_expert_model()
        before = experts_before = getattr(model.decoder.layers["3"].mlp.experts.linear_fc1, "weight_packed0").clone()
        fp32_codes = {**state, f"{hf}.0.gate_proj.weight": torch.full((INTER, HIDDEN // 2), 1.75)}
        with pytest.raises(ValueError, match=r"gate_proj.weight: expected a torch.uint8 tensor.*found torch.float32"):
            bridge.load_weights_hf_to_megatron(_in_memory_source(fp32_codes), [model])
        assert torch.equal(getattr(model.decoder.layers["3"].mlp.experts.linear_fc1, "weight_packed0"), before)
        del experts_before

        # 3. 47 gate rows and 49 up rows still make a 96-row fused tensor; the per-projection shape check refuses.
        gate_47 = state[f"{hf}.0.gate_proj.weight"][:-1]
        up_49 = torch.cat([state[f"{hf}.0.up_proj.weight"], state[f"{hf}.0.up_proj.weight"][:1]])
        assert gate_47.shape[0] + up_49.shape[0] == 2 * INTER
        asymmetric = {**state, f"{hf}.0.gate_proj.weight": gate_47, f"{hf}.0.up_proj.weight": up_49}
        with pytest.raises(ValueError, match=rf"gate_proj.weight: expected shape \({INTER}, {HIDDEN // 2}\)"):
            bridge.load_weights_hf_to_megatron(_in_memory_source(asymmetric), [_packed_expert_model()])

        # 4. Per mapping: block scales, down projections and per-tensor scales are checked the same way.
        bridge.hf_config = _in_memory_source(state).config
        registry = bridge.mapping_registry()
        fc1 = "decoder.layers.3.mlp.experts.linear_fc1"
        fc2 = "decoder.layers.3.mlp.experts.linear_fc2"
        experts = _packed_expert_model().decoder.layers["3"].mlp.experts
        scales = registry.megatron_to_hf_lookup(f"{fc1}.weight_block_scale0")
        good = {"gate": state[f"{hf}.0.gate_proj.weight_scale"], "up": state[f"{hf}.0.up_proj.weight_scale"]}
        assert scales.hf_to_megatron(good, experts.linear_fc1).dtype == FP8
        with pytest.raises(ValueError, match="expected a torch.float8_e4m3fn tensor"):
            scales.hf_to_megatron({**good, "up": good["up"].to(torch.bfloat16)}, experts.linear_fc1)
        down = registry.megatron_to_hf_lookup(f"{fc2}.weight_packed0")
        codes = state[f"{hf}.0.down_proj.weight"]
        assert torch.equal(down.hf_to_megatron(codes, experts.linear_fc2), codes)
        assert torch.equal(down.hf_to_megatron(codes.view(torch.int8), experts.linear_fc2), codes)  # I8 exports
        with pytest.raises(ValueError, match=rf"expected shape \({HIDDEN}, {INTER // 2}\)"):
            down.hf_to_megatron(codes.t().contiguous(), experts.linear_fc2)  # a transposed layout is not guessed
        with pytest.raises(ValueError, match="expected a torch.uint8 tensor"):
            down.hf_to_megatron(codes.to(torch.float32), experts.linear_fc2)
        rows = registry.megatron_to_hf_lookup(f"{fc1}.weight_global_scale0")
        with pytest.raises(ValueError, match="expected the float32 per-tensor scale"):
            rows.hf_to_megatron(
                {"gate": state[f"{hf}.0.gate_proj.weight_scale_2"].to(torch.bfloat16), "up": torch.tensor(1.0)},
                experts.linear_fc1,
            )

        # 5. A local export with the same asymmetry is refused by the header validation before any tensor loads.
        from megatron.bridge.models.conversion.quantization_utils import quantize_nvfp4_modelopt

        packed_47, scale_47, _ = quantize_nvfp4_modelopt(torch.randn(INTER - 1, HIDDEN))
        packed_49, scale_49, _ = quantize_nvfp4_modelopt(torch.randn(INTER + 1, HIDDEN))
        export = write_nvfp4_export(
            tmp_path / "asymmetric",
            tensors={
                "model.layers.0.mlp.experts.0.gate_proj.weight": packed_47,
                "model.layers.0.mlp.experts.0.gate_proj.weight_scale": scale_47,
                "model.layers.0.mlp.experts.0.up_proj.weight": packed_49,
                "model.layers.0.mlp.experts.0.up_proj.weight_scale": scale_49,
            },
        )
        assert export["model.layers.0.mlp.experts.0.gate_proj.weight"].shape[0] == INTER - 1
        with pytest.raises(ValueError, match="gate_proj.weight .* and up_proj.weight .* differ"):
            bridge.build_conversion_tasks(SimpleNamespace(model_name_or_path=str(tmp_path / "asymmetric")), [model])


class TestTrainingConfig:
    @staticmethod
    def _cfg(tmp_path, **overrides):
        from tests.unit_tests.models.test_nvfp4_quantization_utils import write_nvfp4_export

        hf_dir = tmp_path / "export"
        if not hf_dir.exists():
            write_nvfp4_export(hf_dir)
        transformer = SimpleNamespace(
            expert_weight_format="nvfp4",
            expert_tensor_parallel_size=1,
            fp8=None,
            fp4=None,
            bf16=True,
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=8,
        )
        cfg = SimpleNamespace(
            model=SimpleNamespace(transformer=transformer),
            peft=object(),
            ddp=SimpleNamespace(use_megatron_fsdp=False),
            dist=SimpleNamespace(use_torch_fsdp2=False),
            checkpoint=SimpleNamespace(pretrained_checkpoint=str(hf_dir)),
        )
        for key, value in overrides.items():
            owner, _, name = key.rpartition(".")
            setattr(eval(f"cfg.{owner}") if owner else cfg, name, value)
        return cfg

    def test_accepts_the_v1_contract(self, tmp_path):
        ConfigContainer._validate_packed_expert_config(self._cfg(tmp_path))

    def test_bf16_experts_are_unconstrained(self, tmp_path):
        from tests.unit_tests.models.test_nvfp4_quantization_utils import write_nvfp4_export

        bf16_dir = tmp_path / "bf16"
        write_nvfp4_export(bf16_dir, quant_algo=None, expert_dtype=torch.bfloat16)
        for pretrained in (str(bf16_dir), None):
            cfg = self._cfg(
                tmp_path,
                **{
                    "model.transformer.expert_weight_format": "bf16",
                    "peft": None,
                    "checkpoint.pretrained_checkpoint": pretrained,
                },
            )
            ConfigContainer._validate_packed_expert_config(cfg)
        # Models without the Beam field are untouched.
        del cfg.model.transformer.expert_weight_format
        ConfigContainer._validate_packed_expert_config(cfg)

    def test_bf16_experts_refuse_an_nvfp4_export(self, tmp_path):
        """The bf16 control arm cannot run against the NVFP4 export (no dequantize-on-load)."""
        cfg = self._cfg(tmp_path, **{"model.transformer.expert_weight_format": "bf16", "peft": None})
        with pytest.raises(ValueError, match="is an NVFP4 export"):
            ConfigContainer._validate_packed_expert_config(cfg)

    @pytest.mark.parametrize(
        "override,match",
        [
            ({"peft": None}, "requires a PEFT config"),
            ({"peft": DoRA()}, "does not support DoRA"),
            ({"ddp.use_megatron_fsdp": True}, "plain DDP"),
            ({"dist.use_torch_fsdp2": True}, "plain DDP"),
            ({"model.transformer.expert_tensor_parallel_size": 2}, "expert_tensor_parallel_size=1"),
            ({"model.transformer.fp8": "hybrid"}, "fp8/fp4"),
            ({"model.transformer.bf16": False}, "bf16"),
            ({"checkpoint.pretrained_checkpoint": None}, "HuggingFace directory"),
        ],
    )
    def test_rejections(self, tmp_path, override, match):
        with pytest.raises(ValueError, match=match):
            ConfigContainer._validate_packed_expert_config(self._cfg(tmp_path, **override))

    def test_replica_warning_follows_the_expert_grid(self, tmp_path, monkeypatch):
        """Replicas come from the expert grid (ETP x EP x PP), not from the dense data-parallel size."""
        import megatron.bridge.training.config as config_module

        warnings_seen: list[str] = []
        monkeypatch.setattr(config_module, "warn_rank_0", warnings_seen.append)

        def check(world_size, **layout):
            warnings_seen.clear()
            monkeypatch.setattr(config_module, "get_world_size_safe", lambda: world_size)
            overrides = {f"model.transformer.{name}": value for name, value in layout.items()}
            ConfigContainer._validate_packed_expert_config(self._cfg(tmp_path, **overrides))
            return warnings_seen

        # 16 ranks, TP2, EP8, ETP1, PP1: the dense DP size equals EP, yet every expert has two replicas.
        assert len(check(16, tensor_model_parallel_size=2, expert_model_parallel_size=8)) == 1
        assert "replicated on 2 expert-data-parallel ranks" in warnings_seen[0]
        assert "expert_model_parallel_size=8" in warnings_seen[0]
        # EP spanning the ranks of each pipeline stage: no replica.
        assert check(8, expert_model_parallel_size=8) == []
        assert check(32, expert_model_parallel_size=32) == []
        assert check(32, expert_model_parallel_size=16, pipeline_model_parallel_size=2) == []
        # Pipeline stages count once: 32 ranks, EP8, PP2 leave two replicas.
        assert "replicated on 2" in check(32, expert_model_parallel_size=8, pipeline_model_parallel_size=2)[0]
        # A world size the expert grid does not divide is left to Megatron-Core's own check.
        assert check(12, expert_model_parallel_size=8) == []

    def test_megatron_checkpoint_as_base_is_rejected(self, tmp_path):
        megatron_dir = tmp_path / "iter_0000010"
        megatron_dir.mkdir()
        with pytest.raises(ValueError, match="HuggingFace directory"):
            ConfigContainer._validate_packed_expert_config(
                self._cfg(tmp_path, **{"checkpoint.pretrained_checkpoint": str(megatron_dir)})
            )


# ---------------------------------------------------------------------------
# End to end on one GPU: build a tiny Beam with packed experts, load a synthetic ModelOpt export bit for bit,
# match the logits of a bf16 Beam holding the dequantized experts, train per-expert LoRA on top, save the adapter.
# ---------------------------------------------------------------------------


def _write_hf_checkpoint(directory, hf_config_dict, state, *, nvfp4: bool):
    import json

    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(directory / "model.safetensors"))
    (directory / "config.json").write_text(json.dumps(hf_config_dict))
    if nvfp4:
        (directory / "hf_quant_config.json").write_text(
            json.dumps({"producer": {"name": "test"}, "quantization": {"quant_algo": "NVFP4", "group_size": 16}})
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA model construction (Transformer Engine)")
def test_end_to_end_packed_experts_on_one_gpu(tmp_path):
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from transformers import AutoConfig

    from megatron.bridge.models.beam.beam_builder import BeamModelBuilder
    from megatron.bridge.models.conversion.auto_bridge import AutoBridge
    from megatron.bridge.models.conversion.quantization_utils import dequantize_nvfp4, quantize_nvfp4_modelopt
    from megatron.bridge.peft.lora import LoRA
    from megatron.bridge.peft.utils import GroupedExpertLinearAdapter
    from tests.unit_tests.models.beam.test_beam_bridge import _model_parallel_context

    hf_config_dict = {k: v for k, v in BEAM_CFG.items() if k != "default_theta"}
    hf_config_dict["torch_dtype"] = "bfloat16"
    expert_re = re.compile(r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")

    teardown = _model_parallel_context()
    try:
        model_parallel_cuda_manual_seed(42)
        groups = ProcessGroupCollection.use_mpu_process_groups()

        def build(hf_dir, expert_weight_format):
            bridge = AutoBridge.from_hf_pretrained(str(hf_dir))
            cfg = bridge.get_model_config()
            cfg.expert_weight_format = expert_weight_format
            cfg.gradient_accumulation_fusion = False
            cfg.bf16 = True
            cfg.params_dtype = torch.bfloat16
            cfg.finalize()
            return bridge, BeamModelBuilder(cfg).build_model(groups)

        # 1. A randomly initialized bf16 Beam provides the full HF state (attention, norms, router, dense MLP, experts).
        #    The export runs through a configuration-only bridge: a directory without weights has no state to order by.
        config_only = tmp_path / "config_only"
        config_only.mkdir()
        (config_only / "config.json").write_text(__import__("json").dumps(hf_config_dict))
        _, reference = build(config_only, "bf16")
        config_bridge = AutoBridge.from_hf_config(AutoConfig.from_pretrained(str(config_only)))
        bf16_state = {
            name: tensor.detach().cpu()
            for name, tensor in config_bridge.export_hf_weights([reference], show_progress=False)
        }
        assert any(expert_re.match(name) for name in bf16_state)

        # 2. The experts-only NVFP4 export: ModelOpt per-tensor scales per projection, everything else bf16.
        nvfp4_state, dequantized_state = {}, {}
        for name, tensor in bf16_state.items():
            if expert_re.match(name):
                packed, scale, scale_2 = quantize_nvfp4_modelopt(tensor.float())
                nvfp4_state[name] = packed
                nvfp4_state[name[: -len(".weight")] + ".weight_scale"] = scale
                nvfp4_state[name[: -len(".weight")] + ".weight_scale_2"] = scale_2
                dequantized_state[name] = dequantize_nvfp4(
                    packed, scale, scale_2.expand(packed.shape[0]), dtype=torch.bfloat16
                )
            else:
                nvfp4_state[name] = tensor
                dequantized_state[name] = tensor
        _write_hf_checkpoint(tmp_path / "nvfp4", hf_config_dict, nvfp4_state, nvfp4=True)
        _write_hf_checkpoint(tmp_path / "dequantized", hf_config_dict, dequantized_state, nvfp4=False)

        # 3. The packed model loads the export bit for bit.
        bridge, model = build(tmp_path / "nvfp4", "nvfp4")
        assert has_packed_experts(model)
        bridge.load_hf_weights([model])
        inter = BEAM_CFG["moe_intermediate_size"]
        for name, module in model.named_modules():
            if not isinstance(module, (NVFP4ColumnParallelGroupedLinear, NVFP4RowParallelGroupedLinear)):
                continue
            layer = int(name.split("decoder.layers.")[1].split(".")[0])
            hf_layer = f"model.layers.{(layer - 1) // 2}.mlp.experts"
            for expert in range(module.num_gemms):
                if module.parallel_mode == "column":
                    parts = [f"{hf_layer}.{expert}.gate_proj", f"{hf_layer}.{expert}.up_proj"]
                else:
                    parts = [f"{hf_layer}.{expert}.down_proj"]
                codes = torch.cat([nvfp4_state[f"{p}.weight"] for p in parts]).to(module.weight_packed0.device)
                scales = torch.cat([nvfp4_state[f"{p}.weight_scale"] for p in parts]).to(codes.device)
                rows = torch.cat(
                    [
                        nvfp4_state[f"{p}.weight_scale_2"].expand(inter if len(parts) == 2 else codes.shape[0])
                        for p in parts
                    ]
                ).to(codes.device)
                assert torch.equal(getattr(module, f"weight_packed{expert}"), codes)
                assert torch.equal(
                    getattr(module, f"weight_block_scale{expert}").view(torch.uint8), scales.view(torch.uint8)
                )
                assert torch.equal(getattr(module, f"weight_global_scale{expert}"), rows)
                assert getattr(module, f"weight_block_scale{expert}").dtype == FP8

        # 4. Same logits as a bf16 Beam holding the dequantized experts (identical GEMM operands).
        bridge_dq, dequantized = build(tmp_path / "dequantized", "bf16")
        bridge_dq.load_hf_weights([dequantized])
        torch.manual_seed(0)
        tokens = torch.randint(0, BEAM_CFG["vocab_size"], (2, 16), device="cuda")
        position_ids = torch.arange(16, device="cuda").unsqueeze(0).expand(2, -1)
        attention_mask = None
        with torch.no_grad():
            packed_logits = model(tokens, position_ids, attention_mask).float()
            reference_logits = dequantized(tokens, position_ids, attention_mask).float()
        torch.testing.assert_close(packed_logits, reference_logits, rtol=2e-2, atol=2e-2)
        assert not torch.isnan(packed_logits).any()

        # 5. Per-expert LoRA trains on top; the packed base stays frozen.
        lora = LoRA(
            target_modules=["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"],
            dim=4,
            alpha=8,
            share_expert_adapters=False,
        )
        model = lora([model], training=True)[0]
        adapters = [m for m in model.modules() if isinstance(m, GroupedExpertLinearAdapter)]
        assert adapters and all(a.linear_in.weight.dtype == torch.bfloat16 for a in adapters)
        loss = model(tokens, position_ids, attention_mask).float().logsumexp(-1).mean()
        loss.backward()
        assert all(a.linear_in.weight.grad is not None for a in adapters)
        for _, module in model.named_modules():
            if isinstance(module, (NVFP4ColumnParallelGroupedLinear, NVFP4RowParallelGroupedLinear)):
                assert all(p.grad is None and not p.requires_grad for p in module.parameters())

        # 6. Adapter-only export works and names the ModelOpt base tensors; full exports are refused.
        bridge.save_hf_adapter([model], tmp_path / "adapter", peft_config=lora, show_progress=False)
        from safetensors.torch import load_file

        adapter_state = load_file(str(tmp_path / "adapter" / "adapter_model.safetensors"))
        expert_keys = [k for k in adapter_state if ".experts." in k]
        assert any(k.endswith("gate_proj.lora_A.weight") for k in expert_keys)
        assert any(k.endswith("down_proj.lora_B.weight") for k in expert_keys)
        with pytest.raises(NotImplementedError, match="packed"):
            list(bridge.export_hf_weights([model], show_progress=False))
        with pytest.raises(NotImplementedError, match="packed"):
            bridge.save_hf_weights([model], tmp_path / "merged", show_progress=False)
        assert not (tmp_path / "merged").exists() or not any((tmp_path / "merged").iterdir())
    finally:
        teardown()
