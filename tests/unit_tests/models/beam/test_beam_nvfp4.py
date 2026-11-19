"""Beam with NVFP4-resident experts: config switch, layer spec, ModelOpt mappings, refusals."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from megatron.bridge.models.beam.beam_bridge import BeamBridge, _nvfp4_expert_mappings
from megatron.bridge.models.beam.beam_config import BeamTransformerConfig
from megatron.bridge.models.beam.beam_mappings import NVFP4GlobalScaleMapping
from megatron.bridge.models.beam.modeling_beam import (
    BEAM_FEATURE_FIELDS,
    beam_hybrid_stack_spec,
    validate_expert_weight_format,
)
from megatron.bridge.models.common.nvfp4_grouped_linear import (
    NVFP4ColumnParallelGroupedLinear,
    NVFP4RowParallelGroupedLinear,
)
from megatron.bridge.models.conversion.model_bridge import _megatron_local_name_to_global
from megatron.bridge.models.conversion.param_mapping import AutoMapping, GatedMLPMapping
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.utils.common_utils import extract_expert_number_from_param
from tests.unit_tests.models.beam.test_beam_bridge import BEAM_CFG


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
        assert isinstance(codes, GatedMLPMapping)
        assert codes.hf_param == {"gate": f"{hf}.gate_proj.weight", "up": f"{hf}.up_proj.weight"}
        scales = registry.megatron_to_hf_lookup(f"{fc1}.weight_block_scale5")
        assert isinstance(scales, GatedMLPMapping)
        assert scales.hf_param == {"gate": f"{hf}.gate_proj.weight_scale", "up": f"{hf}.up_proj.weight_scale"}
        rows = registry.megatron_to_hf_lookup(f"{fc1}.weight_global_scale5")
        assert isinstance(rows, NVFP4GlobalScaleMapping) and rows.is_expert
        assert rows.hf_param == {"gate": f"{hf}.gate_proj.weight_scale_2", "up": f"{hf}.up_proj.weight_scale_2"}

        assert isinstance(registry.megatron_to_hf_lookup(f"{fc2}.weight_packed5"), AutoMapping)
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


class TestRefusals:
    def test_full_export_is_refused_for_packed_experts(self):
        model = _packed_model()
        with pytest.raises(NotImplementedError, match="packed"):
            list(BeamBridge().stream_weights_megatron_to_hf(model, hf_pretrained=None))
        with pytest.raises(NotImplementedError, match="packed"):
            list(BeamBridge().stream_weights_megatron_to_hf([model], hf_pretrained=None, merge_adapter_weights=False))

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
        cfg = self._cfg(tmp_path, **{"model.transformer.expert_weight_format": "bf16", "peft": None})
        ConfigContainer._validate_packed_expert_config(cfg)

    @pytest.mark.parametrize(
        "override,match",
        [
            ({"peft": None}, "requires a PEFT config"),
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

    def test_megatron_checkpoint_as_base_is_rejected(self, tmp_path):
        megatron_dir = tmp_path / "iter_0000010"
        megatron_dir.mkdir()
        with pytest.raises(ValueError, match="HuggingFace directory"):
            ConfigContainer._validate_packed_expert_config(
                self._cfg(tmp_path, **{"checkpoint.pretrained_checkpoint": str(megatron_dir)})
            )
