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

import inspect
import re
import warnings
from dataclasses import dataclass, fields
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.models.gpt import GPTModel
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.transformer import ModuleSpec
from megatron.core.transformer.dot_product_attention import DotProductAttention
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from transformers import DeepseekV3Config, Qwen2Config

import megatron.bridge.models  # noqa: F401  (registers every model-family bridge)
from megatron.bridge.models.common.base import ModelConfig
from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge, ModelConfigNotSupportedError
from megatron.bridge.models.gpt.gpt_builder import GPTModelBuilder
from megatron.bridge.models.gpt.model_config import BridgeGPTMLAModelConfig, BridgeGPTModelConfig
from megatron.bridge.models.llama.llama_bridge import LlamaBridge
from megatron.bridge.models.muse_glimmer.muse_glimmer_bridge import MuseGlimmerBridge
from megatron.bridge.models.qwen.qwen2_bridge import Qwen2Bridge
from megatron.bridge.models.qwen.qwen3_bridge import Qwen3Bridge
from megatron.bridge.models.transformer_config import MLATransformerConfig, TransformerConfig
from megatron.bridge.training.utils.omegaconf_utils import process_config_with_overrides


pytestmark = pytest.mark.unit


def _make_model_config() -> BridgeGPTModelConfig:
    transformer = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        transformer_impl="local",
        use_cpu_initialization=True,
        activation_func=F.silu,
    )
    return BridgeGPTModelConfig(
        transformer=transformer,
        vocab_size=256,
        seq_length=128,
        position_embedding_type="rope",
    )


def test_flat_assignment_routes_to_declared_field_owner() -> None:
    config = _make_model_config()

    config.hidden_size = 256
    config.rotary_base = 500_000

    assert config.transformer.hidden_size == 256
    assert "hidden_size" not in config.__dict__
    assert config.rotary_base == 500_000
    assert "rotary_base" in config.__dict__

    with pytest.raises(AttributeError, match="declares a field"):
        config.phantom_override = True


def test_model_config_round_trip_restores_runtime_activation() -> None:
    config = _make_model_config()

    serialized = config.as_dict()
    restored = ModelConfig.from_dict(serialized)

    assert serialized["transformer"]["activation_func"] == "silu"
    assert isinstance(restored, BridgeGPTModelConfig)
    assert restored.transformer.activation_func == "silu"
    assert restored.get_builder_cls().__name__ == "GPTModelBuilder"

    restored.finalize()
    assert restored.transformer.activation_func is F.silu


def test_bridge_model_config_from_dict_restores_activation_immediately() -> None:
    restored = BridgeGPTModelConfig.from_dict(_make_model_config().as_dict())

    assert restored.transformer.activation_func is F.silu


def test_model_config_rejects_unregistered_activation() -> None:
    config = _make_model_config()
    config.transformer.activation_func = lambda value: value

    with pytest.raises(ValueError, match="Cannot serialize unregistered activation"):
        config.as_dict()


def test_model_config_mapping_rejects_unknown_fields() -> None:
    with pytest.raises(ValueError, match="phantom_field"):
        LlamaBridge._partition_model_config_kwargs(
            {"phantom_field": True},
            BridgeGPTModelConfig,
            TransformerConfig,
        )


def test_model_config_class_selects_nested_transformer_type(monkeypatch: pytest.MonkeyPatch) -> None:
    @dataclass
    class SpecializedTransformerConfig(TransformerConfig):
        specialized_field: bool = False

    class SpecializedModelConfig(BridgeGPTModelConfig):
        transformer_config_class = SpecializedTransformerConfig

    class SpecializedBridge(LlamaBridge):
        MODEL_CONFIG_CLASS = SpecializedModelConfig

    bridge = SpecializedBridge()
    monkeypatch.setattr(
        bridge,
        "hf_config_to_model_config_kwargs",
        lambda _hf_config: {
            "num_layers": 2,
            "hidden_size": 128,
            "num_attention_heads": 4,
            "ffn_hidden_size": 256,
            "activation_func": F.silu,
            "specialized_field": True,
            "vocab_size": 256,
        },
    )

    model_config = bridge.hf_config_to_model_config(object())

    assert isinstance(model_config, SpecializedModelConfig)
    assert isinstance(model_config.transformer, SpecializedTransformerConfig)
    assert model_config.specialized_field is True


def _bridge_subclasses(bridge_class: type[MegatronModelBridge]) -> set[type[MegatronModelBridge]]:
    subclasses = set(bridge_class.__subclasses__())
    return subclasses.union(*(_bridge_subclasses(subclass) for subclass in subclasses))


def _all_bridge_classes() -> list[type[MegatronModelBridge]]:
    """Return every bridge class registered by importing ``megatron.bridge.models``."""
    return sorted(
        (
            bridge_class
            for bridge_class in _bridge_subclasses(MegatronModelBridge)
            if bridge_class.__module__.startswith("megatron.bridge.")
        ),
        key=lambda bridge_class: bridge_class.__name__,
    )


def _has_model_config_mapping(bridge_class: type[MegatronModelBridge]) -> bool:
    return (
        bridge_class.hf_config_to_model_config_kwargs is not MegatronModelBridge.hf_config_to_model_config_kwargs
        or bridge_class.hf_config_to_model_config is not MegatronModelBridge.hf_config_to_model_config
    )


def test_model_config_is_opt_in_per_family() -> None:
    assert MegatronModelBridge.MODEL_CONFIG_CLASS is None
    assert MegatronModelBridge.USE_MODEL_CONFIG_FOR_CONVERSION is False
    for bridge_class in (LlamaBridge, Qwen3Bridge):
        assert bridge_class.__dict__["MODEL_CONFIG_CLASS"] is BridgeGPTModelConfig
        assert bridge_class.__dict__["USE_MODEL_CONFIG_FOR_CONVERSION"] is True
    assert MuseGlimmerBridge.__dict__["MODEL_CONFIG_CLASS"] is not None
    assert BridgeGPTModelConfig.transformer_config_class is TransformerConfig
    assert not hasattr(MegatronModelBridge, "TRANSFORMER_CONFIG_CLASS")


def test_bridge_subclass_inherits_model_config_opt_in() -> None:
    class DerivedBridge(LlamaBridge):
        pass

    assert DerivedBridge.MODEL_CONFIG_CLASS is BridgeGPTModelConfig


@pytest.mark.parametrize("bridge_class", _all_bridge_classes(), ids=lambda bridge_class: bridge_class.__name__)
def test_bridge_can_explicitly_disable_model_config(bridge_class: type[MegatronModelBridge]) -> None:
    if bridge_class.MODEL_CONFIG_CLASS is None:
        # Unmigrated family: the builder path is rejected instead of returning generic defaults.
        assert not _has_model_config_mapping(bridge_class)
        assert bridge_class.USE_MODEL_CONFIG_FOR_CONVERSION is False
        with pytest.raises(ModelConfigNotSupportedError, match=f"{bridge_class.__name__}.*to_megatron_provider"):
            bridge_class().hf_config_to_model_config(object())
    else:
        # Opted-in family: it must map its Hugging Face config for the builder path.
        assert _has_model_config_mapping(bridge_class)

    # A bridge that replaces hf_config_to_model_config() wholesale does not read MODEL_CONFIG_CLASS.
    if bridge_class.hf_config_to_model_config is MegatronModelBridge.hf_config_to_model_config:

        class UnsupportedBridge(bridge_class):
            MODEL_CONFIG_CLASS = None

        with pytest.raises(ModelConfigNotSupportedError, match="UnsupportedBridge.*to_megatron_provider"):
            UnsupportedBridge().hf_config_to_model_config(object())


def test_unmigrated_bridge_keeps_provider_without_warning() -> None:
    hf_config = Qwen2Config(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=256,
    )

    class UnmigratedQwen2Bridge(Qwen2Bridge):
        MODEL_CONFIG_CLASS = None

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        provider = UnmigratedQwen2Bridge().provider_bridge(Mock(config=hf_config))

    assert provider.position_embedding_type == "rope"
    assert provider.add_qkv_bias is True
    assert provider.add_bias_linear is False


@pytest.mark.skipif(
    "logit_dtype" not in inspect.signature(GPTModel).parameters,
    reason="Installed MCore predates logit_dtype",
)
@patch("megatron.training.models.gpt.GPTModel")
def test_requested_logit_dtype_reaches_new_mcore_builder(mock_model) -> None:
    config = _make_model_config()
    config.logit_dtype = torch.float32
    config.transformer_layer_spec = ModuleSpec(module=object)
    pg_collection = Mock()

    GPTModelBuilder(config).build_model(pg_collection, pre_process=True, post_process=True)

    assert mock_model.call_args.kwargs["logit_dtype"] is torch.float32


@pytest.mark.skipif(
    "logit_dtype" in inspect.signature(GPTModel).parameters,
    reason="Installed MCore supports logit_dtype",
)
def test_requested_logit_dtype_fails_before_old_mcore_builder() -> None:
    config = _make_model_config()
    config.logit_dtype = torch.float32

    with pytest.raises(RuntimeError, match="Megatron-LM PR #6252"):
        GPTModelBuilder(config).build_model(Mock(), pre_process=True, post_process=True)


class TestGPTBuilderLocalAttentionBackend:
    """Tests that GPTModelBuilder applies the local attention backend to every layer spec."""

    @staticmethod
    def _make_moe_model_config(
        attention_backend: AttnBackend, num_moe_experts: int | None = 2
    ) -> BridgeGPTModelConfig:
        transformer = TransformerConfig(
            num_layers=2,
            hidden_size=128,
            num_attention_heads=4,
            ffn_hidden_size=256,
            num_moe_experts=num_moe_experts,
            moe_router_topk=1 if num_moe_experts else 2,
            use_cpu_initialization=True,
            activation_func=F.silu,
            attention_backend=attention_backend,
        )
        return BridgeGPTModelConfig(transformer=transformer, vocab_size=256, seq_length=128)

    @staticmethod
    def _core_attention_per_layer(mock_model) -> list[type]:
        block_spec = mock_model.call_args.kwargs["transformer_layer_spec"]
        return [layer.submodules.self_attention.submodules.core_attention for layer in block_spec.layer_specs]

    @patch("megatron.core.parallel_state.get_pipeline_model_parallel_rank", return_value=0)
    @patch("megatron.training.models.gpt.GPTModel")
    def test_local_backend_reaches_every_layer_of_default_moe_block_spec(self, mock_model, _pp_rank) -> None:
        config = self._make_moe_model_config(AttnBackend.local)

        GPTModelBuilder(config).build_model(Mock(), pre_process=True, post_process=True)

        assert self._core_attention_per_layer(mock_model) == [DotProductAttention, DotProductAttention]
        assert config.transformer_layer_spec is None

    @patch("megatron.training.models.gpt.GPTModel")
    def test_local_backend_on_callable_block_spec_keeps_custom_attention(self, mock_model) -> None:
        config = self._make_moe_model_config(AttnBackend.local)
        custom_attention = type("CustomTEDotProductAttention", (TEDotProductAttention,), {})
        calls = []

        def block_spec(model_config, vp_stage=None):
            calls.append(vp_stage)
            layer = get_gpt_layer_with_transformer_engine_spec(num_experts=2)
            custom_layer = get_gpt_layer_with_transformer_engine_spec(num_experts=2)
            custom_layer.submodules.self_attention.submodules.core_attention = custom_attention
            return TransformerBlockSubmodules(layer_specs=[layer, custom_layer])

        config.transformer_layer_spec = block_spec

        GPTModelBuilder(config).build_model(Mock(), pre_process=True, post_process=True, vp_stage=0)

        assert calls == [0]
        assert self._core_attention_per_layer(mock_model) == [DotProductAttention, custom_attention]
        assert config.transformer_layer_spec is block_spec

    @patch("megatron.training.models.gpt.GPTModel")
    def test_local_backend_on_dense_layer_spec_uses_local_attention(self, mock_model) -> None:
        config = self._make_moe_model_config(AttnBackend.local, num_moe_experts=None)

        GPTModelBuilder(config).build_model(Mock(), pre_process=True, post_process=True)

        layer_spec = mock_model.call_args.kwargs["transformer_layer_spec"]
        assert layer_spec.submodules.self_attention.submodules.core_attention is DotProductAttention
        assert config.transformer_layer_spec is None

    @patch("megatron.core.parallel_state.get_pipeline_model_parallel_rank", return_value=0)
    @patch("megatron.training.models.gpt.GPTModel")
    def test_non_local_backend_keeps_te_attention_in_moe_block_spec(self, mock_model, _pp_rank) -> None:
        config = self._make_moe_model_config(AttnBackend.auto)

        GPTModelBuilder(config).build_model(Mock(), pre_process=True, post_process=True)

        assert self._core_attention_per_layer(mock_model) == [TEDotProductAttention, TEDotProductAttention]


def _mla_transformer(**kwargs) -> MLATransformerConfig:
    values = dict(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        activation_func=F.silu,
        q_lora_rank=None,
        kv_lora_rank=32,
        qk_head_dim=16,
        qk_pos_emb_head_dim=16,
        v_head_dim=16,
    )
    values.update(kwargs)
    return MLATransformerConfig(**values)


def _make_mla_model_config(**kwargs) -> BridgeGPTMLAModelConfig:
    values = dict(
        transformer=_mla_transformer(),
        vocab_size=256,
        seq_length=128,
        position_embedding_type="rope",
        rotary_base=50_000.0,
    )
    values.update(kwargs)
    return BridgeGPTMLAModelConfig(**values)


class _GPTMLABridge(MegatronModelBridge):
    """A builder-only MLA bridge: no legacy MLA provider selects the MLA rope fields."""

    MODEL_CONFIG_CLASS = BridgeGPTMLAModelConfig

    def mapping_registry(self) -> MegatronMappingRegistry:
        return MegatronMappingRegistry()


def _deepseek_v3_config(**kwargs) -> DeepseekV3Config:
    values = dict(
        num_hidden_layers=2,
        hidden_size=128,
        intermediate_size=256,
        moe_intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        vocab_size=256,
        rope_theta=50_000.0,
        rope_scaling={
            "type": "yarn",
            "factor": 40,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 4096,
        },
    )
    values.update(kwargs)
    return DeepseekV3Config(**values)


class TestGPTMLAModelConfig:
    def test_rotary_settings_are_stored_only_on_the_mla_transformer(self) -> None:
        """MLA attention reads rotary_base and rotary_percent from the transformer config, which alone stores them."""
        config = _make_mla_model_config(rotary_percent=0.5)

        assert BridgeGPTMLAModelConfig.transformer_config_class is MLATransformerConfig
        assert {"rotary_base", "rotary_percent"}.isdisjoint(field.name for field in fields(config))
        assert config.transformer.rotary_base == 50_000.0
        assert config.transformer.rotary_percent == 0.5

        config.rotary_base = 20_000.0
        assert config.transformer.rotary_base == 20_000.0
        assert "rotary_base" not in config.__dict__

        serialized = config.as_dict()
        assert {"rotary_base", "rotary_percent"}.isdisjoint(serialized)
        assert serialized["transformer"]["rotary_base"] == 20_000.0
        assert serialized["transformer"]["rotary_percent"] == 0.5

    def test_constructor_rejects_conflicting_rotary_values(self) -> None:
        message = re.escape("rotary_base=50000.0 conflicts with transformer.rotary_base=20000.0")

        with pytest.raises(ValueError, match=message):
            _make_mla_model_config(transformer=_mla_transformer(rotary_base=20_000.0))

    def test_round_trip_restores_the_mla_transformer(self) -> None:
        restored = BridgeGPTMLAModelConfig.from_dict(_make_mla_model_config().as_dict())

        assert isinstance(restored, BridgeGPTMLAModelConfig)
        assert isinstance(restored.transformer, MLATransformerConfig)
        assert restored.rotary_base == restored.transformer.rotary_base == 50_000.0
        assert restored.q_lora_rank is None
        assert restored.kv_lora_rank == 32
        assert restored.transformer.activation_func is F.silu
        assert restored.get_builder_cls() is GPTModelBuilder

    def test_cli_overrides_reach_the_mla_transformer(self) -> None:
        @dataclass
        class _Root:
            model: BridgeGPTMLAModelConfig

        root = _Root(model=_make_mla_model_config())

        process_config_with_overrides(root, cli_overrides=["model.rotary_base=20000.0", "model.kv_lora_rank=64"])

        assert root.model.transformer.rotary_base == 20_000.0
        assert root.model.kv_lora_rank == 64

    @patch("megatron.training.models.gpt.GPTModel")
    def test_gpt_builder_passes_the_transformer_rotary_settings(self, mock_model) -> None:
        config = _make_mla_model_config(rotary_percent=0.5)
        config.transformer_layer_spec = ModuleSpec(module=object)
        config.finalize()

        GPTModelBuilder(config).build_model(Mock(), pre_process=True, post_process=True)

        kwargs = mock_model.call_args.kwargs
        assert kwargs["config"] is config.transformer
        assert kwargs["rotary_base"] == 50_000.0
        assert kwargs["rotary_percent"] == 0.5

    def test_bridge_maps_mla_rope_fields_from_the_model_config(self) -> None:
        """The MLA model config, not a legacy MLA provider, selects the MLA rope fields."""
        model_config = _GPTMLABridge().hf_config_to_model_config(_deepseek_v3_config())

        assert isinstance(model_config, BridgeGPTMLAModelConfig)
        assert model_config.position_embedding_type == "rope"
        assert model_config.transformer.rotary_base == 50_000.0
        assert model_config.rotary_scaling_factor == 40
        assert model_config.original_max_position_embeddings == 4096
        assert model_config.mscale_all_dim == 1.0
        assert model_config.q_lora_rank == 32


@pytest.mark.parametrize(
    ("use_te_activation_func", "use_te_op_fuser", "expected"),
    [
        (True, False, True),
        (False, False, False),
        # TEFusedMLP builds its own TE activation op and does not accept a TE activation module.
        (True, True, False),
    ],
)
def test_gpt_builder_te_layer_spec_forwards_use_te_activation_func(
    use_te_activation_func: bool, use_te_op_fuser: bool, expected: bool
) -> None:
    """The builder's TE layer spec must pass use_te_activation_func to the MCore spec builder."""
    from megatron.bridge.models.gpt import gpt_builder

    transformer = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        use_cpu_initialization=True,
        activation_func=F.silu,
        gated_linear_unit=True,
        use_te_activation_func=use_te_activation_func,
        bias_activation_fusion=False,
        use_transformer_engine_op_fuser=use_te_op_fuser,
    )
    config = BridgeGPTModelConfig(
        transformer=transformer,
        vocab_size=256,
        seq_length=128,
        position_embedding_type="rope",
    )
    captured: dict = {}

    def fake_spec(
        num_experts=None,
        moe_grouped_gemm=False,
        qk_layernorm=False,
        fp8=False,
        use_te_op_fuser=False,
        use_te_activation_func=False,
    ):
        captured["use_te_op_fuser"] = use_te_op_fuser
        captured["use_te_activation_func"] = use_te_activation_func
        return "te_spec"

    with patch.object(gpt_builder, "get_gpt_layer_with_transformer_engine_spec", new=fake_spec):
        assert gpt_builder.transformer_engine_layer_spec(config) == "te_spec"

    assert captured["use_te_op_fuser"] is use_te_op_fuser
    assert captured["use_te_activation_func"] is expected
