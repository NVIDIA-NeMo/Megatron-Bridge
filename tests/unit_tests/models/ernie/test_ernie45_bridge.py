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

"""Unit tests for ERNIE 4.5 text-only MoE bridge."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_config import TransformerConfig

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import AutoMapping
from megatron.bridge.models.ernie import ernie_router
from megatron.bridge.models.ernie.ernie_45_bridge import (
    Ernie45Bridge,
    _PPSafeAutoMapping,
    _PPSafeGatedMLPMapping,
    _PPSafeReplicatedMapping,
    _SqueezeBiasMapping,
)
from megatron.bridge.models.ernie.ernie_router import Ernie45TopKRouter, ernie45_decoder_block_spec
from megatron.bridge.models.gpt.model_config import BridgeGPTModelConfig
from megatron.bridge.models.gpt_provider import GPTModelProvider


@pytest.fixture
def ernie45_config():
    """Minimal ERNIE 4.5 MoE config mock."""
    config = Mock(spec=[])
    config.hidden_size = 2560
    config.intermediate_size = 6912
    config.num_attention_heads = 20
    config.num_key_value_heads = 4
    config.num_hidden_layers = 28
    config.max_position_embeddings = 32768
    config.rms_norm_eps = 1e-05
    config.rope_theta = 500000.0
    config.tie_word_embeddings = False
    config.torch_dtype = "bfloat16"
    config.vocab_size = 189440
    config.initializer_range = 0.02
    config.model_type = "ernie4_5_moe"
    config.architectures = ["Ernie4_5_MoeForCausalLM"]
    # MoE fields
    config.moe_num_experts = 64
    config.moe_k = 6
    config.moe_intermediate_size = 1408
    config.moe_num_shared_experts = 2
    config.router_aux_loss_coef = 0.001
    config.mlp_layer_types = ["dense"] + ["moe"] * 27
    return config


@pytest.fixture
def ernie45_config_list_format():
    """Config with list-format MoE fields."""
    config = Mock(spec=[])
    config.hidden_size = 2560
    config.intermediate_size = 6912
    config.num_attention_heads = 20
    config.num_key_value_heads = 4
    config.num_hidden_layers = 28
    config.max_position_embeddings = 32768
    config.rms_norm_eps = 1e-05
    config.rope_theta = 500000.0
    config.tie_word_embeddings = False
    config.torch_dtype = "bfloat16"
    config.vocab_size = 189440
    config.initializer_range = 0.02
    config.model_type = "ernie4_5_moe"
    config.architectures = ["Ernie4_5_MoeForCausalLM"]
    # MoE fields as lists
    config.moe_num_experts = [64]
    config.moe_k = 6
    config.moe_intermediate_size = [1408]
    config.moe_num_shared_experts = 2
    config.router_aux_loss_coef = 0.001
    config.moe_layer_start_index = [1]
    # No mlp_layer_types -- should derive from moe_layer_start_index
    del config.mlp_layer_types
    return config


@pytest.fixture
def mock_pretrained(ernie45_config):
    """Mock PreTrainedCausalLM for ERNIE 4.5."""
    pretrained = Mock()
    pretrained.config = ernie45_config
    return pretrained


class TestErnie45BridgeRegistration:
    """Test bridge class and registration."""

    def test_is_subclass_of_megatron_model_bridge(self):
        assert issubclass(Ernie45Bridge, MegatronModelBridge)

    def test_bridge_instantiation(self):
        bridge = Ernie45Bridge()
        assert bridge is not None


class TestErnie45BridgeGetNumExperts:
    """Test _get_num_experts static method."""

    def test_int_input(self):
        config = Mock(spec=[])
        config.moe_num_experts = 64
        assert Ernie45Bridge._get_num_experts(config) == 64

    def test_single_element_list(self):
        config = Mock(spec=[])
        config.moe_num_experts = [64]
        assert Ernie45Bridge._get_num_experts(config) == 64

    def test_dual_pool_list_returns_first(self):
        config = Mock(spec=[])
        config.moe_num_experts = [64, 32]
        assert Ernie45Bridge._get_num_experts(config) == 64

    def test_default_when_missing(self):
        # Mock with spec=[] means arbitrary attrs return Mock; use a simple object
        class EmptyConfig:
            pass

        cfg = EmptyConfig()
        assert Ernie45Bridge._get_num_experts(cfg) == 64


class TestErnie45BridgeProviderBridge:
    """Test provider_bridge method."""

    def test_returns_gpt_model_provider(self, mock_pretrained):
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(mock_pretrained)
        assert isinstance(provider, GPTModelProvider)

    def test_basic_dimensions(self, mock_pretrained):
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(mock_pretrained)
        assert provider.num_layers == 28
        assert provider.hidden_size == 2560
        assert provider.num_attention_heads == 20

    def test_vocabulary(self, mock_pretrained):
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(mock_pretrained)
        assert provider.vocab_size == 189440
        assert provider.share_embeddings_and_output_weights is False

    def test_normalization(self, mock_pretrained):
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(mock_pretrained)
        assert provider.normalization == "RMSNorm"
        assert provider.layernorm_epsilon == 1e-05

    def test_rope_config(self, mock_pretrained):
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(mock_pretrained)
        assert provider.position_embedding_type == "rope"
        assert provider.rotary_base == 500000.0
        assert provider.rotary_interleaved is True

    def test_moe_basic(self, mock_pretrained):
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(mock_pretrained)
        assert provider.num_moe_experts == 64
        assert provider.moe_router_topk == 6
        assert provider.moe_ffn_hidden_size == 1408

    def test_moe_router_settings(self, mock_pretrained):
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(mock_pretrained)
        assert provider.moe_grouped_gemm is True
        assert provider.moe_router_score_function == "sigmoid"
        assert provider.moe_router_enable_expert_bias is True
        assert provider.moe_router_dtype == "fp32"

    def test_shared_experts(self, mock_pretrained):
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(mock_pretrained)
        # shared_expert_intermediate_size = moe_ffn_hidden_size * moe_num_shared_experts
        assert provider.moe_shared_expert_intermediate_size == 1408 * 2

    def test_moe_layer_freq_from_mlp_layer_types(self, mock_pretrained):
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(mock_pretrained)
        expected = [0] + [1] * 27
        assert provider.moe_layer_freq == expected

    def test_moe_layer_freq_from_moe_layer_start_index(self, ernie45_config_list_format):
        pretrained = Mock()
        pretrained.config = ernie45_config_list_format
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(pretrained)
        expected = [0] + [1] * 27
        assert provider.moe_layer_freq == expected

    def test_mlp_config(self, mock_pretrained):
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(mock_pretrained)
        assert provider.gated_linear_unit is True
        assert provider.add_bias_linear is False

    def test_moe_intermediate_size_from_list(self, ernie45_config_list_format):
        pretrained = Mock()
        pretrained.config = ernie45_config_list_format
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(pretrained)
        assert provider.moe_ffn_hidden_size == 1408

    def test_moe_aux_loss_coeff(self, mock_pretrained):
        bridge = Ernie45Bridge()
        provider = bridge.provider_bridge(mock_pretrained)
        assert provider.moe_aux_loss_coeff == 0.001


class TestErnie45BuilderConfig:
    """Builder-backed ModelConfig path for ERNIE 4.5."""

    def test_provider_bridge_is_inherited_compatibility_only(self):
        assert "provider_bridge" not in Ernie45Bridge.__dict__

    def test_conversion_uses_builder_config(self):
        assert Ernie45Bridge.MODEL_CONFIG_CLASS is BridgeGPTModelConfig
        assert Ernie45Bridge.USE_MODEL_CONFIG_FOR_CONVERSION is True

    def test_hf_config_to_model_config_uses_direct_mapping(self, ernie45_config):
        bridge = Ernie45Bridge()
        with (
            patch.object(bridge, "provider_bridge", side_effect=AssertionError("provider path used")),
            patch.object(bridge, "hf_config_to_provider_kwargs", side_effect=AssertionError("provider kwargs used")),
        ):
            model_config = bridge.hf_config_to_model_config(ernie45_config)

        assert isinstance(model_config, BridgeGPTModelConfig)
        assert model_config.position_embedding_type == "rope"
        assert model_config.rotary_base == 500000.0
        assert model_config.rotary_interleaved is True
        assert model_config.num_moe_experts == 64
        assert model_config.moe_router_topk == 6
        assert model_config.moe_ffn_hidden_size == 1408
        assert model_config.moe_shared_expert_intermediate_size == 2816
        assert model_config.moe_router_score_function == "sigmoid"
        assert model_config.moe_layer_freq == [0] + [1] * 27
        assert model_config.mtp_num_layers is None
        # The ERNIE block spec honors moe_layer_freq and swaps in the softmax-gate router.
        assert model_config.transformer_layer_spec is ernie45_decoder_block_spec

    @pytest.mark.parametrize("config_fixture", ["ernie45_config", "ernie45_config_list_format"])
    def test_model_config_matches_provider_runtime_config(self, config_fixture, request):
        from dataclasses import fields

        config = request.getfixturevalue(config_fixture)
        bridge = Ernie45Bridge()
        model_config = bridge.hf_config_to_model_config(config)
        pretrained = Mock()
        pretrained.config = config
        with pytest.warns(FutureWarning, match=r"deprecated.*get_model_config.*get_model"):
            provider = bridge.provider_bridge(pretrained)

        model_config_fields = {field.name for field in fields(model_config)}
        model_config_fields.update(field.name for field in fields(model_config.transformer))
        shared = ({field.name for field in fields(provider)} & model_config_fields) - {"transformer_layer_spec"}
        for field_name in sorted(shared):
            assert getattr(model_config, field_name) == getattr(provider, field_name), field_name
        assert provider.transformer_layer_spec is ernie45_decoder_block_spec

    def test_provider_era_checkpoint_spec_target_resolves(self):
        """Checkpoints imported through the provider path serialized the private decoder block spec."""
        from megatron.bridge.utils.instantiate_utils import _resolve_target

        target = "megatron.bridge.models.ernie.ernie_45_bridge._ernie45_decoder_block_spec"

        assert _resolve_target(target, full_key="model.transformer_layer_spec") is ernie45_decoder_block_spec

    def test_megatron_to_hf_config_from_model_config(self, ernie45_config):
        model_config = Ernie45Bridge().hf_config_to_model_config(ernie45_config)

        hf_config = Ernie45Bridge.megatron_to_hf_config(model_config)

        assert hf_config["num_hidden_layers"] == 28
        assert hf_config["model_type"] == "ernie4_5_moe"


class TestErnie45BridgeMappingRegistry:
    """Test mapping_registry method."""

    def test_returns_mapping_registry(self):
        bridge = Ernie45Bridge()
        registry = bridge.mapping_registry()
        assert isinstance(registry, MegatronMappingRegistry)

    def test_has_mappings(self):
        bridge = Ernie45Bridge()
        registry = bridge.mapping_registry()
        assert len(registry.mappings) > 0

    def test_has_embedding_mappings(self):
        bridge = Ernie45Bridge()
        registry = bridge.mapping_registry()
        hf_params = [m.hf_param for m in registry.mappings if hasattr(m, "hf_param") and isinstance(m.hf_param, str)]
        assert "model.embed_tokens.weight" in hf_params
        assert "lm_head.weight" in hf_params

    def test_has_qkv_mapping(self):
        from megatron.bridge.models.conversion.param_mapping import QKVMapping

        bridge = Ernie45Bridge()
        registry = bridge.mapping_registry()
        qkv_mappings = [m for m in registry.mappings if isinstance(m, QKVMapping)]
        assert len(qkv_mappings) > 0

        qkv = qkv_mappings[0]
        assert "q" in qkv.hf_param
        assert "k" in qkv.hf_param
        assert "v" in qkv.hf_param

    def test_has_router_mapping(self):
        bridge = Ernie45Bridge()
        registry = bridge.mapping_registry()
        megatron_params = [
            m.megatron_param
            for m in registry.mappings
            if hasattr(m, "megatron_param") and isinstance(m.megatron_param, str)
        ]
        assert "decoder.layers.*.mlp.router.weight" in megatron_params

    def test_has_expert_bias_mapping(self):
        bridge = Ernie45Bridge()
        registry = bridge.mapping_registry()
        megatron_params = [
            m.megatron_param
            for m in registry.mappings
            if hasattr(m, "megatron_param") and isinstance(m.megatron_param, str)
        ]
        assert "decoder.layers.*.mlp.router.expert_bias" in megatron_params

    def test_has_shared_expert_mappings(self):
        bridge = Ernie45Bridge()
        registry = bridge.mapping_registry()
        megatron_params = [
            m.megatron_param
            for m in registry.mappings
            if hasattr(m, "megatron_param") and isinstance(m.megatron_param, str)
        ]
        shared = [p for p in megatron_params if "shared_experts" in p]
        assert len(shared) > 0

    def test_has_expert_fc1_mapping(self):
        bridge = Ernie45Bridge()
        registry = bridge.mapping_registry()
        megatron_params = [
            m.megatron_param
            for m in registry.mappings
            if hasattr(m, "megatron_param") and isinstance(m.megatron_param, str)
        ]
        expert_fc1 = [p for p in megatron_params if "experts" in p and "linear_fc1" in p]
        assert len(expert_fc1) > 0


class TestSqueezeBiasMapping:
    """Test _SqueezeBiasMapping hf_to_megatron / megatron_to_hf."""

    def _make_mock_module(self):
        """Create a mock megatron_module with valid device attributes."""
        mock_module = Mock()
        mock_module.weight = torch.nn.Parameter(torch.zeros(1))
        return mock_module

    def test_squeeze_2d_to_1d(self):
        mapping = _SqueezeBiasMapping(
            megatron_param="decoder.layers.*.mlp.router.expert_bias",
            hf_param="model.layers.*.mlp.moe_statics.e_score_correction_bias",
        )
        hf_weights = torch.randn(1, 64)
        result = mapping.hf_to_megatron(hf_weights, self._make_mock_module())
        assert result.shape == (64,)

    def test_already_1d_passthrough(self):
        mapping = _SqueezeBiasMapping(
            megatron_param="decoder.layers.*.mlp.router.expert_bias",
            hf_param="model.layers.*.mlp.moe_statics.e_score_correction_bias",
        )
        hf_weights = torch.randn(64)
        result = mapping.hf_to_megatron(hf_weights, self._make_mock_module())
        assert result.shape == (64,)

    def test_unsqueeze_on_export(self):
        mapping = _SqueezeBiasMapping(
            megatron_param="decoder.layers.*.mlp.router.expert_bias",
            hf_param="model.layers.*.mlp.moe_statics.e_score_correction_bias",
        )
        megatron_weights = torch.randn(64)
        # megatron_to_hf returns a dict; patch super() to return the weights
        with patch.object(
            _PPSafeReplicatedMapping,
            "megatron_to_hf",
            return_value={"model.layers.0.mlp.moe_statics.e_score_correction_bias": megatron_weights},
        ):
            result = mapping.megatron_to_hf(megatron_weights, Mock())
        # Result values should be [1, 64]
        for v in result.values():
            assert v.shape == (1, 64)


class TestPPSafeMappings:
    """Test PP-safe mapping variants."""

    def test_pp_safe_auto_mapping_exists(self):
        from megatron.bridge.models.conversion.param_mapping import AutoMapping

        assert issubclass(_PPSafeAutoMapping, AutoMapping)
        mapping = _PPSafeAutoMapping(
            megatron_param="decoder.layers.*.mlp.shared_experts.linear_fc2.weight",
            hf_param="model.layers.*.mlp.shared_experts.down_proj.weight",
        )
        assert mapping is not None

    def test_pp_safe_gated_mlp_mapping_exists(self):
        mapping = _PPSafeGatedMLPMapping(
            megatron_param="decoder.layers.*.mlp.experts.linear_fc1.weight*",
            gate="model.layers.*.mlp.experts.*.gate_proj.weight",
            up="model.layers.*.mlp.experts.*.up_proj.weight",
        )
        assert mapping is not None

    def test_pp_safe_replicated_mapping_exists(self):
        mapping = _PPSafeReplicatedMapping(
            megatron_param="decoder.layers.*.mlp.router.weight",
            hf_param="model.layers.*.mlp.gate.weight",
        )
        assert mapping is not None


class TestErnie45TopKRouter:
    """The router's log-odds gate reproduces ERNIE's softmax + expert-bias routing."""

    def test_gating_returns_softmax_log_odds(self):
        torch.manual_seed(0)
        logits = torch.randn(16, 64, dtype=torch.float32) * 3
        router = Ernie45TopKRouter.__new__(Ernie45TopKRouter)
        with patch("megatron.core.transformer.moe.router.TopKRouter.gating", return_value=logits):
            log_odds = Ernie45TopKRouter.gating(router, torch.empty(0))
        torch.testing.assert_close(torch.sigmoid(log_odds), torch.softmax(logits, dim=-1), rtol=0, atol=1e-6)

    def test_sigmoid_route_on_log_odds_matches_ernie(self):
        from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function

        torch.manual_seed(0)
        logits = torch.randn(32, 64, dtype=torch.float32) * 3
        expert_bias = 0.02 * torch.randn(64)
        router = Ernie45TopKRouter.__new__(Ernie45TopKRouter)
        with patch("megatron.core.transformer.moe.router.TopKRouter.gating", return_value=logits):
            log_odds = Ernie45TopKRouter.gating(router, torch.empty(0))
        probs, routing_map = topk_routing_with_score_function(
            log_odds, 6, score_function="sigmoid", expert_bias=expert_bias
        )

        # Hugging Face Ernie4_5_MoeTopKRouter
        ref_scores = torch.softmax(logits, dim=-1)
        _, ref_idx = torch.topk(ref_scores + expert_bias, 6, dim=-1)
        ref_w = ref_scores.gather(-1, ref_idx)
        ref_w = ref_w / ref_w.sum(-1, keepdim=True)
        ref_probs = torch.zeros_like(logits).scatter(-1, ref_idx, ref_w)

        assert torch.equal(routing_map, ref_probs > 0)
        torch.testing.assert_close(probs, ref_probs, rtol=0, atol=1e-6)


@pytest.mark.unit
class TestErnie45DecoderBlockSpec:
    @pytest.mark.parametrize(
        ("transformer_impl", "expected_router"),
        [
            ("local", "Ernie45TopKRouter"),
            ("transformer_engine", "Ernie45TopKRouter"),
            ("inference_optimized", "Ernie45InferenceTopKRouter"),
        ],
    )
    def test_every_moe_layer_uses_ernie_router(self, transformer_impl, expected_router):
        config = TransformerConfig(
            num_layers=4,
            hidden_size=16,
            num_attention_heads=4,
            normalization="RMSNorm",
            add_bias_linear=False,
            num_moe_experts=4,
            moe_ffn_hidden_size=32,
            moe_router_topk=2,
            moe_layer_freq=[0, 1, 0, 1],
            moe_router_score_function="sigmoid",
            moe_router_dtype="fp32",
            moe_router_enable_expert_bias=True,
            transformer_impl=transformer_impl,
            use_cpu_initialization=True,
        )

        block = ernie45_decoder_block_spec(config, pp_rank=0)
        expected_router_class = getattr(ernie_router, expected_router, None)
        assert len(block.layer_specs) == 4
        for index, layer in enumerate(block.layer_specs):
            mlp = layer.submodules.mlp
            if index in (1, 3):
                if isinstance(mlp, partial):
                    assert issubclass(mlp.func, MoELayer)
                    router = mlp.keywords["submodules"].router
                else:
                    assert issubclass(mlp.module, MoELayer)
                    router = mlp.submodules.router
                assert router is expected_router_class
            else:
                assert not (isinstance(mlp, partial) and isinstance(mlp.func, type) and issubclass(mlp.func, MoELayer))
                assert not (
                    isinstance(mlp, ModuleSpec) and isinstance(mlp.module, type) and issubclass(mlp.module, MoELayer)
                )

    @pytest.mark.parametrize("module_spec", [False, True])
    def test_unknown_moe_router_is_rejected(self, module_spec):
        class UnexpectedRouter(TopKRouter):
            pass

        submodules = MoESubmodules(experts=object, router=UnexpectedRouter)
        mlp = (
            ModuleSpec(module=MoELayer, submodules=submodules)
            if module_spec
            else partial(MoELayer, submodules=submodules)
        )
        block = SimpleNamespace(layer_specs=[SimpleNamespace(submodules=SimpleNamespace(mlp=mlp))])
        config = SimpleNamespace(transformer_impl="local")

        with patch("megatron.bridge.models.ernie.ernie_router.get_gpt_decoder_block_spec", return_value=block):
            with pytest.raises(TypeError, match="UnexpectedRouter"):
                ernie45_decoder_block_spec(config)

    def test_inference_forward_uses_ernie_probabilities(self):
        from megatron.bridge.models.ernie.ernie_router import Ernie45InferenceTopKRouter

        logits = torch.tensor([[[1.0, 0.5, -0.2, -1.0]], [[-1.0, 0.3, 1.1, 0.4]]])
        bias = torch.tensor([0.0, 0.08, 0.0, -0.02])
        router = Ernie45InferenceTopKRouter.__new__(Ernie45InferenceTopKRouter)
        torch.nn.Module.__init__(router)
        router.config = TransformerConfig(
            num_layers=1,
            hidden_size=16,
            num_attention_heads=4,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_dtype="fp32",
            add_bias_linear=False,
            use_cpu_initialization=True,
        )
        router.is_hash_layer = False
        router.qb_beta = None
        router.qb_bias_space = "score"
        router.topk = 2
        router.routing_type = router.config.moe_router_load_balancing_type
        router.score_function = "sigmoid"
        router.expert_bias = bias
        router.router_replay = None
        mapping = AutoMapping(
            megatron_param="decoder.layers.0.mlp.router.weight", hf_param="model.layers.0.gate.weight"
        )
        assert mapping._detect_parallelism_type(router) == "replicated"

        with (
            patch.object(TopKRouter, "gating", return_value=logits),
            patch("megatron.core.transformer.moe.router.is_batch_invariant_mode_enabled", return_value=True),
        ):
            probabilities, indices = router._forward(torch.empty(2, 1, 16))

        expected_scores = torch.softmax(logits.squeeze(1), dim=-1)
        expected_indices = torch.topk(expected_scores + bias, k=2, dim=-1).indices
        expected_probs = expected_scores.gather(-1, expected_indices)
        expected_probs /= expected_probs.sum(dim=-1, keepdim=True)
        assert torch.equal(indices, expected_indices)
        torch.testing.assert_close(probabilities, expected_probs, rtol=0, atol=1e-6)
