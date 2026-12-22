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

"""RoPE scaling types in the GPT bridges that use the shared config mapping."""

import re
from unittest.mock import Mock

import pytest
from transformers import MistralConfig, OlmoeConfig, Qwen2Config, Qwen3Config, Qwen3MoeConfig

from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.mistral.mistral_bridge import MistralBridge
from megatron.bridge.models.mistral.mistral_provider import MistralModelProvider
from megatron.bridge.models.olmoe.olmoe_bridge import OlMoEBridge
from megatron.bridge.models.qwen.qwen2_bridge import Qwen2Bridge
from megatron.bridge.models.qwen.qwen3_bridge import Qwen3Bridge
from megatron.bridge.models.qwen.qwen3_moe_bridge import Qwen3MoEBridge


pytestmark = pytest.mark.unit

_COMMON = dict(
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=256,
    vocab_size=128,
)


def _qwen2(**kw):
    return Qwen2Config(architectures=["Qwen2ForCausalLM"], **_COMMON, **kw)


def _qwen3(**kw):
    return Qwen3Config(architectures=["Qwen3ForCausalLM"], head_dim=16, **_COMMON, **kw)


def _qwen3_moe(**kw):
    return Qwen3MoeConfig(
        architectures=["Qwen3MoeForCausalLM"],
        head_dim=16,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        **_COMMON,
        **kw,
    )


def _mistral(**kw):
    return MistralConfig(architectures=["MistralForCausalLM"], **_COMMON, **kw)


def _olmoe(**kw):
    return OlmoeConfig(architectures=["OlmoeForCausalLM"], num_experts=4, num_experts_per_tok=2, **_COMMON, **kw)


BRIDGES = [
    pytest.param(Qwen2Bridge, _qwen2, id="qwen2"),
    pytest.param(Qwen3Bridge, _qwen3, id="qwen3"),
    pytest.param(Qwen3MoEBridge, _qwen3_moe, id="qwen3_moe"),
    pytest.param(MistralBridge, _mistral, id="mistral"),
    pytest.param(OlMoEBridge, _olmoe, id="olmoe"),
]


def _provider(bridge_cls, hf_config):
    pretrained = Mock(spec=PreTrainedCausalLM)
    pretrained.config = hf_config
    with pytest.warns(FutureWarning, match=r"deprecated.*get_model_config.*get_model"):
        return bridge_cls().provider_bridge(pretrained)


@pytest.mark.parametrize("bridge_cls,make_config", BRIDGES)
def test_linear_rope_scaling_maps_to_seq_len_interpolation_factor(bridge_cls, make_config):
    """Linear RoPE scaling is kept on the builder and the provider path instead of being dropped."""
    hf_config = make_config(rope_scaling={"rope_type": "linear", "factor": 4.0})

    model_config = bridge_cls().hf_config_to_model_config(hf_config)
    provider = _provider(bridge_cls, hf_config)

    for result in (model_config, provider):
        assert result.position_embedding_type == "rope"
        assert result.seq_len_interpolation_factor == 4.0
        assert result.rope_scaling is False


@pytest.mark.parametrize("bridge_cls,make_config", BRIDGES)
def test_unscaled_and_yarn_rope_are_unchanged(bridge_cls, make_config):
    """Checkpoints without scaling or with YaRN convert as before."""
    plain = bridge_cls().hf_config_to_model_config(make_config())
    assert plain.position_embedding_type == "rope"
    assert plain.seq_len_interpolation_factor is None

    yarn = bridge_cls().hf_config_to_model_config(
        make_config(rope_scaling={"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 64})
    )
    assert yarn.position_embedding_type == "yarn"
    assert yarn.yarn_rotary_scaling_factor == 4.0
    assert yarn.seq_len_interpolation_factor is None


@pytest.mark.parametrize("bridge_cls,make_config", BRIDGES)
def test_rejects_rope_types_it_cannot_convert(bridge_cls, make_config):
    """Dynamic RoPE raises instead of converting to an unscaled model."""
    hf_config = make_config(rope_scaling={"rope_type": "dynamic", "factor": 2.0})
    expected = re.escape(
        f"Unsupported RoPE type 'dynamic'. {bridge_cls.__name__} converts the RoPE types ['default', 'linear', 'yarn']"
    )

    with pytest.raises(ValueError, match=expected):
        bridge_cls().hf_config_to_model_config(hf_config)
    with pytest.raises(ValueError, match=expected):
        _provider(bridge_cls, hf_config)


@pytest.mark.parametrize(
    "bridge_cls,provider_cls",
    [
        pytest.param(Qwen2Bridge, GPTModelProvider, id="qwen2"),
        pytest.param(Qwen3Bridge, GPTModelProvider, id="qwen3"),
        pytest.param(MistralBridge, MistralModelProvider, id="mistral"),
    ],
)
def test_megatron_to_hf_config_exports_linear_rope_scaling(bridge_cls, provider_cls):
    """A model with linear RoPE scaling exports it, and an unscaled model exports none."""
    common = dict(
        num_layers=2,
        hidden_size=64,
        ffn_hidden_size=128,
        num_attention_heads=4,
        num_query_groups=2,
        seq_length=256,
        vocab_size=128,
    )

    scaled = bridge_cls.megatron_to_hf_config(provider_cls(**common, seq_len_interpolation_factor=4.0))
    unscaled = bridge_cls.megatron_to_hf_config(provider_cls(**common))

    assert scaled["rope_scaling"] == {"rope_type": "linear", "factor": 4.0}
    assert "rope_scaling" not in unscaled
