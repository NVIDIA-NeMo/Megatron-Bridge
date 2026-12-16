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

"""Lazy resolution of model-owned VLM collators by HF processor type."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache, partial
from importlib import import_module
from typing import Any


@dataclass(frozen=True)
class _ModelCollateSpec:
    module_name: str
    symbol_name: str
    always_use_model_collate: bool = False
    tokenize_symbol: str | None = None


_MODEL_COLLATE_SPECS = {
    "Qwen2_5_VLProcessor": _ModelCollateSpec("megatron.bridge.models.qwen_vl.data.collate_fn", "qwen2_5_collate_fn"),
    "Qwen3VLProcessor": _ModelCollateSpec("megatron.bridge.models.qwen_vl.data.collate_fn", "qwen2_5_collate_fn"),
    "Qwen3OmniMoeProcessor": _ModelCollateSpec(
        "megatron.bridge.models.qwen_omni.data.collate_fn",
        "qwen3_omni_collate_fn",
    ),
    "NemotronH_Nano_Omni_Reasoning_V3Processor": _ModelCollateSpec(
        "megatron.bridge.models.nemotron_omni.data.collate_fn",
        "nemotron_omni_expanded_collate_fn",
        always_use_model_collate=True,
    ),
    # Nemotron 3.5 Super VL reuses the Nemotron Omni model and its processor-expanded sequence contract.
    "NemotronH_Omni_Reasoning_V3Processor": _ModelCollateSpec(
        "megatron.bridge.models.nemotron_omni.data.collate_fn",
        "nemotron_omni_expanded_collate_fn",
        always_use_model_collate=True,
    ),
    "PixtralProcessor": _ModelCollateSpec(
        "megatron.bridge.models.ministral3.data.collate_fn", "ministral3_collate_fn"
    ),
    "Gemma3Processor": _ModelCollateSpec("megatron.bridge.models.gemma_vl.data.collate_fn", "gemma3_vl_collate_fn"),
    "Gemma4Processor": _ModelCollateSpec("megatron.bridge.models.gemma_vl.data.collate_fn", "gemma4_vl_collate_fn"),
    "Qwen2AudioProcessor": _ModelCollateSpec(
        "megatron.bridge.models.qwen_audio.data.collate_fn", "qwen2_audio_collate_fn"
    ),
    "Glm4vProcessor": _ModelCollateSpec("megatron.bridge.models.glm_vl.data.collate_fn", "glm4v_collate_fn"),
    # Inkling2's processor renders the reference framing token by token instead of a chat template.
    "Inkling2Processor": _ModelCollateSpec(
        "megatron.bridge.models.inkling.data.collate_fn",
        "inkling2_collate_fn",
        always_use_model_collate=True,
    ),
    "KimiK25Processor": _ModelCollateSpec("megatron.bridge.models.kimi_vl.data.collate_fn", "kimi_k25_vl_collate_fn"),
    "MuseGlimmerProcessor": _ModelCollateSpec(
        "megatron.bridge.models.muse_glimmer.data.collate_fn", "muse_glimmer_collate_fn"
    ),
    # Muse Spark Open shares Muse Glimmer's chat markers and THW-grid image inputs.
    "MuseSparkProcessor": _ModelCollateSpec(
        "megatron.bridge.models.muse_glimmer.data.collate_fn", "muse_glimmer_collate_fn"
    ),
    "deepseek-v4": _ModelCollateSpec(
        "megatron.bridge.models.deepseek.data.collate_fn",
        "deepseek_v4_collate_fn",
        always_use_model_collate=True,
        tokenize_symbol="tokenize_deepseek_v4_example",
    ),
}


_DEEPSEEK_V4_TOKENIZER_SIZE = 129280
_DEEPSEEK_V4_ASSISTANT_TOKEN = "<｜Assistant｜>"
_DEEPSEEK_V4_ASSISTANT_TOKEN_ID = 128804


def has_deepseek_v4_fingerprint(tokenizer: Any) -> bool:
    """Identify the published vocabulary and assistant control token."""
    convert_tokens_to_ids = getattr(tokenizer, "convert_tokens_to_ids", None)
    try:
        return len(tokenizer) == _DEEPSEEK_V4_TOKENIZER_SIZE and (
            callable(convert_tokens_to_ids)
            and convert_tokens_to_ids(_DEEPSEEK_V4_ASSISTANT_TOKEN) == _DEEPSEEK_V4_ASSISTANT_TOKEN_ID
        )
    except TypeError:
        return False


def validate_model_chat_tokenizer(name: str | None, *, thinking_mode: str | None) -> None:
    """Validate declarative chat selection without importing model implementations."""
    if name is None:
        if thinking_mode is not None:
            raise ValueError("thinking_mode requires an explicit tokenizer_impl.")
        return
    if not isinstance(name, str) or name not in _MODEL_COLLATE_SPECS:
        raise ValueError(f"Unknown model chat tokenizer: {name!r}.")
    if _MODEL_COLLATE_SPECS[name].tokenize_symbol is None:
        raise ValueError(f"No model chat tokenizer is registered for {name!r}.")
    if thinking_mode not in ("chat", "thinking"):
        raise ValueError("Model chat tokenization requires thinking_mode='chat' or 'thinking'.")


def resolve_model_chat_tokenizer(name: str, *, thinking_mode: str | None) -> Callable[..., Any]:
    """Resolve a model-owned tokenizer with an explicit, validated reasoning policy."""
    validate_model_chat_tokenizer(name, thinking_mode=thinking_mode)
    spec = _MODEL_COLLATE_SPECS[name]
    tokenize_symbol = spec.tokenize_symbol
    assert tokenize_symbol is not None  # Validated before resolving the module.
    tokenize = getattr(import_module(spec.module_name), tokenize_symbol)
    return partial(tokenize, thinking_mode=thinking_mode, validate_tokenizer=True)


def always_use_model_collate(processor_type: str) -> bool:
    """Return whether a processor must always use its model-owned collator."""
    spec = _MODEL_COLLATE_SPECS.get(processor_type)
    return spec is not None and spec.always_use_model_collate


@lru_cache(maxsize=None)
def resolve_model_collate(processor_type: str) -> Callable[..., dict[str, Any]]:
    """Resolve a model-owned collator without importing unrelated model modules."""
    try:
        spec = _MODEL_COLLATE_SPECS[processor_type]
    except KeyError as error:
        raise ValueError(
            f"No VLM collate function is registered for processor type '{processor_type}'. "
            "Register a model-owned collator or pass a collate function explicitly."
        ) from error
    collate = getattr(import_module(spec.module_name), spec.symbol_name)
    if not callable(collate):
        raise TypeError(f"Registered collator {spec.module_name}.{spec.symbol_name} is not callable.")
    return collate
