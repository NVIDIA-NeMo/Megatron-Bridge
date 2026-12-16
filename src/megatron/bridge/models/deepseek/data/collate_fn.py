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

"""DeepSeek text-chat collators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import torch

from megatron.bridge.data.collators.sft import text_chat_collate_fn
from megatron.bridge.data.conversation_processing import (
    AssistantMaskBoundaryConfig,
    TokenizedConversation,
    chat_template_kwargs_from_example,
    get_processor_tokenizer,
    tokenize_chat_example,
)
from megatron.bridge.models.deepseek.data.tokenizer import DeepSeekV4Tokenizer


def _thinking_mode(example: Mapping[str, Any]) -> Literal["chat", "thinking"]:
    thinking_mode = example.get("thinking_mode")
    if thinking_mode is None:
        enable_thinking = example.get("enable_thinking")
        if not isinstance(enable_thinking, bool):
            raise ValueError("DeepSeek-V4 rows require thinking_mode or enable_thinking.")
        thinking_mode = "thinking" if enable_thinking else "chat"
    return thinking_mode


def tokenize_deepseek_v4_example(
    example_or_conversation: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    processor: Any,
    *,
    max_length: int | None = None,
    skipped_tokens: torch.Tensor | None = None,
    boundary_config: AssistantMaskBoundaryConfig | None = None,
    warn_on_all_masked: bool = True,
    loss_mode: Literal["assistant", "last_turn", "full"] = "assistant",
    return_final_assistant_start: bool = False,
    tool_schemas: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    **_: Any,
) -> TokenizedConversation:
    """Render and tokenize one DeepSeek-V4 chat row with the official encoder."""
    source = (
        dict(example_or_conversation)
        if isinstance(example_or_conversation, Mapping)
        else {"messages": example_or_conversation}
    )
    tokenizer = get_processor_tokenizer(processor)
    if not isinstance(tokenizer, DeepSeekV4Tokenizer):
        tokenizer = DeepSeekV4Tokenizer(tokenizer, thinking_mode=_thinking_mode(source))
    if {"drop_thinking", "preserve_thinking"}.intersection(source):
        raise ValueError("DeepSeek-V4 rows use truncate_history_thinking instead of legacy options.")
    options = chat_template_kwargs_from_example(source)
    tools = options.pop("tools", None) or tool_schemas
    for key in tokenizer.chat_template_fields:
        if source.get(key) is not None:
            if key in options and options[key] != source[key]:
                raise ValueError(f"Conflicting chat template option {key!r}.")
            options[key] = source[key]
    # The model collator also accepts assistant tool calls with omitted content.
    for key in ("messages", "conversation", "conversations"):
        if source.get(key) is not None:
            messages = source[key]
            if source.get("system") and not any(
                m.get("role") == "system" or m.get("from") == "system" for m in messages
            ):
                messages = [{"role": "system", "content": source["system"]}, *messages]
            source[key] = tokenizer.prepare_messages(messages, tools)
            break
    source["chat_template_kwargs"] = options
    return tokenize_chat_example(
        source,
        tokenizer,
        max_length=max_length,
        skipped_tokens=skipped_tokens,
        boundary_config=boundary_config,
        warn_on_all_masked=warn_on_all_masked,
        loss_mode=loss_mode,
        return_final_assistant_start=return_final_assistant_start,
        tool_schemas=tool_schemas,
    )


def deepseek_v4_collate_fn(
    examples: list[Mapping[str, Any]],
    processor: Any,
    *,
    sequence_length: int | None = None,
    max_length: int | None = None,
    pad_to_max_length: bool = False,
    pad_to_multiple_of: int = 1,
    warn_on_all_masked: bool = True,
    loss_mode: Literal["assistant", "last_turn", "full"] = "assistant",
    enable_in_batch_packing: bool = False,
    in_batch_packing_pad_to_multiple_of: int = 1,
    **kwargs: Any,
) -> dict[str, Any]:
    """Collate DeepSeek-V4 chats without synthesizing a Jinja template."""
    return text_chat_collate_fn(
        examples,
        processor,
        max_length=max_length,
        sequence_length=sequence_length,
        pad_to_max_length=pad_to_max_length,
        pad_to_multiple_of=pad_to_multiple_of,
        warn_on_all_masked=warn_on_all_masked,
        loss_mode=loss_mode,
        enable_in_batch_packing=enable_in_batch_packing,
        in_batch_packing_pad_to_multiple_of=in_batch_packing_pad_to_multiple_of,
        tokenize_impl=tokenize_deepseek_v4_example,
        **kwargs,
    )
