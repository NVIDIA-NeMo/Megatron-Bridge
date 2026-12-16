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

from megatron.bridge.data.collators.registry import has_deepseek_v4_fingerprint
from megatron.bridge.data.collators.sft import text_chat_collate_fn
from megatron.bridge.data.conversation_processing import (
    AssistantMaskBoundaryConfig,
    TokenizedConversation,
    apply_chat_loss_mode,
    build_assistant_loss_mask,
    get_processor_tokenizer,
    is_text_only_chat_example,
    normalize_chat_conversation,
)
from megatron.bridge.models.deepseek.data.encoding_v4 import (
    encode_deepseek_v4_messages_with_spans,
)


def _deepseek_v4_options(
    example: Mapping[str, Any],
) -> tuple[Literal["chat", "thinking"], bool, Literal["high", "max"] | None]:
    legacy_history_keys = sorted({"drop_thinking", "preserve_thinking"}.intersection(example))
    if legacy_history_keys:
        joined_keys = ", ".join(legacy_history_keys)
        raise ValueError(f"DeepSeek-V4 rows use truncate_history_thinking instead of legacy option(s): {joined_keys}.")
    thinking_mode = example.get("thinking_mode")
    if thinking_mode is None:
        enable_thinking = example.get("enable_thinking")
        if not isinstance(enable_thinking, bool):
            raise ValueError("DeepSeek-V4 rows require thinking_mode or enable_thinking.")
        thinking_mode = "thinking" if enable_thinking else "chat"
    truncate_history_thinking = example.get("truncate_history_thinking", True)
    if not isinstance(truncate_history_thinking, bool):
        raise ValueError("DeepSeek-V4 truncate_history_thinking must be a boolean.")
    reasoning_effort = example.get("reasoning_effort")
    return thinking_mode, truncate_history_thinking, reasoning_effort


def _attach_tools(
    conversation: list[dict[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    if not tools:
        return conversation
    owner = next((message for message in conversation if message.get("role") in {"system", "developer"}), None)
    if owner is None:
        owner = {"role": "system", "content": ""}
        conversation.insert(0, owner)
    existing_tools = owner.get("tools")
    if existing_tools is not None and existing_tools != tools:
        raise ValueError("DeepSeek-V4 top-level tools conflict with tools already attached to the conversation.")
    owner["tools"] = list(tools)
    return conversation


def tokenize_deepseek_v4_example(
    example_or_conversation: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    processor: Any,
    *,
    max_length: int | None = None,
    skipped_tokens: torch.Tensor | None = None,
    boundary_config: AssistantMaskBoundaryConfig | None = None,
    warn_on_all_masked: bool = True,
    loss_mode: Literal["assistant", "last_turn", "full"] = "assistant",
    thinking_mode: Literal["chat", "thinking"] | None = None,
    validate_tokenizer: bool = False,
    return_final_assistant_start: bool = False,
    tool_schemas: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    **_: Any,
) -> TokenizedConversation:
    """Render and tokenize one DeepSeek-V4 chat row with the official encoder."""
    source = dict(example_or_conversation) if isinstance(example_or_conversation, Mapping) else {}
    if thinking_mode is not None:
        if thinking_mode not in {"chat", "thinking"}:
            raise ValueError("DeepSeek-V4 thinking_mode must be 'chat' or 'thinking'.")
        if source.get("thinking_mode") is not None or source.get("enable_thinking") is not None:
            row_mode, _truncate_history_thinking, _reasoning_effort = _deepseek_v4_options(source)
            if row_mode != thinking_mode:
                raise ValueError("DeepSeek-V4 row thinking mode conflicts with configured thinking_mode.")
        source["thinking_mode"] = thinking_mode
    if source.get("thinking_mode") is not None and source.get("enable_thinking") is not None:
        enabled = source["enable_thinking"]
        if not isinstance(enabled, bool) or ("thinking" if enabled else "chat") != source["thinking_mode"]:
            raise ValueError("DeepSeek-V4 thinking_mode and enable_thinking disagree.")
    conversation = normalize_chat_conversation(example_or_conversation, preserve_model_fields=True)
    if validate_tokenizer and not is_text_only_chat_example(source, conversation=conversation):
        raise ValueError("DeepSeek-V4 chat tokenization supports text-only examples.")
    tools = source.get("tools") or tool_schemas
    if isinstance(tools, Mapping):
        tools = [tools]
    if tools is not None and (
        not isinstance(tools, Sequence)
        or isinstance(tools, (str, bytes))
        or not all(isinstance(tool, Mapping) for tool in tools)
    ):
        raise TypeError("DeepSeek-V4 tools must be a sequence of OpenAI-format tool dictionaries.")
    conversation = _attach_tools(conversation, tools)
    thinking_mode, truncate_history_thinking, reasoning_effort = _deepseek_v4_options(source)
    if thinking_mode == "thinking":
        for message in conversation:
            if message.get("role") == "assistant" and message.get("thinking"):
                if message.get("reasoning_content") is None:
                    message["reasoning_content"] = message["thinking"]
                elif message["reasoning_content"] != message["thinking"]:
                    raise ValueError("DeepSeek-V4 thinking and reasoning_content disagree.")
    rendered, assistant_spans, final_character_start, last_assistant_start = encode_deepseek_v4_messages_with_spans(
        conversation,
        thinking_mode=thinking_mode,
        truncate_history_thinking=truncate_history_thinking,
        reasoning_effort=reasoning_effort,
    )

    tokenizer = get_processor_tokenizer(processor)
    if validate_tokenizer and not has_deepseek_v4_fingerprint(tokenizer):
        raise ValueError("deepseek-v4 tokenization requires the DeepSeek-V4 tokenizer fingerprint.")
    input_ids = tokenizer.encode(rendered, add_special_tokens=False)
    input_tensor = torch.tensor(input_ids, dtype=torch.long)

    def token_boundary(character_offset: int) -> int:
        if character_offset == len(rendered):
            return len(input_ids)
        # Tokenization may merge across a text boundary. Include that boundary
        # token in the response, matching the shared chat prefix-alignment rule.
        prefix_ids = tokenizer.encode(rendered[:character_offset], add_special_tokens=False)
        for index, (prefix_id, full_id) in enumerate(zip(prefix_ids, input_ids)):
            if prefix_id != full_id:
                return index
        return min(len(prefix_ids), len(input_ids))

    final_assistant_start = token_boundary(final_character_start) if return_final_assistant_start else None
    last_turn_start = (
        token_boundary(last_assistant_start) if loss_mode == "last_turn" and last_assistant_start is not None else None
    )

    if loss_mode == "full":
        assistant_mask = torch.ones_like(input_tensor, dtype=torch.bool)
    elif boundary_config is not None:
        assistant_mask = build_assistant_loss_mask(
            {"conversation": conversation},
            input_tensor,
            processor,
            skipped_tokens,
            boundary_config=boundary_config,
            warn_on_all_masked=warn_on_all_masked,
        ).to(dtype=torch.bool)
    else:
        assistant_mask = torch.zeros_like(input_tensor, dtype=torch.bool)
        for start, end in assistant_spans:
            assistant_mask[token_boundary(start) : token_boundary(end)] = True
    assistant_mask = apply_chat_loss_mode(
        assistant_mask,
        input_tensor,
        loss_mode=loss_mode,
        skipped_tokens=skipped_tokens,
        last_turn_start=last_turn_start,
    )
    if max_length is not None and input_tensor.numel() > max_length:
        if getattr(tokenizer, "truncation_side", "right") == "left":
            start = input_tensor.numel() - max_length
            input_tensor = input_tensor[start:]
            assistant_mask = assistant_mask[start:]
            if final_assistant_start is not None:
                final_assistant_start = max(final_assistant_start - start, 0)
        else:
            input_tensor = input_tensor[:max_length]
            assistant_mask = assistant_mask[:max_length]
            if final_assistant_start is not None:
                final_assistant_start = min(final_assistant_start, max_length)
    return TokenizedConversation(
        input_ids=input_tensor,
        assistant_mask=assistant_mask,
        conversation=conversation,
        final_assistant_start=final_assistant_start,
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
