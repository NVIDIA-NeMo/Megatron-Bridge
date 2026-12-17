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

"""DeepSeek-V4's native chat format behind the Hugging Face tokenizer interface."""

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from megatron.core.tokenizers.text.text_tokenizer import MegatronTokenizerText
from transformers import BatchEncoding, PreTrainedTokenizerBase

from megatron.bridge.data.conversation_processing import (
    get_processor_tokenizer,
    normalize_chat_conversation,
)
from megatron.bridge.models.deepseek.data.encoding_v4 import ASSISTANT_TOKEN, encode_deepseek_v4_messages_with_spans


class DeepSeekV4Tokenizer:
    """Add native chat rendering to an HF or Megatron tokenizer, keeping its vocabulary and ordinary text APIs."""

    # These controls also occur at the top level of Bridge's DeepSeek examples.
    chat_template_fields = ("thinking_mode", "enable_thinking", "reasoning_effort", "truncate_history_thinking")
    supports_assistant_boundaries = True

    def __init__(self, tokenizer: Any, *, thinking_mode: Literal["chat", "thinking"]) -> None:
        if thinking_mode not in ("chat", "thinking"):
            raise ValueError("DeepSeek-V4 requires thinking_mode='chat' or 'thinking'.")
        self._wrapped = tokenizer
        if isinstance(tokenizer, MegatronTokenizerText) and tokenizer.library == "huggingface":
            # Keep the active HF facade so vocabulary changes also update MCore's GigaToken encoder.
            self._hf = tokenizer._tokenizer.tokenizer
            # Expose a separate HF view: MCore's pad is an ID and its tokenize() returns IDs.
            self.tokenizer = DeepSeekV4Tokenizer(self._hf, thinking_mode=thinking_mode)
        elif isinstance(tokenizer, PreTrainedTokenizerBase):
            # The GigaToken facade itself exposes a .tokenizer pointing at the lower-level engine.
            self._hf = tokenizer
        else:
            self._hf = get_processor_tokenizer(tokenizer)
        self._thinking_mode = thinking_mode

    @property
    def thinking_mode(self) -> Literal["chat", "thinking"]:
        return self._thinking_mode

    @property
    def packing_template_id(self) -> str:
        """Identify the native rendering contract in builder-managed packed data."""
        return f"deepseek-v4-{self.thinking_mode}-v2"

    @classmethod
    def from_megatron(cls, tokenizer: Any, *, thinking_mode: Literal["chat", "thinking"]) -> "DeepSeekV4Tokenizer":
        """Bind the configured template after checking the loaded Hugging Face vocabulary."""
        wrapper = cls(tokenizer, thinking_mode=thinking_mode)
        hf = wrapper._hf
        if len(hf) != 129280 or hf.convert_tokens_to_ids(ASSISTANT_TOKEN) != 128804:
            raise ValueError("DeepSeek-V4 chat rendering requires the DeepSeek-V4 tokenizer vocabulary.")
        return wrapper

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        wrapped = object.__getattribute__(self, "_wrapped")
        try:
            return getattr(wrapped, name)
        except AttributeError:
            return getattr(object.__getattribute__(self, "_hf"), name)

    def __len__(self) -> int:
        return len(self._hf)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._hf(*args, **kwargs)

    @property
    def pad_token(self) -> str | None:
        return self._hf.pad_token

    @pad_token.setter
    def pad_token(self, value: str | None) -> None:
        self._hf.pad_token = value

    @property
    def pad_token_id(self) -> int | None:
        return self._hf.pad_token_id

    @pad_token_id.setter
    def pad_token_id(self, value: int | None) -> None:
        self._hf.pad_token_id = value

    @property
    def padding_side(self) -> str:
        return self._hf.padding_side

    @padding_side.setter
    def padding_side(self, value: str) -> None:
        self._hf.padding_side = value

    @property
    def truncation_side(self) -> str:
        return self._hf.truncation_side

    @truncation_side.setter
    def truncation_side(self, value: str) -> None:
        self._hf.truncation_side = value

    @property
    def added_tokens_decoder(self) -> dict:
        return self._hf.added_tokens_decoder

    def prepare_chat_example(
        self, example: Mapping | Sequence[Mapping], template_kwargs: dict
    ) -> tuple[list[dict], dict]:
        """Resolve top-level DeepSeek controls before either online or offline tokenization."""
        if isinstance(example, Mapping):
            if {"drop_thinking", "preserve_thinking"}.intersection(example):
                raise ValueError("DeepSeek-V4 rows use truncate_history_thinking instead of legacy options.")
            for key in self.chat_template_fields:
                if example.get(key) is not None:
                    if key in template_kwargs and template_kwargs[key] != example[key]:
                        raise ValueError(f"Conflicting chat template option {key!r}.")
                    template_kwargs[key] = example[key]
        return self.prepare_messages(example, template_kwargs.get("tools")), template_kwargs

    def prepare_messages(
        self, messages: Mapping | Sequence[Mapping], tools: Mapping | Sequence[Mapping] | None = None
    ) -> list[dict]:
        """Normalize supported chat rows and attach tool schemas to their owning message."""
        turns = normalize_chat_conversation(messages, allow_missing_assistant_content=True)
        if tools:
            schemas = [tools] if isinstance(tools, Mapping) else list(tools)
            if not all(isinstance(schema, Mapping) for schema in schemas):
                raise TypeError("DeepSeek-V4 tools must be function schema mappings.")
            owner = next((turn for turn in turns if turn["role"] in ("system", "developer")), None)
            if owner is None:
                owner = {"role": "system", "content": ""}
                turns.insert(0, owner)
            if owner.get("tools") is not None and owner["tools"] != schemas:
                raise ValueError("Conflicting DeepSeek-V4 tool schemas.")
            owner["tools"] = schemas
        for turn in turns:
            if self.thinking_mode == "thinking" and turn["role"] == "assistant" and turn.get("thinking"):
                if turn.get("reasoning_content") not in (None, turn["thinking"]):
                    raise ValueError("DeepSeek-V4 thinking and reasoning_content disagree.")
                turn["reasoning_content"] = turn["thinking"]
        return turns

    def _encode_with_boundaries(self, text: str, boundaries: set[int]) -> tuple[list[int], dict[int, int]]:
        """Map character boundaries to the first token ending beyond each boundary."""
        if boundaries and getattr(self._hf, "is_fast", False):
            row = self._hf(text, add_special_tokens=False, return_offsets_mapping=True)
            ends = [end for _, end in row["offset_mapping"]]
            return row["input_ids"], {point: bisect_right(ends, point) for point in boundaries}

        ids = self._hf.encode(text, add_special_tokens=False)
        indices = {0: 0, len(text): len(ids)}
        for point in boundaries - indices.keys():
            # Slow tokenizers lack offsets. A token crossing a boundary belongs to the response.
            prefix = self._hf.encode(text[:point], add_special_tokens=False)
            indices[point] = next(
                (i for i, (a, b) in enumerate(zip(prefix, ids)) if a != b), min(len(prefix), len(ids))
            )
        return ids, indices

    def apply_chat_template(
        self,
        conversation: Sequence,
        tools: Mapping | Sequence[Mapping] | None = None,
        *,
        chat_template: str | None = None,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_dict: bool = True,
        return_assistant_tokens_mask: bool = False,
        return_assistant_boundaries: bool = False,
        truncation: bool | str = False,
        max_length: int | None = None,
        padding: bool | str = False,
        return_tensors: str | None = None,
        thinking_mode: str | None = None,
        enable_thinking: bool | None = None,
        truncate_history_thinking: bool = True,
        reasoning_effort: Literal["high", "max"] | None = None,
    ) -> Any:
        """Render native chats and optionally return HF token IDs, masks and Bridge response boundaries."""
        if chat_template is not None:
            raise ValueError("A custom chat template conflicts with DeepSeek-V4 native rendering.")
        if thinking_mode is not None and thinking_mode != self.thinking_mode:
            raise ValueError("DeepSeek-V4 row thinking mode conflicts with the tokenizer.")
        if enable_thinking is not None and (
            not isinstance(enable_thinking, bool) or enable_thinking != (self.thinking_mode == "thinking")
        ):
            raise ValueError("DeepSeek-V4 enable_thinking conflicts with the tokenizer.")
        if not isinstance(truncate_history_thinking, bool):
            raise ValueError("DeepSeek-V4 truncate_history_thinking must be a boolean.")
        if (return_assistant_tokens_mask or return_assistant_boundaries) and (not tokenize or not return_dict):
            raise ValueError("Assistant alignment requires tokenize=True and return_dict=True.")

        batched = bool(conversation) and isinstance(conversation[0], (list, tuple))
        rendered = []
        for messages in conversation if batched else [conversation]:
            turns = self.prepare_messages(messages, tools)
            # The native encoder already emits the generation prompt after the user turn.
            if add_generation_prompt and turns and turns[-1]["role"] == "assistant":
                raise ValueError("A DeepSeek-V4 generation prompt must follow a prompt turn.")
            rendered.append(
                encode_deepseek_v4_messages_with_spans(
                    turns,
                    thinking_mode=self.thinking_mode,
                    truncate_history_thinking=truncate_history_thinking,
                    reasoning_effort=reasoning_effort,
                )
            )
        texts = [text for text, *_ in rendered]
        if not tokenize:
            return texts if batched else texts[0]

        rows, masks, answer_starts, turn_starts = [], [], [], []
        for text, spans, answer, last_turn in rendered:
            last_turn = len(text) if last_turn is None else last_turn
            points = {p for span in spans for p in span} if return_assistant_tokens_mask else set()
            if return_assistant_boundaries:
                points.update((answer, last_turn))
            ids, indices = self._encode_with_boundaries(text, points)
            left, right = 0, len(ids)
            if truncation and truncation != "do_not_truncate":
                limit = self._hf.model_max_length if max_length is None else max_length
                if limit < 0:
                    raise ValueError("max_length must be nonnegative.")
                if self.truncation_side == "left":
                    left = max(0, right - limit)
                else:
                    right = min(right, limit)
            rows.append(ids[left:right])
            if return_assistant_tokens_mask:
                mask = [0] * len(ids)
                for begin, end in spans:
                    start, stop = indices[begin], indices[end]
                    mask[start:stop] = [1] * (stop - start)
                masks.append(mask[left:right])
            if return_assistant_boundaries:
                answer_starts.append(min(right, max(left, indices[answer])) - left)
                turn_starts.append(min(right, max(left, indices[last_turn])) - left)

        data = {"input_ids": rows, "attention_mask": [[1] * len(row) for row in rows]}
        if padding and padding != "do_not_pad":
            data = self._hf.pad(data, padding=padding, max_length=max_length if padding == "max_length" else None)
            for i, (row, padded) in enumerate(zip(rows, data["input_ids"])):
                extra = len(padded) - len(row)
                before = extra if self.padding_side == "left" else 0
                if return_assistant_tokens_mask:
                    masks[i] = [0] * before + masks[i] + [0] * (extra - before)
                if return_assistant_boundaries:
                    answer_starts[i] += before
                    turn_starts[i] += before
        if return_assistant_tokens_mask:
            data["assistant_masks"] = masks
        if return_assistant_boundaries:
            data["final_assistant_start"] = answer_starts
            data["last_assistant_start"] = turn_starts
        if not batched and return_tensors is None:
            data = {key: values[0] for key, values in data.items()}
        encoded = BatchEncoding(data, tensor_type=return_tensors)
        return encoded if return_dict else encoded["input_ids"]
