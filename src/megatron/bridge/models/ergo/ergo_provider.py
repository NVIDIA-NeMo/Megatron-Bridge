# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Legacy compatibility ``ModelProvider`` for Ergo models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from megatron.core.models.gpt import GPTModel
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules

from megatron.bridge.models.ergo.ergo_config import ErgoTransformerConfig
from megatron.bridge.models.ergo.modeling_ergo import (
    ErgoOutputLayer,
    ergo_layer_spec,
    mark_ergo_embedding_fp32,
)
from megatron.bridge.models.gemma.modules import extend_instance
from megatron.bridge.models.gpt_provider import GPTModelProvider


@dataclass
class ErgoModelProvider(GPTModelProvider, ErgoTransformerConfig):
    """Compatibility provider matching :class:`ErgoModelConfig` and :class:`ErgoModelBuilder`.

    New integrations should prefer ``AutoBridge.get_model_config()`` /
    ``AutoBridge.get_model()`` via :class:`ErgoModelBuilder`.
    """

    transformer_layer_spec: ModuleSpec | Callable[..., ModuleSpec | TransformerBlockSubmodules] = field(
        default=ergo_layer_spec
    )

    def provide(
        self,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> GPTModel:
        """Build a ``GPTModel`` stage with Ergo's FP32 embeddings and FP32-logit output layer."""
        model = super().provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)
        if model.pre_process and getattr(model, "embedding", None) is not None:
            mark_ergo_embedding_fp32(model.embedding)
        if model.post_process and getattr(model, "output_layer", None) is not None:
            extend_instance(model.output_layer, ErgoOutputLayer)
        return model
