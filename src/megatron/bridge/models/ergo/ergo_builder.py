# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model builder for Ergo: GPTModelBuilder with Ergo layer spec, FP32 embedding, and FP32-logit output."""

from __future__ import annotations

from megatron.core.models.gpt import GPTModel
from megatron.core.process_groups_config import ProcessGroupCollection

from megatron.bridge.models.ergo.ergo_config import ErgoModelConfig
from megatron.bridge.models.ergo.modeling_ergo import (
    ErgoOutputLayer,
    ergo_layer_spec,
    install_ergo_preprocess_hook,
    mark_ergo_embedding_fp32,
)
from megatron.bridge.models.gemma.modules import extend_instance
from megatron.bridge.models.gpt.gpt_builder import GPTModelBuilder


class ErgoModelBuilder(GPTModelBuilder):
    """Build ``GPTModel`` stages using ``ergo_layer_spec``, FP32 embeddings, and ``ErgoOutputLayer``."""

    def __init__(self, model_config: ErgoModelConfig) -> None:
        if not isinstance(model_config, ErgoModelConfig):
            raise TypeError(f"Expected ErgoModelConfig, got {type(model_config).__name__}.")
        super().__init__(model_config)

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> GPTModel:
        """Build one ``GPTModel`` stage with Ergo's FP32 residual stream and output contracts."""
        config = self._model_config
        if config.transformer.init_method is None:
            config.finalize()
        restore_spec = config.transformer_layer_spec is None
        if restore_spec:
            config.transformer_layer_spec = ergo_layer_spec
        try:
            model = super().build_model(pg_collection, pre_process, post_process, vp_stage)
        finally:
            if restore_spec:
                config.transformer_layer_spec = None

        install_ergo_preprocess_hook(model)
        if model.pre_process and getattr(model, "embedding", None) is not None:
            mark_ergo_embedding_fp32(model.embedding)
        if model.post_process and getattr(model, "output_layer", None) is not None:
            extend_instance(model.output_layer, ErgoOutputLayer)
        return model
