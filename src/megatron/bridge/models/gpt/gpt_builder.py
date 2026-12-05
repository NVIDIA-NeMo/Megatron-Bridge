# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

import copy
import inspect
import logging
from dataclasses import dataclass
from typing import ClassVar

import torch
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.models.gpt import GPTModel
from megatron.core.post_training.modelopt.gpt.model_specs import get_gpt_modelopt_spec
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer import ModuleSpec
from megatron.core.transformer.dot_product_attention import DotProductAttention as MCoreDotProductAttention
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules
from megatron.training.models.gpt import GPTModelBuilder as MCoreGPTModelBuilder
from megatron.training.models.gpt import GPTModelConfig as MCoreGPTModelConfig
from megatron.training.models.gpt import default_layer_spec as mcore_default_layer_spec
from megatron.training.models.gpt import mtp_block_spec

from megatron.bridge.models.gpt_provider import te_activation_func_for_layer_spec
from megatron.bridge.models.logit_dtype import logit_dtype_kwarg
from megatron.bridge.models.transformer_config import TransformerConfig


logger = logging.getLogger(__name__)


from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_local_spec,
    get_gpt_layer_with_transformer_engine_spec,
)


@dataclass(kw_only=True)
class GPTModelConfig(MCoreGPTModelConfig):
    """Bridge GPT config with transitional output-logit dtype support."""

    builder: ClassVar[str] = "megatron.bridge.models.gpt.gpt_builder.GPTModelBuilder"
    logit_dtype: torch.dtype | None = None


class GPTModelBuilder(MCoreGPTModelBuilder):
    """Bridge GPT builder that prevents silent fallback on older MCore."""

    def build_model(
        self,
        pg_collection: ProcessGroupCollection,
        pre_process: bool | None = None,
        post_process: bool | None = None,
        vp_stage: int | None = None,
    ) -> GPTModel:
        """Build a GPT stage after validating MCore logit-dtype support."""
        logit_dtype_kwarg(GPTModel, self._model_config.logit_dtype)
        model_config = self._model_config
        if model_config.attention_backend != AttnBackend.local:
            return super().build_model(pg_collection, pre_process, post_process, vp_stage)

        configured_spec = model_config.transformer_layer_spec
        model_config.transformer_layer_spec = self._local_attention_block_spec(vp_stage)
        try:
            return super().build_model(pg_collection, pre_process, post_process, vp_stage)
        finally:
            model_config.transformer_layer_spec = configured_spec

    def _local_attention_block_spec(self, vp_stage: int | None) -> ModuleSpec | TransformerBlockSubmodules:
        """Resolve the layer spec once, replacing TE core attention with local attention in a block spec."""
        model_config = self._model_config
        spec = model_config.transformer_layer_spec
        if spec is None:
            spec = mcore_default_layer_spec(model_config, vp_stage)
        elif not isinstance(spec, ModuleSpec) and callable(spec):
            if "vp_stage" in inspect.signature(spec).parameters:
                spec = spec(model_config, vp_stage=vp_stage)
            else:
                spec = spec(model_config)
        if not isinstance(spec, TransformerBlockSubmodules):
            return spec

        spec = copy.deepcopy(spec)
        for layer_spec in spec.layer_specs:
            self_attention = getattr(layer_spec.submodules, "self_attention", None)
            attention_submodules = getattr(self_attention, "submodules", None)
            if getattr(attention_submodules, "core_attention", None) is TEDotProductAttention:
                attention_submodules.core_attention = MCoreDotProductAttention
        return spec


def transformer_engine_layer_spec(config: "GPTModelConfig") -> ModuleSpec:
    """Create a Transformer Engine layer specification based on the provided config."""
    spec_params = inspect.signature(get_gpt_layer_with_transformer_engine_spec).parameters
    if "use_te_op_fuser" in spec_params:
        kwargs = {"use_te_op_fuser": config.use_transformer_engine_op_fuser}
    else:
        kwargs = {}
    if "use_te_activation_func" in spec_params:
        kwargs["use_te_activation_func"] = te_activation_func_for_layer_spec(
            use_te_activation_func=config.transformer.use_te_activation_func,
            use_te_op_fuser=config.use_transformer_engine_op_fuser,
        )
    return get_gpt_layer_with_transformer_engine_spec(
        num_experts=config.transformer.num_moe_experts,
        moe_grouped_gemm=config.transformer.moe_grouped_gemm,
        qk_layernorm=config.transformer.qk_layernorm,
        fp8=bool(config.transformer.num_moe_experts and (config.transformer.fp8 is not None)),
        **kwargs,
    )


def transformer_engine_full_layer_spec(config: TransformerConfig) -> ModuleSpec:
    """Create a full Transformer Engine layer specification with autocast support.

    Args:
        config: GPT configuration object

    Returns:
        ModuleSpec: Module specification for full TE layers
    """
    from megatron.bridge.models.gpt_full_te_layer_autocast_spec import get_gpt_full_te_layer_autocast_spec

    return get_gpt_full_te_layer_autocast_spec(transformer_config=config)


def local_layer_spec(config: TransformerConfig) -> ModuleSpec:
    """Create a local layer specification without Transformer Engine.

    Args:
        config: GPT configuration object

    Returns:
        ModuleSpec: Module specification for local implementation layers
    """
    return get_gpt_layer_local_spec(
        num_experts=config.num_moe_experts,
        moe_grouped_gemm=config.moe_grouped_gemm,
        qk_layernorm=config.qk_layernorm,
        normalization=config.normalization,
    )


def modelopt_transformer_layer_spec(config: "GPTModelConfig") -> ModuleSpec:
    """Layer specification for quantization with ModelOpt."""
    # arbitrary attention mask is used for speculative decoding training
    # When context parallel > 1, only causal mask type is supported
    from megatron.core import parallel_state

    use_arbitrary_attention_mask = (
        config.use_arbitrary_attention_mask
        if config.use_arbitrary_attention_mask is not None
        else parallel_state.get_context_parallel_world_size() == 1
    )
    return get_gpt_modelopt_spec(
        config=config.transformer,
        local_core_attention=False,
        remap_te_layernorm=True,
        real_quant_cfg="None",
        use_arbitrary_attention_mask=use_arbitrary_attention_mask,
    )


def default_layer_spec(config: "GPTModelConfig") -> ModuleSpec:
    """Determine the most appropriate layer specification based on availability."""
    if config.restore_modelopt_state:
        return modelopt_transformer_layer_spec(config)
    elif config.use_transformer_engine_full_layer_spec:
        return transformer_engine_full_layer_spec(config.transformer)
    else:
        return transformer_engine_layer_spec(config)


__all__ = [
    "GPTModelConfig",
    "GPTModelBuilder",
    "mtp_block_spec",
    "transformer_engine_layer_spec",
    "transformer_engine_full_layer_spec",
    "local_layer_spec",
    "modelopt_transformer_layer_spec",
    "default_layer_spec",
]
