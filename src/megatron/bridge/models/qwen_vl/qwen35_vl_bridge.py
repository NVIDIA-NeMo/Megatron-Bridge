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

"""
Megatron Bridges for Qwen3.5 and Qwen3.6 Vision-Language Models.

Qwen3.5 and Qwen3.6 share a multimodal architecture that combines:
- A hybrid Gated DeltaNet + Gated Attention language model (like Qwen3-Next)
- A vision encoder (similar to Qwen3-VL)
- Dense MLP or Mixture of Experts (MoE) with shared experts

This module provides three bridges:

- ``Qwen35VLBridge``: Dense variant (e.g., Qwen3.5-27B)
  Reference: https://huggingface.co/Qwen/Qwen3.5-27B

- ``Qwen35TokenClassificationBridge``: Dense token-classification variant

- ``Qwen35VLMoEBridge``: Qwen3.5/Qwen3.6 MoE variants
  Reference: https://huggingface.co/Qwen/Qwen3.5-397B-A17B
  Reference: https://huggingface.co/Qwen/Qwen3.6-35B-A3B
"""

import logging
import os
from collections.abc import Iterable
from typing import Any

import torch
from transformers import PretrainedConfig

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import (
    HFSourcedWeightTuple,
    HFWeightTuple,
    MegatronModelBridge,
    WeightConversionTask,
)
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ConcatenatedQKVMapping,
    ReplicatedMapping,
)
from megatron.bridge.models.conversion.transformers_compat import full_attention_interval_from_hf
from megatron.bridge.models.conversion.utils import moe_experts_stored_packed
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.hf_pretrained.token_classification import PreTrainedTokenClassification
from megatron.bridge.models.qwen.modeling_qwen35.hybrid import qwen35_hf_layer_config, qwen35_hybrid_mappings
from megatron.bridge.models.qwen.qwen35_bridge import Qwen35Bridge, Qwen35MoEBridge
from megatron.bridge.models.qwen_vl.modeling_qwen35.hybrid_model import (
    Qwen35HybridForTokenClassification,
    Qwen35VLHybridModel,
    qwen35_vl_hybrid_stack_spec,
)
from megatron.bridge.models.qwen_vl.qwen35_vl_config import Qwen35VLModelConfig
from megatron.bridge.models.qwen_vl.qwen35_vl_provider import (
    Qwen35TokenClassificationModelProvider,
    Qwen35VLModelProvider,
    Qwen35VLMoEModelProvider,
)


logger = logging.getLogger(__name__)

_QWEN3_5_DENSE_HF_CLASS_NAME = "Qwen3_5ForConditionalGeneration"
_QWEN3_5_MOE_HF_CLASS_NAME = "Qwen3_5MoeForConditionalGeneration"
_QWEN3_5_TOKEN_CLASSIFICATION_HF_CLASS_NAME = "Qwen3_5ForTokenClassification"


def _qwen35_vl_config_kwargs(
    hf_config: PretrainedConfig, *, params_dtype: torch.dtype, eos_token_id: int
) -> dict[str, Any]:
    """Return the vision-language fields added to the language model's config kwargs.

    Args:
        hf_config: Hugging Face vision-language config with ``text_config`` and ``vision_config``.
        params_dtype: Language-model parameter dtype, recorded on the vision config.
        eos_token_id: EOS token ID used when ``text_config`` does not declare one.

    Returns:
        Megatron config fields keyed by name.
    """
    text_config = hf_config.text_config
    vision_config = hf_config.vision_config
    vision_config.torch_dtype = params_dtype
    return dict(
        # For VLMs, tie_word_embeddings lives on the top-level config, not text_config.
        # text_config inherits PretrainedConfig's default of True which is wrong for 9B/27B.
        share_embeddings_and_output_weights=getattr(hf_config, "tie_word_embeddings", False),
        position_embedding_type="mrope",
        hybrid_stack_spec=qwen35_vl_hybrid_stack_spec,
        # Qwen3.5/3.6 use mRoPE with [11, 11, 10] sections (Qwen3-VL uses [24, 20, 20]).
        # The sections correspond to [temporal, height, width] dimensions.
        # With partial_rotary_factor=0.25 and head_dim=256, rotary_dim=64,
        # so each pair needs 32 dims total → sections [11, 11, 10].
        mrope_section=getattr(text_config, "rope_scaling", {}).get("mrope_section", [11, 11, 10]),
        vision_config=vision_config,
        bos_token_id=getattr(text_config, "bos_token_id", 248045),
        eos_token_id=getattr(text_config, "eos_token_id", eos_token_id),
        vision_start_token_id=getattr(hf_config, "vision_start_token_id", 248053),
        vision_end_token_id=getattr(hf_config, "vision_end_token_id", 248054),
        image_token_id=getattr(hf_config, "image_token_id", 248056),
        video_token_id=getattr(hf_config, "video_token_id", 248057),
        # Settings the VL models keep where the text models differ. finalize() resolves an
        # unset autocast_dtype to params_dtype.
        attention_softmax_in_fp32=True,
        bias_activation_fusion=True,
        autocast_dtype=None,
    )


def _get_vision_mappings():
    # =====================================================================
    # Simple 1:1 parameter mappings
    # =====================================================================
    param_mappings = {
        # =================================================================
        # Vision Model: Attention
        # =================================================================
        "vision_model.decoder.layers.*.self_attention.linear_proj.weight": "model.visual.blocks.*.attn.proj.weight",
        "vision_model.decoder.layers.*.self_attention.linear_proj.bias": "model.visual.blocks.*.attn.proj.bias",
        # =================================================================
        # Vision Model: MLP
        # =================================================================
        "vision_model.decoder.layers.*.mlp.linear_fc1.weight": "model.visual.blocks.*.mlp.linear_fc1.weight",
        "vision_model.decoder.layers.*.mlp.linear_fc1.bias": "model.visual.blocks.*.mlp.linear_fc1.bias",
        "vision_model.decoder.layers.*.mlp.linear_fc2.weight": "model.visual.blocks.*.mlp.linear_fc2.weight",
        "vision_model.decoder.layers.*.mlp.linear_fc2.bias": "model.visual.blocks.*.mlp.linear_fc2.bias",
        # =================================================================
        # Vision Model: Layer Norms
        # =================================================================
        "vision_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.visual.blocks.*.norm1.weight",
        "vision_model.decoder.layers.*.self_attention.linear_qkv.layer_norm_bias": "model.visual.blocks.*.norm1.bias",
        "vision_model.decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.visual.blocks.*.norm2.weight",
        "vision_model.decoder.layers.*.mlp.linear_fc1.layer_norm_bias": "model.visual.blocks.*.norm2.bias",
        # =================================================================
        # Vision Model: Final Merger
        # =================================================================
        "vision_model.merger.patch_norm.**": "model.visual.merger.norm.**",
        "vision_model.merger.linear_fc1.weight": "model.visual.merger.linear_fc1.weight",
        "vision_model.merger.linear_fc1.bias": "model.visual.merger.linear_fc1.bias",
        "vision_model.merger.linear_fc2.weight": "model.visual.merger.linear_fc2.weight",
        "vision_model.merger.linear_fc2.bias": "model.visual.merger.linear_fc2.bias",
    }

    mapping_list = []

    # Convert simple 1:1 mappings to AutoMapping objects
    for megatron_param, hf_param in param_mappings.items():
        mapping_list.append(AutoMapping(megatron_param=megatron_param, hf_param=hf_param))

    # =====================================================================
    # Special mappings requiring parameter transformation
    # =====================================================================
    mapping_list.extend(
        [
            # =============================================================
            # Vision Model: QKV (concatenated format)
            # =============================================================
            ConcatenatedQKVMapping(
                megatron_param="vision_model.decoder.layers.*.self_attention.linear_qkv.weight",
                hf_param="model.visual.blocks.*.attn.qkv.weight",
            ),
            ConcatenatedQKVMapping(
                megatron_param="vision_model.decoder.layers.*.self_attention.linear_qkv.bias",
                hf_param="model.visual.blocks.*.attn.qkv.bias",
            ),
            # =============================================================
            # Vision Model: Patch embedding (replicated across TP ranks)
            # These are conv layers that must be replicated
            # =============================================================
            ReplicatedMapping(
                megatron_param="vision_model.patch_embed.proj.**",
                hf_param="model.visual.patch_embed.proj.**",
            ),
            ReplicatedMapping(
                megatron_param="vision_model.pos_embed.weight",
                hf_param="model.visual.pos_embed.weight",
            ),
        ]
    )

    return mapping_list


@MegatronModelBridge.register_bridge(
    source=_QWEN3_5_MOE_HF_CLASS_NAME,
    target=Qwen35VLHybridModel,
    provider=Qwen35VLMoEModelProvider,
    model_type="qwen3_5_moe",
)
class Qwen35VLMoEBridge(MegatronModelBridge):
    """
    Megatron Bridge for Qwen3.5 and Qwen3.6 Vision-Language MoE models.

    This bridge handles conversion between Hugging Face Qwen3.5/Qwen3.6 VL
    models and Megatron-Core Qwen3VLModel formats, including weight mappings
    and configuration translation for the shared hybrid GDN+Attention VLM
    architecture.

    The weight mappings handle:
    - Language model hybrid layers (GDN + standard attention)
    - MoE layers with routed and shared experts
    - Vision model weights (same as Qwen3-VL: deepstack, merger, patch embed)
    - QK layernorm, zero-centered RMSNorm for GDN output norm
    - mRoPE position embeddings

    Layer counts, hidden dimensions, and MoE geometry are read from the
    checkpoint config. For example, Qwen3.5-397B-A17B has 60 language layers,
    while Qwen3.6-35B-A3B has 40.

    ``QWEN35_CONVERSION_MODE`` dispatch (text / auto / vl): ``text`` converts the
    language model only, as a text Hybrid model with no vision tower.

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("Qwen/Qwen3.5-397B-A17B")
        >>> qwen36_bridge = AutoBridge.from_hf_pretrained("Qwen/Qwen3.6-35B-A3B")
        >>> model_config = bridge.get_model_config()
    """

    MODEL_CONFIG_CLASS = Qwen35VLModelConfig
    USE_MODEL_CONFIG_FOR_CONVERSION = True
    mimo_source_prefixes = {"language": "language_model.", "images": "vision_model."}

    # HF keys passed through verbatim from the source checkpoint on text-mode export.
    _HF_PASSTHROUGH_PREFIXES = ("model.visual.",)

    def hf_config_to_model_config(self, hf_config: PretrainedConfig):
        """Build the VL config, or in text mode the MoE text bridge's config for the language model."""
        if self._conversion_mode() == "text":
            return Qwen35MoEBridge().hf_config_to_model_config(hf_config.text_config)
        return super().hf_config_to_model_config(hf_config)

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Convert a Hugging Face Qwen3.5/3.6-VL MoE config to builder config kwargs.

        The language-model fields are the MoE text bridge's, read from ``text_config``.
        """
        config_kwargs = Qwen35MoEBridge().hf_config_to_model_config_kwargs(hf_config.text_config)
        config_kwargs.update(
            _qwen35_vl_config_kwargs(hf_config, params_dtype=config_kwargs["params_dtype"], eos_token_id=248046)
        )
        return config_kwargs

    def hf_config_to_provider_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Adapt the canonical builder mapping to the deprecated provider path."""
        kwargs = self.hf_config_to_model_config_kwargs(hf_config)
        for name in ("hybrid_layer_pattern", "hybrid_stack_spec", "mtp_hybrid_override_pattern"):
            kwargs.pop(name, None)
        kwargs.update(
            num_layers=hf_config.text_config.num_hidden_layers,
            is_hybrid_model=False,
            linear_attention_freq=full_attention_interval_from_hf(hf_config.text_config),
            moe_layer_freq=1,
        )
        return kwargs

    @classmethod
    def megatron_to_hf_config(cls, model_config) -> dict:
        """Preserve the HF language block count when exporting a Hybrid config."""
        config = super().megatron_to_hf_config(model_config)
        if getattr(model_config, "hybrid_layer_pattern", None):
            config.update(qwen35_hf_layer_config(model_config.hybrid_layer_pattern))
        return config

    def mapping_registry(self) -> MegatronMappingRegistry:
        """
        Return parameter mappings for Qwen3.5 and Qwen3.6 VL MoE models.

        Combines:
        1. Language model mappings (Qwen3-Next hybrid architecture with VL prefixes):
           - Standard attention: QKV, output projection, QK layernorm
           - Linear attention (GDN): in_proj, out_proj, conv1d, A_log, dt_bias, out_norm
           - MoE: router, routed expert MLPs, shared expert MLPs, shared expert gate
           - Embeddings, output layer, final layernorm

        2. Vision model mappings (Qwen3-VL style):
           - Vision transformer blocks: attention, MLP, layer norms
           - Deepstack visual mergers
           - Patch embedding and position embedding
           - Final merger (patch_norm, linear_fc1, linear_fc2)

        Naming Convention:
        - Megatron language model params are prefixed with "language_model."
        - HF language model params are prefixed with "model.language_model."
        - Megatron vision model params are prefixed with "vision_model."
        - HF vision model params are prefixed with "model.visual."

        Returns:
            MegatronMappingRegistry with all parameter mappings
        """
        # Detect MTP MoE expert weight format: Qwen3.5 stores per-expert
        # (mtp.layers.0.mlp.experts.{i}.gate_proj.weight), Qwen3.6 stores packed
        # (mtp.layers.0.mlp.experts.gate_up_proj). Same architecture string,
        # different storage — must inspect HF keys.
        mtp_experts_packed = False
        hf_pretrained = getattr(self, "hf_pretrained", None)
        if hasattr(hf_pretrained, "state") and hasattr(hf_pretrained.state, "source"):
            hf_keys = set(hf_pretrained.state.source.get_all_keys())
            if "mtp.layers.0.mlp.experts.gate_up_proj" in hf_keys:
                mtp_experts_packed = True
        experts_packed = moe_experts_stored_packed(hf_pretrained, "model.language_model.layers.")

        text_mode = self._conversion_mode() == "text"
        megatron_prefix = "" if text_mode else "language_model."

        mapping_list = []
        mapping_list.extend(
            Qwen35MoEBridge._get_moe_lm_mappings(
                hf_prefix="model.language_model.", megatron_prefix=megatron_prefix, experts_packed=experts_packed
            )
        )
        mapping_list.extend(
            Qwen35MoEBridge._get_moe_mtp_mappings(
                megatron_prefix=megatron_prefix, mtp_experts_packed=mtp_experts_packed
            )
        )
        mapping_list = qwen35_hybrid_mappings(mapping_list, num_layers=self.hf_config.text_config.num_hidden_layers)
        if not text_mode:
            mapping_list.extend(_get_vision_mappings())
        return MegatronMappingRegistry(*mapping_list)

    def _conversion_mode(self) -> str:
        mode = getattr(self, "qwen35_conversion_mode", None) or os.environ.get("QWEN35_CONVERSION_MODE", "auto")
        mode = mode.lower()
        if mode not in {"auto", "text", "vl"}:
            raise ValueError(f"Invalid QWEN35_CONVERSION_MODE={mode!r}; expected auto, text, or vl.")
        return mode

    @torch.no_grad()
    def _stream_weight_events_megatron_to_hf(
        self,
        megatron_model: Any,
        hf_pretrained: PreTrainedCausalLM,
        cpu: bool = True,
        show_progress: bool = True,
        conversion_tasks: list[WeightConversionTask] | None = None,
        merge_adapter_weights: bool = True,
        weight_dtype: torch.dtype | None = None,
        with_megatron_names: bool = False,
        current_pp_stage_only: bool = False,
    ) -> Iterable[HFWeightTuple | HFSourcedWeightTuple | None]:
        """Export weights; in text mode also pass the untouched vision tower through from the source."""
        yield from super()._stream_weight_events_megatron_to_hf(
            megatron_model,
            hf_pretrained,
            cpu=cpu,
            show_progress=show_progress,
            conversion_tasks=conversion_tasks,
            merge_adapter_weights=merge_adapter_weights,
            weight_dtype=weight_dtype,
            with_megatron_names=with_megatron_names,
            current_pp_stage_only=current_pp_stage_only,
        )
        if self._conversion_mode() != "text":
            return
        if not self._should_emit_hf_passthrough(megatron_model, current_pp_stage_only=current_pp_stage_only):
            return
        source = getattr(getattr(hf_pretrained, "state", None), "source", None)
        if source is None:
            return
        passthrough_sources = () if with_megatron_names else None
        for name in source.get_all_keys():
            if name.startswith(self._HF_PASSTHROUGH_PREFIXES):
                yield from HFWeightTuple(name, source[name]).iter_finalized(
                    cpu=cpu, megatron_param_names=passthrough_sources
                )
                yield None


@MegatronModelBridge.register_bridge(
    source=_QWEN3_5_DENSE_HF_CLASS_NAME,
    target=Qwen35VLHybridModel,
    provider=Qwen35VLModelProvider,
    model_type="qwen3_5",
)
class Qwen35VLBridge(MegatronModelBridge):
    """
    Megatron Bridge for Qwen3.5 Dense Vision-Language Model.

    This bridge handles the conversion between HuggingFace Qwen3.5 dense VL model
    and Megatron-Core Qwen3VLModel formats. Unlike the MoE variant, this model uses
    a standard dense MLP (gate_proj + up_proj → linear_fc1, down_proj → linear_fc2).

    The weight mappings handle:
    - Language model hybrid layers (GDN + standard attention)
    - Dense MLP with gated SiLU activation (fused pre-MLP layernorm)
    - Vision model weights (no deepstack mergers)
    - QK layernorm, zero-centered RMSNorm for GDN output norm
    - mRoPE position embeddings

    Architecture (27B): 16 × (3 × GDN + 1 × Attention) = 64 layers

    Example:
        >>> from megatron.bridge import AutoBridge
        >>> bridge = AutoBridge.from_hf_pretrained("Qwen/Qwen3.5-27B")
        >>> model_config = bridge.get_model_config()
    """

    MODEL_CONFIG_CLASS = Qwen35VLModelConfig
    USE_MODEL_CONFIG_FOR_CONVERSION = True
    mimo_source_prefixes = {"language": "language_model.", "images": "vision_model."}
    PROVIDER_CLASS = Qwen35VLModelProvider

    def hf_config_to_model_config_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Convert a Hugging Face Qwen3.5-VL dense config to builder config kwargs.

        The language-model fields are the dense text bridge's, read from ``text_config``.
        """
        config_kwargs = Qwen35Bridge().hf_config_to_model_config_kwargs(hf_config.text_config)
        config_kwargs.update(
            _qwen35_vl_config_kwargs(hf_config, params_dtype=config_kwargs["params_dtype"], eos_token_id=248044)
        )
        return config_kwargs

    def hf_config_to_provider_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Adapt the canonical builder mapping to the deprecated provider path."""
        kwargs = self.hf_config_to_model_config_kwargs(hf_config)
        for name in ("hybrid_layer_pattern", "hybrid_stack_spec", "mtp_hybrid_override_pattern"):
            kwargs.pop(name, None)
        kwargs.update(
            num_layers=hf_config.text_config.num_hidden_layers,
            is_hybrid_model=False,
            linear_attention_freq=full_attention_interval_from_hf(hf_config.text_config),
            moe_layer_freq=1,
        )
        return kwargs

    @classmethod
    def megatron_to_hf_config(cls, model_config) -> dict:
        """Preserve the HF language block count when exporting a Hybrid config."""
        config = super().megatron_to_hf_config(model_config)
        if getattr(model_config, "hybrid_layer_pattern", None):
            config.update(qwen35_hf_layer_config(model_config.hybrid_layer_pattern))
        return config

    def mapping_registry(self) -> MegatronMappingRegistry:
        """
        Return MegatronMappingRegistry for Qwen3.5 dense VL model.

        Key differences from the MoE variant:
        - Dense MLP: gate_proj + up_proj fused into linear_fc1, down_proj as linear_fc2
        - Pre-MLP layernorm fused into mlp.linear_fc1 (not a separate pre_mlp_layernorm)
        - No MoE router, routed expert MLPs, or shared expert mappings
        - No deepstack visual mergers (deepstack_visual_indexes is empty)
        """
        mapping_list = []

        mapping_list.extend(
            Qwen35Bridge._get_dense_lm_mappings(hf_prefix="model.language_model.", megatron_prefix="language_model.")
        )
        mapping_list.extend(Qwen35Bridge._get_dense_mtp_mappings(megatron_prefix="language_model."))
        mapping_list = qwen35_hybrid_mappings(mapping_list, num_layers=self.hf_config.text_config.num_hidden_layers)
        mapping_list.extend(_get_vision_mappings())
        return MegatronMappingRegistry(*mapping_list)


@MegatronModelBridge.register_bridge(
    source=_QWEN3_5_TOKEN_CLASSIFICATION_HF_CLASS_NAME,
    target=Qwen35HybridForTokenClassification,
    provider=Qwen35TokenClassificationModelProvider,
    model_type="qwen3_5",
)
class Qwen35TokenClassificationBridge(Qwen35VLBridge):
    """Bridge for Qwen3.5 VL models with a replicated per-token classification head.

    The classification model still builds through its provider, so this bridge opts out of the
    builder-backed config that ``Qwen35VLBridge`` uses.
    """

    # Restore the base rejection instead of inheriting the Qwen3.5-VL builder mapping.
    MODEL_CONFIG_CLASS = None
    USE_MODEL_CONFIG_FOR_CONVERSION = False
    hf_config_to_model_config_kwargs = MegatronModelBridge.hf_config_to_model_config_kwargs
    PROVIDER_CLASS = Qwen35TokenClassificationModelProvider

    def hf_config_to_provider_kwargs(self, hf_config: PretrainedConfig) -> dict[str, Any]:
        """Map the base Qwen3.5-VL fields for the classification provider."""
        kwargs = Qwen35VLBridge.hf_config_to_model_config_kwargs(self, hf_config)
        for name in ("hybrid_layer_pattern", "hybrid_stack_spec", "mtp_hybrid_override_pattern"):
            kwargs.pop(name, None)
        kwargs.update(
            num_layers=hf_config.text_config.num_hidden_layers,
            is_hybrid_model=False,
            linear_attention_freq=full_attention_interval_from_hf(hf_config.text_config),
            moe_layer_freq=1,
        )
        return kwargs

    def provider_bridge(
        self,
        hf_pretrained: PreTrainedTokenClassification,
    ) -> Qwen35TokenClassificationModelProvider:
        """Create a serializable token-classification provider from an HF config.

        Args:
            hf_pretrained: Lazy Hugging Face token-classification wrapper.

        Returns:
            A provider carrying the base VLM and classification-head configuration.
        """
        provider = super().provider_bridge(hf_pretrained)
        assert isinstance(provider, Qwen35TokenClassificationModelProvider)
        hf_config = hf_pretrained.config

        classifier_dropout = getattr(hf_config, "classifier_dropout", None)
        if classifier_dropout is None:
            classifier_dropout = getattr(hf_config, "hidden_dropout", None)
        if classifier_dropout is None:
            classifier_dropout = 0.1

        provider.num_labels = hf_config.num_labels
        provider.classifier_dropout = classifier_dropout
        provider.mtp_num_layers = 0
        provider.mtp_enabled = False
        provider.share_embeddings_and_output_weights = False
        return provider

    def mapping_registry(self) -> MegatronMappingRegistry:
        """Return mappings for the Qwen3.5 base model and classification head."""
        mapping_list = Qwen35Bridge._get_dense_lm_mappings(
            hf_prefix="model.language_model.",
            megatron_prefix="language_model.",
            output_layer_hf_param=None,
        )
        mapping_list = qwen35_hybrid_mappings(mapping_list, num_layers=self.hf_config.text_config.num_hidden_layers)
        mapping_list.extend(_get_vision_mappings())
        mapping_list.append(
            ReplicatedMapping(
                megatron_param="language_model.output_layer.weight",
                hf_param="score.weight",
            )
        )
        mapping_list.append(
            ReplicatedMapping(
                megatron_param="language_model.output_layer.bias",
                hf_param="score.bias",
            )
        )
        return MegatronMappingRegistry(*mapping_list)
