# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Megatron-Bridge conversion for ``ErgoForCausalLM`` <-> ``GPTModel``.

Handles:
  * Bidirectional config conversion (``ErgoHFConfig`` <-> ``ErgoModelConfig`` / ``ErgoModelProvider``)
    including SWA ``window_size=(local_attention_window - 1, 0)``, ``window_attn_skip_freq``,
    and ``no_rope_freq`` on global NoPE layers ``(i + 1) % global_attention_every_n_layers == 0``;
  * Exact checkpoint key mapping for all 335 (5L) / 5,055 (64L) Ergo tensors, preserving
    all FP32 parameters in FP32, transposing square ``shared_up_proj`` / ``shared_down_proj``
    and ``gate_kernel``, and streaming 8-expert ``[8, in, out]`` slabs with a bounded
    single/dual-slab LRU cache on load and incremental slab re-assembly on export;
  * Fused QKV LoRA ``lora_B`` de-interleaving from Megatron GQA layout to contiguous
    ``[Q_all; K_all; V_all]`` matching vLLM ``QKVParallelLinearWithLoRA``;
  * Non-gated shared-outer 3D MoE LoRA export (``experts.w1.{lora_A,lora_B}`` and
    ``experts.w2.{lora_A,lora_B}`` with leading ``[1, ...]`` / ``[E, ...]`` axes).
"""

from __future__ import annotations

import functools
import importlib.util
import re
import warnings
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

import torch
from megatron.core.activations import squared_relu
from megatron.core.models.gpt.gpt_model import GPTModel

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import (
    HFWeightTuple,
    MegatronModelBridge,
    WeightConversionTask,
)
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ConcatenatedQKVMapping,
    split_qkv_weights,
)
from megatron.bridge.models.conversion.peft_bridge import AdapterWeightConversionTask
from megatron.bridge.models.ergo.ergo_config import ErgoModelConfig
from megatron.bridge.models.ergo.ergo_mappings import (
    ERGO_EXPERT_SLAB_RE,
    ErgoExpertNormScaleMapping,
    ErgoExpertSlabMapping,
    ErgoTransposedMapping,
)
from megatron.bridge.models.ergo.ergo_provider import ErgoModelProvider


_ERGO_GROUPED_EXPERT_PREFIX_RE = re.compile(r"decoder\.layers\.(\d+)\.mlp\.experts\.(linear_fc[12])$")
_DEFAULT_SLAB_SIZE = 8


def _ergo_settings(hf_config: Any) -> dict[str, Any]:
    """Build Megatron ``ErgoModelConfig`` / ``ErgoModelProvider`` kwargs from ``ErgoHFConfig``."""
    num_layers = int(hf_config.num_hidden_layers)
    hidden_size = int(hf_config.hidden_size)
    num_attention_heads = int(hf_config.num_attention_heads)
    num_key_value_heads = int(getattr(hf_config, "num_key_value_heads", num_attention_heads))
    head_dim = int(getattr(hf_config, "head_dim", hidden_size // num_attention_heads))
    global_every = int(getattr(hf_config, "global_attention_every_n_layers", 4))
    local_window = int(getattr(hf_config, "local_attention_window", 512))
    global_scale = getattr(hf_config, "global_attention_scale", None)
    num_dense_blocks = int(getattr(hf_config, "num_dense_blocks", 1))
    num_experts = int(getattr(hf_config, "num_experts", 0) or 0)

    is_moe = [1 if (num_experts > 0 and i >= num_dense_blocks) else 0 for i in range(num_layers)]
    is_local = [1 if (i + 1) % global_every != 0 else 0 for i in range(num_layers)]
    is_global = [1 - flag for flag in is_local]

    first_dense_ffn = int(getattr(hf_config, "first_dense_intermediate_size", None) or hf_config.intermediate_size)
    moe_ffn = int(getattr(hf_config, "moe_intermediate_size", None) or hf_config.intermediate_size)
    shared_ffn = int(getattr(hf_config, "shared_intermediate_size", 0) or 0)

    settings: dict[str, Any] = dict(
        num_layers=num_layers,
        hidden_size=hidden_size,
        num_attention_heads=num_attention_heads,
        num_query_groups=num_key_value_heads,
        kv_channels=head_dim,
        ffn_hidden_size=first_dense_ffn,
        normalization="RMSNorm",
        layernorm_epsilon=float(getattr(hf_config, "rms_norm_eps", 1e-12)),
        gated_linear_unit=False,
        activation_func=squared_relu,
        add_bias_linear=False,
        add_qkv_bias=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        qk_layernorm=True,
        attention_softmax_in_fp32=True,
        autocast_dtype=torch.bfloat16,
        share_embeddings_and_output_weights=bool(getattr(hf_config, "tie_word_embeddings", False)),
        position_embedding_type="rope",
        rotary_percent=1.0,
        rotary_base=float(getattr(hf_config, "rope_theta", 1_000_000.0)),
        rotary_interleaved=True,
        ergo_architecture=True,
        ergo_global_attention_every_n_layers=global_every,
        ergo_local_attention_window=local_window,
        ergo_global_attention_scale=global_scale,
        ergo_num_dense_blocks=num_dense_blocks,
        ergo_moe_expert_output_rms_norm=bool(getattr(hf_config, "moe_expert_output_rms_norm", True)),
        ergo_rope_theta=float(getattr(hf_config, "rope_theta", 1_000_000.0)),
        ergo_max_position_embeddings=int(getattr(hf_config, "max_position_embeddings", 1048576)),
        gradient_accumulation_fusion=importlib.util.find_spec("fused_weight_gradient_mlp_cuda") is not None,
    )

    if any(is_local):
        # HF local_attention_window includes the current token; Megatron window_size[0] excludes it.
        settings["window_size"] = (local_window - 1, 0)
        settings["window_attn_skip_freq"] = is_local
    else:
        settings["window_size"] = None
        settings["window_attn_skip_freq"] = None

    if any(is_global):
        settings["no_rope_freq"] = is_global
    else:
        settings["no_rope_freq"] = None

    if any(is_moe):
        settings.update(
            num_moe_experts=num_experts,
            moe_layer_freq=is_moe,
            moe_ffn_hidden_size=moe_ffn,
            moe_shared_expert_intermediate_size=shared_ffn if shared_ffn > 0 else None,
            moe_shared_expert_overlap=False,
            moe_router_topk=int(getattr(hf_config, "num_experts_per_tok", 8)),
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_pre_softmax=False,
            moe_router_dtype="fp32",
            moe_router_topk_scaling_factor=float(getattr(hf_config, "moe_routed_scaling_factor", 1.0)),
            moe_grouped_gemm=True,
            moe_token_dispatcher_type="alltoall",
            moe_permute_fusion=True,
            moe_router_load_balancing_type="none",
            moe_aux_loss_coeff=0.0,
            moe_router_bias_update_rate=0.0,
        )
    else:
        settings.update(
            num_moe_experts=None,
            moe_layer_freq=None,
            moe_ffn_hidden_size=None,
            moe_shared_expert_intermediate_size=None,
            moe_router_topk_scaling_factor=None,
        )

    return settings


@MegatronModelBridge.register_bridge(
    source="ErgoForCausalLM",
    target=GPTModel,
    provider=ErgoModelProvider,
    model_type="ergo",
)
class ErgoBridge(MegatronModelBridge):
    """Bridge between HuggingFace ``ErgoForCausalLM`` and Megatron-Core ``GPTModel``."""

    MODEL_CONFIG_CLASS = ErgoModelConfig
    USE_MODEL_CONFIG_FOR_CONVERSION = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Bounded 2-slab LRU cache (1 up_proj + 1 down_proj) so slab loading stays streaming.
        self._slab_import_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._slab_import_cache_maxsize: int = 2
        # Incremental export buffers keyed by slab checkpoint name; released immediately when full.
        self._slab_export_buffers: dict[str, dict[int, torch.Tensor]] = {}

    # ------------------------------------------------------------------
    # Config conversion (bidirectional)
    # ------------------------------------------------------------------

    def hf_config_to_model_config_kwargs(self, hf_config: Any) -> dict[str, Any]:
        config_kwargs = super().hf_config_to_model_config_kwargs(hf_config)
        config_kwargs.update(_ergo_settings(hf_config))
        return config_kwargs

    @classmethod
    def megatron_to_hf_config(cls, provider: Any) -> dict[str, Any]:
        hf_config = super().megatron_to_hf_config(provider)
        hf_config["model_type"] = "ergo"
        hf_config["architectures"] = ["ErgoForCausalLM"]
        hf_config["num_hidden_layers"] = int(provider.num_layers)
        hf_config["hidden_size"] = int(provider.hidden_size)
        hf_config["num_attention_heads"] = int(provider.num_attention_heads)
        hf_config["num_key_value_heads"] = int(provider.num_query_groups or provider.num_attention_heads)
        hf_config["head_dim"] = int(provider.kv_channels or (provider.hidden_size // provider.num_attention_heads))
        hf_config["rms_norm_eps"] = float(provider.layernorm_epsilon)
        hf_config["rope_theta"] = float(provider.rotary_base)
        hf_config["tie_word_embeddings"] = bool(provider.share_embeddings_and_output_weights)

        global_every = int(getattr(provider, "ergo_global_attention_every_n_layers", 4))
        hf_config["global_attention_every_n_layers"] = global_every
        if provider.window_size is not None:
            hf_config["local_attention_window"] = int(provider.window_size[0]) + 1
        else:
            hf_config["local_attention_window"] = int(getattr(provider, "ergo_local_attention_window", 512))
        global_scale = getattr(provider, "ergo_global_attention_scale", None)
        if global_scale is not None:
            hf_config["global_attention_scale"] = float(global_scale)

        num_dense_blocks = int(getattr(provider, "ergo_num_dense_blocks", 1))
        hf_config["num_dense_blocks"] = num_dense_blocks
        hf_config["first_dense_intermediate_size"] = int(provider.ffn_hidden_size)

        if provider.num_moe_experts:
            hf_config["num_experts"] = int(provider.num_moe_experts)
            hf_config["num_experts_per_tok"] = int(provider.moe_router_topk)
            hf_config["moe_intermediate_size"] = int(provider.moe_ffn_hidden_size)
            hf_config["intermediate_size"] = int(provider.moe_ffn_hidden_size)
            hf_config["shared_intermediate_size"] = int(provider.moe_shared_expert_intermediate_size or 0)
            hf_config["moe_routed_scaling_factor"] = float(provider.moe_router_topk_scaling_factor or 1.0)
            hf_config["moe_routing_method"] = "sigmoid_topk"
            hf_config["moe_load_balance_strategy"] = "deepseek"
            hf_config["moe_expert_output_rms_norm"] = bool(
                getattr(provider, "ergo_moe_expert_output_rms_norm", True)
            )
        else:
            hf_config["num_experts"] = 0
            hf_config["intermediate_size"] = int(provider.ffn_hidden_size)

        for drop_key in ("num_local_experts", "n_routed_experts", "partial_rotary_factor", "sliding_window"):
            hf_config.pop(drop_key, None)
        return hf_config

    def provider_bridge(self, hf_pretrained: Any) -> ErgoModelProvider:
        warnings.warn(
            "ErgoBridge.provider_bridge() is a legacy compatibility API; prefer "
            "AutoBridge.get_model_config() / AutoBridge.get_model() for new integrations.",
            FutureWarning,
            stacklevel=2,
        )
        return ErgoModelProvider(**self.hf_config_to_model_config_kwargs(hf_pretrained.config))

    # ------------------------------------------------------------------
    # Weight mapping registry
    # ------------------------------------------------------------------

    def _resolve_slab_size(self) -> int:
        num_experts = int(getattr(self.hf_config, "num_experts", 0) or 0) if self.hf_config is not None else 0
        if 0 < num_experts < _DEFAULT_SLAB_SIZE:
            return num_experts
        return _DEFAULT_SLAB_SIZE

    def mapping_registry(self) -> MegatronMappingRegistry:
        slab_size = self._resolve_slab_size()
        direct_mappings = {
            # Global embedding, final norm, and output head
            "embedding.word_embeddings.weight": "tok_embeddings.weight",
            "decoder.final_layernorm.weight": "norm.weight",
            "output_layer.weight": "output.weight",
            # Per-layer norms and residual gate scales (all FP32)
            "decoder.layers.*.input_layernorm.weight": "layers.*.attention_norm.weight",
            "decoder.layers.*.self_attention.q_layernorm.weight": "layers.*.attention.q_norm.weight",
            "decoder.layers.*.self_attention.k_layernorm.weight": "layers.*.attention.k_norm.weight",
            "decoder.layers.*.self_attention.linear_proj.weight": "layers.*.attention.wo.weight",
            "decoder.layers.*.post_attention_norm.weight": "layers.*.post_attention_norm.weight",
            "decoder.layers.*.post_attention_residual.scale": "layers.*.post_attention_residual.scale",
            "decoder.layers.*.pre_mlp_layernorm.weight": "layers.*.ffn_norm.weight",
            "decoder.layers.*.post_ffn_norm.weight": "layers.*.post_ffn_norm.weight",
            "decoder.layers.*.post_ffn_residual.scale": "layers.*.post_ffn_residual.scale",
            # Dense FFN (layer 0)
            "decoder.layers.*.mlp.linear_fc1.weight": "layers.*.feed_forward.up.weight",
            "decoder.layers.*.mlp.linear_fc2.weight": "layers.*.feed_forward.down.weight",
            # MoE router bias and shared-expert output norm (FP32)
            "decoder.layers.*.mlp.router.expert_bias": "layers.*.feed_forward.router_bias",
            "decoder.layers.*.mlp.shared_expert_output_norm_scale": (
                "layers.*.feed_forward.shared_expert_output_norm.scale"
            ),
        }

        mappings: list[Any] = [
            *(AutoMapping(megatron_param=m, hf_param=h) for m, h in direct_mappings.items()),
            ConcatenatedQKVMapping(
                megatron_param="decoder.layers.*.self_attention.linear_qkv.weight",
                hf_param="layers.*.attention.wqkv.weight",
            ),
            # Router gate_kernel: [hidden, num_experts] BF16 <-> [num_experts, hidden] FP32
            ErgoTransposedMapping(
                megatron_param="decoder.layers.*.mlp.router.weight",
                hf_param="layers.*.feed_forward.gate_kernel",
                load_dtype=torch.float32,
                export_dtype=torch.bfloat16,
            ),
            # Shared expert square [8192, 8192] weights MUST always transpose [in, out] <-> [out, in].
            ErgoTransposedMapping(
                megatron_param="decoder.layers.*.mlp.shared_experts.linear_fc1.weight",
                hf_param="layers.*.feed_forward.shared_up_proj",
            ),
            ErgoTransposedMapping(
                megatron_param="decoder.layers.*.mlp.shared_experts.linear_fc2.weight",
                hf_param="layers.*.feed_forward.shared_down_proj",
            ),
            # Per-expert FP32 output RMSNorm scale [num_experts, hidden] <-> EP-sharded [num_local_experts, hidden]
            ErgoExpertNormScaleMapping(
                megatron_param="decoder.layers.*.mlp.experts.expert_output_norm_scale",
                hf_param="layers.*.feed_forward.expert_output_norm.scale",
            ),
            # Routed expert 8-expert [slab_size, in, out] slabs <-> per-expert [out, in]
            ErgoExpertSlabMapping(
                megatron_param="decoder.layers.*.mlp.experts.linear_fc1.weight*",
                hf_param="layers.*.feed_forward.up_proj[*]",
                proj_name="up_proj",
                megatron_linear_name="linear_fc1",
                slab_size=slab_size,
            ),
            ErgoExpertSlabMapping(
                megatron_param="decoder.layers.*.mlp.experts.linear_fc2.weight*",
                hf_param="layers.*.feed_forward.down_proj[*]",
                proj_name="down_proj",
                megatron_linear_name="linear_fc2",
                slab_size=slab_size,
            ),
        ]
        return MegatronMappingRegistry(*mappings)

    # ------------------------------------------------------------------
    # Streaming slab cache on load + incremental slab re-assembly on export
    # ------------------------------------------------------------------

    def maybe_modify_loaded_hf_weight(
        self,
        hf_param: str | dict[str, str],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        if isinstance(hf_param, str) and ERGO_EXPERT_SLAB_RE.fullmatch(hf_param) is not None:
            cached = self._slab_import_cache.get(hf_param)
            if cached is not None:
                self._slab_import_cache.move_to_end(hf_param)
                return cached
            tensor = super().maybe_modify_loaded_hf_weight(hf_param, hf_state_dict)
            assert isinstance(tensor, torch.Tensor)
            self._slab_import_cache[hf_param] = tensor
            while len(self._slab_import_cache) > self._slab_import_cache_maxsize:
                self._slab_import_cache.popitem(last=False)
            return tensor
        return super().maybe_modify_loaded_hf_weight(hf_param, hf_state_dict)

    def load_weights_hf_to_megatron(self, *args: Any, **kwargs: Any):
        self._slab_import_cache.clear()
        try:
            return super().load_weights_hf_to_megatron(*args, **kwargs)
        finally:
            self._slab_import_cache.clear()

    def stream_weights_megatron_to_hf(self, *args: Any, **kwargs: Any):
        self._slab_export_buffers.clear()
        try:
            yield from super().stream_weights_megatron_to_hf(*args, **kwargs)
        finally:
            self._slab_export_buffers.clear()

    def maybe_modify_converted_hf_weight(
        self,
        task: WeightConversionTask,
        converted_weights_dict: Dict[str, torch.Tensor],
        hf_state_dict: Mapping[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        del hf_state_dict
        if not getattr(task.mapping, "is_ergo_slab_export", False):
            return converted_weights_dict
        if not converted_weights_dict:
            return {}

        mapping: ErgoExpertSlabMapping = task.mapping  # type: ignore[assignment]
        assert mapping.layer_id is not None and mapping.expert_idx is not None
        slab_size = mapping.slab_size
        ep_size = mapping.ep_size
        layer_id = mapping.layer_id
        proj_name = mapping.proj_name

        # Determine global expert count for EP>1 index reconstruction.
        num_experts = 0
        if self.hf_config is not None:
            num_experts = int(getattr(self.hf_config, "num_experts", 0) or 0)
        if num_experts <= 0 and task.megatron_module is not None:
            cfg = getattr(task.megatron_module, "config", None)
            num_experts = int(getattr(cfg, "num_moe_experts", 0) or 0)

        ready: Dict[str, torch.Tensor] = {}
        for _, tensor in converted_weights_dict.items():
            if ep_size > 1 and tensor.ndim == 3 and tensor.shape[0] == ep_size and num_experts > 0:
                experts_per_rank = num_experts // ep_size
                local_expert_idx = mapping.expert_idx % experts_per_rank
                pairs = [
                    (local_expert_idx + ep_rank_i * experts_per_rank, tensor[ep_rank_i])
                    for ep_rank_i in range(ep_size)
                ]
            else:
                pairs = [(mapping.expert_idx, tensor)]

            for global_expert_idx, w_in_out in pairs:
                slab_start = (global_expert_idx // slab_size) * slab_size
                expected_slab_len = (
                    min(slab_size, num_experts - slab_start) if num_experts > 0 else slab_size
                )
                slab_key = (
                    f"layers.{layer_id}.feed_forward.{proj_name}[{slab_start}:{slab_start + expected_slab_len}]"
                )
                slot = global_expert_idx - slab_start
                buf = self._slab_export_buffers.setdefault(slab_key, {})
                buf[slot] = w_in_out.detach().cpu().contiguous()
                if len(buf) == expected_slab_len:
                    completed = self._slab_export_buffers.pop(slab_key)
                    ready[slab_key] = torch.stack([completed[j] for j in range(expected_slab_len)], dim=0).contiguous()

        return ready

    # ------------------------------------------------------------------
    # LoRA adapter export hooks: QKV de-interleave + shared-outer MoE 3D
    # ------------------------------------------------------------------

    def _is_fused_qkv(self, hf_weight_names: Iterable[str]) -> bool:
        """Recognize Ergo's single concatenated ``layers.{i}.attention.wqkv.weight``."""
        names = list(hf_weight_names)
        return len(names) == 1 and names[0].endswith(".attention.wqkv.weight")

    def _infer_qkv_projection_from_name(self, hf_name: str) -> Optional[str]:
        if hf_name.endswith(".attention.wqkv.weight"):
            return "wqkv"
        return super()._infer_qkv_projection_from_name(hf_name)

    def _split_qkv_linear_out_weight(
        self,
        megatron_model: Union[GPTModel, List[GPTModel]],
        linear_out_weight: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """De-interleave Megatron GQA ``linear_qkv`` ``lora_B`` to contiguous ``[Q_all; K_all; V_all]``."""
        model = megatron_model[0] if isinstance(megatron_model, list) else megatron_model
        feature_dim = linear_out_weight.shape[-1] if linear_out_weight.ndim == 2 else None
        q_out, k_out, v_out = split_qkv_weights(model.config, linear_out_weight, feature_dim=feature_dim)
        return {"wqkv": torch.cat((q_out, k_out, v_out), dim=0).contiguous()}

    def _make_lora_param_name(self, base_name: str, megatron_adapter_suffix: str) -> Optional[str]:
        """Translate Ergo checkpoint base name to vLLM ``model.layers.{i}...`` LoRA tensor name."""
        slab_match = ERGO_EXPERT_SLAB_RE.fullmatch(base_name)
        if slab_match is not None:
            layer_id = slab_match.group(2)
            proj_name = slab_match.group(3)
            slot_name = "w1" if proj_name == "up_proj" else "w2"
            base_name = f"layers.{layer_id}.feed_forward.experts.{slot_name}"
        name = super()._make_lora_param_name(base_name, megatron_adapter_suffix)
        if name is not None and name.startswith("layers."):
            return f"model.{name}"
        return name

    def _stream_shared_outer_adapter_weights(
        self,
        megatron_model: List[GPTModel],
        mapping_registry: MegatronMappingRegistry,
        adapter_task: AdapterWeightConversionTask,
        linear_in_tensor: torch.Tensor,
        linear_out_tensor: torch.Tensor,
        num_moe_experts: int,
        cpu: bool,
        expand_shared_outer: bool,
        stack_3d_moe: bool = False,
        source_names: Optional[Tuple[str, str]] = None,
        with_megatron_names: bool = False,
    ) -> Iterable[HFWeightTuple]:
        """Stream Ergo non-gated shared-outer MoE LoRA weights without slab-suffix corruption.

        * ``stack_3d_moe=True`` (vLLM ``enable_moe_shared_loras=True``, ``is_3d_lora_weight=True``,
          ``is_non_gated_moe=True``):
            - ``model.layers.{L}.feed_forward.experts.w1.lora_A.weight``: ``[1, r, hidden]``
            - ``model.layers.{L}.feed_forward.experts.w1.lora_B.weight``: ``[E, moe_inter, r]``
            - ``model.layers.{L}.feed_forward.experts.w2.lora_A.weight``: ``[E, r, moe_inter]``
            - ``model.layers.{L}.feed_forward.experts.w2.lora_B.weight``: ``[1, hidden, r]``
        * ``stack_3d_moe=False, expand_shared_outer=False``:
            Shared side emitted as ``[1, ...]`` under ``model.layers.{L}.feed_forward.experts.{up_proj,down_proj}``,
            per-expert side emitted as 2D per expert under
            ``model.layers.{L}.feed_forward.experts.{e}.{up_proj,down_proj}``.
        * ``stack_3d_moe=False, expand_shared_outer=True``:
            Both sides emitted as 2D per expert under
            ``model.layers.{L}.feed_forward.experts.{e}.{up_proj,down_proj}``.
        """
        match = _ERGO_GROUPED_EXPERT_PREFIX_RE.search(adapter_task.global_base_prefix)
        if match is None:
            yield from super()._stream_shared_outer_adapter_weights(
                megatron_model,
                mapping_registry,
                adapter_task,
                linear_in_tensor,
                linear_out_tensor,
                num_moe_experts,
                cpu,
                expand_shared_outer=expand_shared_outer,
                stack_3d_moe=stack_3d_moe,
                source_names=source_names,
                with_megatron_names=with_megatron_names,
            )
            return

        layer_id = int(match.group(1))
        linear_name = match.group(2)
        is_fc1 = linear_name == "linear_fc1"
        slot_name = "w1" if is_fc1 else "w2"
        proj_name = "up_proj" if is_fc1 else "down_proj"
        experts_stem = f"model.layers.{layer_id}.feed_forward.experts"

        in_name, out_name = source_names if source_names is not None else (None, None)
        emit_in = functools.partial(self._make_hf_weight, in_name, with_megatron_names)
        emit_out = functools.partial(self._make_hf_weight, out_name, with_megatron_names)

        def _gather_full_3d(side_tensor: torch.Tensor) -> torch.Tensor:
            if side_tensor.ndim == 2:
                out_t = side_tensor.unsqueeze(0)
            else:
                gathered = self._gather_expert_adapter_weight(side_tensor)
                if gathered is None:
                    out_t = side_tensor
                else:
                    out_t = torch.stack(
                        [
                            self._select_expert_adapter_weight(side_tensor, gathered, idx, num_moe_experts)
                            for idx in range(num_moe_experts)
                        ],
                        dim=0,
                    )
            out_t = out_t.contiguous()
            return out_t.cpu() if cpu else out_t

        if stack_3d_moe:
            lora_a_3d = _gather_full_3d(linear_in_tensor)
            lora_b_3d = _gather_full_3d(linear_out_tensor)
            yield emit_in(f"{experts_stem}.{slot_name}.lora_A.weight", lora_a_3d)
            yield emit_out(f"{experts_stem}.{slot_name}.lora_B.weight", lora_b_3d)
            return

        for side_tensor, lora_suffix, emit in (
            (linear_in_tensor, ".lora_A.weight", emit_in),
            (linear_out_tensor, ".lora_B.weight", emit_out),
        ):
            if side_tensor.ndim == 2 and not expand_shared_outer:
                shared = side_tensor.cpu() if cpu else side_tensor
                yield emit(f"{experts_stem}.{proj_name}{lora_suffix}", shared.unsqueeze(0).contiguous())
            elif side_tensor.ndim == 2 and expand_shared_outer:
                shared = side_tensor.cpu() if cpu else side_tensor
                for expert_idx in range(num_moe_experts):
                    yield emit(f"{experts_stem}.{expert_idx}.{proj_name}{lora_suffix}", shared)
            else:
                gathered = self._gather_expert_adapter_weight(side_tensor)
                for expert_idx in range(num_moe_experts):
                    piece = self._select_expert_adapter_weight(side_tensor, gathered, expert_idx, num_moe_experts)
                    if cpu:
                        piece = piece.cpu()
                    yield emit(f"{experts_stem}.{expert_idx}.{proj_name}{lora_suffix}", piece.contiguous())
