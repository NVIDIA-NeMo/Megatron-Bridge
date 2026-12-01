# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ergo-specific checkpoint parameter mappings.

Handles:
  1. ``ErgoTransposedMapping``: unconditional 2D ``[in, out] <-> [out, in]`` transpose for
     square ``shared_up_proj`` / ``shared_down_proj`` (``[8192, 8192]``) and ``gate_kernel``
     (``[8192, 256]`` BF16 <-> ``[256, 8192]`` FP32).
  2. ``ErgoExpertNormScaleMapping``: EP-sharded FP32 ``expert_output_norm_scale``
     (``[num_local_experts, hidden]`` <-> ``[num_experts, hidden]``).
  3. ``ErgoExpertSlabMapping``: 8-expert ``[slab_size, in, out]`` checkpoint slabs
     (``layers.{i}.feed_forward.{up_proj,down_proj}[s:s+8]``) <-> per-expert Megatron
     ``[out, in]`` weights with optional load-time SM100 MXFP8 ``(1, 32) UE8M0``
     quantize-dequantize when ``config.ergo_static_mxfp8_expert_dq=True``.
"""

from __future__ import annotations

import re
from typing import Dict, Optional, Tuple

import torch
import torch.distributed
import torch.nn as nn

from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    LocalHFParamSpec,
    MegatronParamMapping,
)
from megatron.bridge.models.ergo.ergo_ops import mxfp8_e4m3_quantize_dequantize

# Register Ergo custom module types with AutoMapping.
AutoMapping.register_module_type("ErgoOutputLayer", "column")
AutoMapping.register_module_type("ErgoTopKRouter", "replicated")
AutoMapping.register_module_type("ErgoRMSNorm", "replicated")
AutoMapping.register_module_type("ErgoResidual", "replicated")
AutoMapping.register_module_type("ErgoMoELayer", "replicated")
AutoMapping.register_module_type("ErgoSelfAttention", "replicated")
AutoMapping.register_module_type("ErgoTransformerLayer", "replicated")
AutoMapping.register_module_type("SharedExpertMLP", "column")

ERGO_EXPERT_SLAB_RE = re.compile(r"^(layers\.(\d+)\.feed_forward\.(up_proj|down_proj))\[(\d+):(\d+)\]$")


class ErgoTransposedMapping(AutoMapping):
    """Unconditional 2D transpose mapping ``[in, out] <-> [out, in]``.

    Required for Ergo's ``gate_kernel`` (``[8192, 256]``), ``shared_up_proj``
    (``[8192, 8192]``), and ``shared_down_proj`` (``[8192, 8192]``). Square
    matrices cannot use shape-heuristic transposition and must always transpose.
    """

    def __init__(
        self,
        megatron_param: str,
        hf_param: str,
        *,
        load_dtype: Optional[torch.dtype] = None,
        export_dtype: Optional[torch.dtype] = None,
    ) -> None:
        super().__init__(megatron_param, hf_param, permute_dims=(1, 0))
        self.load_dtype = load_dtype
        self.export_dtype = export_dtype

    def local_hf_param_specs(self, global_param_name: Optional[str] = None) -> tuple[LocalHFParamSpec, ...]:
        del global_param_name
        return ()

    def hf_to_megatron(self, hf_weights: torch.Tensor, megatron_module: nn.Module) -> torch.Tensor:
        if hf_weights is not None and self.load_dtype is not None:
            hf_weights = hf_weights.to(dtype=self.load_dtype)
        return super().hf_to_megatron(hf_weights, megatron_module)

    def megatron_to_hf(
        self,
        megatron_weights: Optional[torch.Tensor],
        megatron_module: Optional[nn.Module],
    ) -> Dict[str, torch.Tensor]:
        converted = super().megatron_to_hf(megatron_weights, megatron_module)
        if not converted:
            return converted
        out: Dict[str, torch.Tensor] = {}
        for k, v in converted.items():
            tensor = v.contiguous()
            if self.export_dtype is not None and tensor.is_floating_point():
                tensor = tensor.to(dtype=self.export_dtype)
            out[k] = tensor
        return out

    def resolve(self, captures: Tuple[str, ...]) -> "ErgoTransposedMapping":
        resolved_megatron_param, resolved_hf_param = self._resolve_names(captures)
        return type(self)(
            resolved_megatron_param,
            resolved_hf_param,
            load_dtype=self.load_dtype,
            export_dtype=self.export_dtype,
        )


class ErgoExpertNormScaleMapping(MegatronParamMapping[torch.Tensor]):
    """Map FP32 ``expert_output_norm.scale`` (``[E, H]``) <-> EP-sharded ``[E/EP, H]``."""

    def __init__(self, megatron_param: str, hf_param: str) -> None:
        super().__init__(megatron_param, hf_param)

    def local_hf_param_specs(self, global_param_name: Optional[str] = None) -> tuple[LocalHFParamSpec, ...]:
        del global_param_name
        return ()

    def hf_to_megatron(self, hf_weights: torch.Tensor, megatron_module: nn.Module) -> torch.Tensor:
        target_param = getattr(megatron_module, "expert_output_norm_scale", None)
        target_device = (
            target_param.device
            if isinstance(target_param, torch.Tensor)
            else next(megatron_module.parameters()).device
        )
        num_experts = hf_weights.shape[0]
        if self.ep_size > 1:
            if num_experts % self.ep_size != 0:
                raise ValueError(f"num_experts={num_experts} must be divisible by ep_size={self.ep_size}.")
            per_rank = num_experts // self.ep_size
            start = self.ep_rank * per_rank
            local_slice = hf_weights[start : start + per_rank]
        else:
            local_slice = hf_weights
        return local_slice.to(device=target_device, dtype=torch.float32).contiguous()

    def megatron_to_hf(
        self,
        megatron_weights: Optional[torch.Tensor],
        megatron_module: Optional[nn.Module],
    ) -> Dict[str, torch.Tensor]:
        del megatron_module
        megatron_weights = self.broadcast_from_pp_rank(megatron_weights, cache_key=str(self.hf_param))
        if megatron_weights is None:
            return {}
        megatron_weights = self.maybe_dequantize(megatron_weights).contiguous()
        if self.ep_size > 1:
            gathered = [torch.empty_like(megatron_weights) for _ in range(self.ep_size)]
            torch.distributed.all_gather(gathered, megatron_weights, group=self.ep_group)
            full = torch.cat(gathered, dim=0).contiguous()
        else:
            full = megatron_weights
        return {str(self.hf_param): full.to(dtype=torch.float32)}

    def resolve(self, captures: Tuple[str, ...]) -> "ErgoExpertNormScaleMapping":
        resolved_megatron_param, resolved_hf_param = self._resolve_names(captures)
        return type(self)(resolved_megatron_param, resolved_hf_param)


class ErgoExpertSlabMapping(AutoMapping):
    """Map one Megatron routed expert ``[out, in]`` <-> its 8-expert ``[slab_size, in, out]`` slab.

    On load:
      * Extracts ``slab[expert_idx - slab_start].t().contiguous()`` (``[out, in]``).
      * When ``config.ergo_static_mxfp8_expert_dq=True``, quantize-dequantizes along
        ``dim=-1`` (``in_features``) using SM100 CuTe-DSL ``(1, 32) UE8M0`` E4M3 so
        the frozen BF16 base matches vLLM's DeepGEMM MXFP8 weight grid bit-for-bit.
      * Delegates ETP sharding and device copy to ``AutoMapping``.

    On export:
      * ``AutoMapping.megatron_to_hf`` handles PP broadcast, ETP gather, and EP
        all-gather (returning ``[in, out]`` for ``EP=1`` or ``[ep_size, in, out]`` for
        ``EP>1`` because ``permute_dims=(1, 0)`` is applied on the trailing 2 dims).
      * ``ErgoBridge.maybe_modify_converted_hf_weight`` re-assembles completed
        ``[slab_size, in, out]`` slabs and releases buffers immediately.
    """

    is_grouped_export = False
    is_ergo_slab_export = True

    def __init__(
        self,
        megatron_param: str,
        hf_param: str,
        *,
        proj_name: str,
        megatron_linear_name: str,
        slab_size: int = 8,
        layer_id: Optional[int] = None,
        expert_idx: Optional[int] = None,
        slab_start: Optional[int] = None,
    ) -> None:
        super().__init__(megatron_param, hf_param)
        self.proj_name = proj_name
        self.megatron_linear_name = megatron_linear_name
        self.slab_size = slab_size
        self.layer_id = layer_id
        self.expert_idx = expert_idx
        self.slab_start = slab_start
        self.allow_hf_name_mismatch = True

    def local_hf_param_specs(self, global_param_name: Optional[str] = None) -> tuple[LocalHFParamSpec, ...]:
        del global_param_name
        return ()

    def hf_to_megatron(self, hf_weights: torch.Tensor, megatron_module: nn.Module) -> torch.Tensor:
        assert self.expert_idx is not None and self.slab_start is not None, (
            f"ErgoExpertSlabMapping must be resolved before hf_to_megatron: {self.megatron_param}"
        )
        local_slot = self.expert_idx - self.slab_start
        expert_in_out = hf_weights[local_slot] if hf_weights.ndim == 3 else hf_weights
        w_out_in = expert_in_out.t().contiguous()

        config = self._get_config(megatron_module)
        if getattr(config, "ergo_static_mxfp8_expert_dq", False):
            # Run on CUDA if available so SM100 CuTe-DSL path matches vLLM bitwise.
            if torch.cuda.is_available() and not w_out_in.is_cuda:
                dq = mxfp8_e4m3_quantize_dequantize(w_out_in.cuda()).to(dtype=expert_in_out.dtype)
                first_param = next(megatron_module.parameters(), None)
                target_dev = first_param.device if first_param is not None else expert_in_out.device
                w_out_in = dq.to(device=target_dev)
            else:
                w_out_in = mxfp8_e4m3_quantize_dequantize(w_out_in).to(dtype=expert_in_out.dtype)

        return super().hf_to_megatron(w_out_in, megatron_module)

    def megatron_to_hf(
        self,
        megatron_weights: Optional[torch.Tensor],
        megatron_module: Optional[nn.Module],
    ) -> Dict[str, torch.Tensor]:
        converted = super().megatron_to_hf(megatron_weights, megatron_module)
        if not converted:
            return converted
        # Transpose each gathered [..., out, in] tensor back to [..., in, out] for slab assembly.
        return {k: v.transpose(-1, -2).contiguous() for k, v in converted.items()}

    def resolve(self, captures: Tuple[str, ...]) -> "ErgoExpertSlabMapping":
        if len(captures) != 2:
            raise ValueError(
                f"ErgoExpertSlabMapping expects 2 wildcard captures (layer_id, expert_idx), got {captures!r}."
            )
        layer_id = int(captures[0])
        expert_idx = int(captures[1])
        slab_start = (expert_idx // self.slab_size) * self.slab_size
        slab_end = slab_start + self.slab_size
        resolved_megatron = f"decoder.layers.{layer_id}.mlp.experts.{self.megatron_linear_name}.weight{expert_idx}"
        resolved_hf = f"layers.{layer_id}.feed_forward.{self.proj_name}[{slab_start}:{slab_end}]"
        return ErgoExpertSlabMapping(
            megatron_param=resolved_megatron,
            hf_param=resolved_hf,
            proj_name=self.proj_name,
            megatron_linear_name=self.megatron_linear_name,
            slab_size=self.slab_size,
            layer_id=layer_id,
            expert_idx=expert_idx,
            slab_start=slab_start,
        )
