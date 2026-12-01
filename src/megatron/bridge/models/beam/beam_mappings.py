# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2026 Reflection AI. All rights reserved.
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

"""Beam parameter mappings: full-width attention-gate packing and packed NVFP4 expert scales.

Each query group contains ``[Q, gate, K, V]``. Q and gate each have
``heads_per_group * head_dim`` rows; K and V each have ``head_dim`` rows.
TP/PP communication uses the inherited AutoMapping delegate.
"""

from typing import Tuple

import torch

from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    GatedMLPMapping,
    MegatronParamMapping,
    QKVGMapping,
)
from megatron.bridge.models.conversion.utils import get_module_and_param_from_name, remove_non_pickleables


def _geometry(config) -> Tuple[int, int, int, int]:
    """Return ``(head_num, num_query_groups, heads_per_group, head_size)``."""
    head_num = config.num_attention_heads
    num_query_groups = config.num_query_groups or head_num
    heads_per_group = head_num // num_query_groups
    head_size = config.kv_channels or (config.hidden_size // head_num)
    return head_num, num_query_groups, heads_per_group, head_size


def merge_qkv_gate_weights(config, q, k, v, g) -> torch.Tensor:
    """Interleave Q, K, V and a full-width gate into Megatron's ``linear_qkv``."""
    head_num, num_query_groups, heads_per_group, head_size = _geometry(config)
    hidden_size = q.shape[-1]

    if g.shape[0] != head_num * head_size:
        raise ValueError(
            f"Beam gate_proj should emit num_heads*head_dim={head_num * head_size} rows, got {tuple(g.shape)}."
        )

    width = heads_per_group * head_size
    blocks = [
        weight.reshape(num_query_groups, rows, hidden_size)
        for weight, rows in zip((q, g, k, v), (width, width, head_size, head_size))
    ]
    return torch.cat(blocks, dim=1).reshape(-1, hidden_size)


def split_qkv_gate_weights(config, qkv: torch.Tensor):
    """Inverse of :func:`merge_qkv_gate_weights`; returns ``(q, k, v, g)``."""
    _, groups, heads_per_group, head_size = _geometry(config)
    width = heads_per_group * head_size
    rows = qkv.reshape(groups, -1, qkv.shape[-1])
    q, g, k, v = torch.split(rows, [width, width, head_size, head_size], dim=1)
    return tuple(weight.reshape(-1, qkv.shape[-1]) for weight in (q, k, v, g))


class BeamQKVGateMapping(QKVGMapping):
    """Fuse Q/K/V and a full-width attention gate for Beam."""

    def hf_to_megatron(self, hf_weights: dict[str, torch.Tensor], megatron_module: torch.nn.Module) -> torch.Tensor:
        """Pack the full-width gate with Q/K/V and distribute the fused weight."""
        merged = None
        if self.tp_rank == 0:
            if hf_weights["q"].ndim == 1:
                raise NotImplementedError("BeamQKVGateMapping handles weights only.")
            config = self._get_config(megatron_module)
            merged = merge_qkv_gate_weights(config, hf_weights["q"], hf_weights["k"], hf_weights["v"], hf_weights["g"])
        return self._tp_mapping.hf_to_megatron(merged, megatron_module)

    def megatron_to_hf(
        self, megatron_weights: torch.Tensor | None, megatron_module: torch.nn.Module | None
    ) -> dict[str, torch.Tensor]:
        """Gather the fused weight and split Beam's four attention projections."""
        if megatron_weights is not None:
            megatron_weights = self.maybe_dequantize(megatron_weights)

        config = None
        if megatron_module is not None:
            config = remove_non_pickleables(self._get_config(megatron_module), max_depth=3)
        config = self.broadcast_obj_from_pp_rank(config, "beam_qkvg_config")

        packed_dict = self._tp_mapping.megatron_to_hf(megatron_weights, megatron_module)
        if not packed_dict:
            return {}
        packed = next(iter(packed_dict.values()))
        if packed.ndim == 1:
            raise NotImplementedError("BeamQKVGateMapping handles weights only.")
        q, k, v, g = split_qkv_gate_weights(config, packed)
        return {
            self.hf_param["q"]: q,
            self.hf_param["k"]: k,
            self.hf_param["v"]: v,
            self.hf_param["g"]: g,
        }


#: dtype of each packed expert parameter kind, by name prefix (``weight_packed{E}``, ``weight_block_scale{E}``).
PACKED_EXPERT_PARAM_DTYPES = {"weight_packed": torch.uint8, "weight_block_scale": torch.float8_e4m3fn}


def _packed_param_kind(megatron_param: str) -> str:
    """Return the packed parameter kind (``weight_packed`` / ``weight_block_scale``) a mapping targets."""
    leaf = megatron_param.rsplit(".", 1)[-1]
    for prefix in PACKED_EXPERT_PARAM_DTYPES:
        if leaf.startswith(prefix):
            return prefix
    raise ValueError(f"{megatron_param} is not a packed NVFP4 expert code or block-scale parameter")


def check_nvfp4_expert_tensor(
    tensor: torch.Tensor, hf_name: str, *, dtype: torch.dtype, shape: tuple[int, ...]
) -> torch.Tensor:
    """Return an NVFP4 expert tensor of a ModelOpt export after checking its dtype and shape.

    The packed parameters copy the checkpoint's bytes as they are, so a tensor of another dtype must not be
    converted (an fp32 code of 1.75 would land as the byte 1) and a tensor of another shape must not be fused
    (an up row would land in the gate half). ``int8`` codes, the other safetensors dtype ModelOpt exports use,
    are viewed as ``uint8``.

    Args:
        tensor: The loaded HF tensor.
        hf_name: Its checkpoint name, for the error message.
        dtype: The dtype the packed parameter stores.
        shape: The shape this projection must have.
    """
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{hf_name}: expected a tensor, got {type(tensor).__name__}")
    if dtype is torch.uint8 and tensor.dtype is torch.int8:
        tensor = tensor.view(torch.uint8)
    if tensor.dtype != dtype:
        raise ValueError(
            f"{hf_name}: expected a {dtype} tensor of a ModelOpt NVFP4 export, found {tensor.dtype}; packed experts "
            "copy the checkpoint's bytes and never convert them"
        )
    if tuple(tensor.shape) != tuple(shape):
        raise ValueError(f"{hf_name}: expected shape {tuple(shape)} for this projection, found {tuple(tensor.shape)}")
    return tensor


class NVFP4PackedGatedMLPMapping(GatedMLPMapping):
    """ModelOpt ``gate_proj`` / ``up_proj`` codes or block scales onto a packed ``linear_fc1`` parameter.

    Each half is checked against the packed parameter (dtype of the kind, ``[rows / 2, columns]`` of the fused
    parameter across expert TP) before the gate rows are placed in front of the up rows.
    """

    def hf_to_megatron(self, hf_weights: dict[str, torch.Tensor], megatron_module: torch.nn.Module) -> torch.Tensor:
        """Check both halves, then fuse them as :class:`GatedMLPMapping` does."""
        kind = _packed_param_kind(self.megatron_param)
        normalized_param = self._normalize_expert_param_name(self.megatron_param)
        _, target_param = get_module_and_param_from_name(megatron_module, normalized_param)
        rows_per_projection = target_param.shape[0] * self.tp_size // 2
        shape = (rows_per_projection, *target_param.shape[1:])
        checked = {
            key: check_nvfp4_expert_tensor(
                hf_weights[key], self.hf_param[key], dtype=PACKED_EXPERT_PARAM_DTYPES[kind], shape=shape
            )
            for key in ("gate", "up")
        }
        return super().hf_to_megatron(checked, megatron_module)


class NVFP4PackedExpertMapping(AutoMapping):
    """ModelOpt ``down_proj`` codes or block scales onto a packed ``linear_fc2`` parameter.

    The tensor is checked against the packed parameter (dtype of the kind, ``[rows, columns]`` across expert TP,
    which splits the packed columns of the row-parallel projection) before the ordinary import.
    """

    def hf_to_megatron(self, hf_weights: torch.Tensor, megatron_module: torch.nn.Module) -> torch.Tensor:
        """Check the tensor, then import it as :class:`AutoMapping` does."""
        kind = _packed_param_kind(self.megatron_param)
        normalized_param = self._normalize_expert_param_name(self.megatron_param)
        _, target_param = get_module_and_param_from_name(megatron_module, normalized_param)
        shape = (target_param.shape[0], target_param.shape[1] * self.tp_size)
        checked = check_nvfp4_expert_tensor(
            hf_weights, self.hf_param, dtype=PACKED_EXPERT_PARAM_DTYPES[kind], shape=shape
        )
        return super().hf_to_megatron(checked, megatron_module)


class NVFP4GlobalScaleMapping(MegatronParamMapping[dict[str, torch.Tensor]]):
    """Map ModelOpt per-tensor NVFP4 scales (``weight_scale_2``, 0-dim fp32) onto a per-row fp32 parameter.

    Packed NVFP4 experts keep the checkpoint's per-tensor scale once per output row
    (``weight_global_scale{i}``, ``[out]``). ``hf_param`` lists the projections whose rows the Megatron parameter
    concatenates, in order: ``{"gate": ..., "up": ...}`` for the fused ``linear_fc1`` (gate rows before up rows)
    and ``{"down": ...}`` for ``linear_fc2``. Every row of a projection carries that projection's scalar, so the
    import expands each scalar over its rows and the export collapses uniform rows back to the scalar. The codes
    and block scales of the same experts go through ``GatedMLPMapping`` / ``AutoMapping`` unchanged.

    The per-row scale is the same scalar on every expert-TP rank of a projection, so no TP scatter or gather is
    needed; expert parallelism is handled like every other expert parameter.
    """

    def __init__(self, megatron_param: str, hf_param: dict[str, str]):
        if not isinstance(hf_param, dict) or not hf_param:
            raise ValueError("NVFP4GlobalScaleMapping needs an ordered dict of projection -> HF weight_scale_2 name.")
        super().__init__(megatron_param, dict(hf_param))

    def _rows_per_projection(self, total_rows: int) -> int:
        if total_rows % len(self.hf_param):
            raise ValueError(
                f"{self.megatron_param}: {total_rows} rows cannot be split evenly over {len(self.hf_param)} projections"
            )
        return total_rows // len(self.hf_param)

    def hf_to_megatron(self, hf_weights: dict[str, torch.Tensor], megatron_module: torch.nn.Module) -> torch.Tensor:
        """Expand each projection's scalar over its rows of the local parameter."""
        normalized_param = self._normalize_expert_param_name(self.megatron_param)
        _, target_param = get_module_and_param_from_name(megatron_module, normalized_param)
        rows = self._rows_per_projection(target_param.shape[0])
        parts = []
        for key, hf_name in self.hf_param.items():
            scale = hf_weights[key]
            if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32:
                raise ValueError(
                    f"{hf_name}: expected the float32 per-tensor scale (weight_scale_2) of a ModelOpt NVFP4 export, "
                    f"found {getattr(scale, 'dtype', type(scale).__name__)}"
                )
            if scale.numel() != 1:
                raise ValueError(f"{hf_name}: expected a scalar per-tensor scale, got shape {tuple(scale.shape)}")
            scale = scale.reshape(())
            if not torch.isfinite(scale) or scale <= 0:
                raise ValueError(f"{hf_name}: the per-tensor scale must be finite and positive, got {scale.item()}")
            parts.append(scale.expand(rows))
        return torch.cat(parts, dim=0).to(device=target_param.device)

    def megatron_to_hf(
        self, megatron_weights: torch.Tensor | None, megatron_module: torch.nn.Module | None
    ) -> dict[str, torch.Tensor]:
        """Collapse each projection's rows to the scalar ModelOpt stores; uniform rows are required."""
        megatron_weights = self.broadcast_from_pp_rank(megatron_weights, cache_key=str(self.hf_param))
        if megatron_weights is None:
            return {}
        rows = self._rows_per_projection(megatron_weights.shape[0])
        result: dict[str, torch.Tensor] = {}
        for index, (_, hf_name) in enumerate(self.hf_param.items()):
            block = megatron_weights[index * rows : (index + 1) * rows]
            if not torch.equal(block, block[:1].expand_as(block)):
                raise ValueError(
                    f"{hf_name}: the per-row tensor scales differ, so this projection has no single ModelOpt "
                    "weight_scale_2 (only experts loaded from a ModelOpt NVFP4 checkpoint can be exported)"
                )
            scalar = block[:1].clone()
            if self.is_expert:
                gathered = self.gather_from_ep_ranks(scalar, megatron_module, hf_name)
                result.update({name: value.reshape(()) for name, value in gathered.items()})
            else:
                result[hf_name] = scalar.reshape(())
        return result
