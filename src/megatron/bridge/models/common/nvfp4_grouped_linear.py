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

"""Frozen routed experts kept in the ModelOpt NVFP4 checkpoint layout, as a drop-in for TE's grouped linear.

:class:`NVFP4GroupedLinear` has the constructor and the ``forward(x, m_splits) -> (out, None)`` contract of
Megatron-Core's ``TEColumnParallelGroupedLinear`` / ``TERowParallelGroupedLinear``, so ``TEGroupedMLP`` drives it
unchanged (activation, probs, bias, recompute and dispatcher handling are reused) and Bridge's per-expert LoRA wraps
it like any grouped expert linear. Every local expert keeps three frozen parameters in checkpoint orientation
``[out, in]``, packed along the contraction dim:

- ``weight_packed{i}``: ``uint8`` ``[out, in // 2]``, two fp4 e2m1 codes per byte (even column in the low nibble);
- ``weight_block_scale{i}``: ``float8_e4m3fn`` ``[out, in // 16]``, one scale per 16 contiguous columns;
- ``weight_global_scale{i}``: ``float32`` ``[out]``, the checkpoint's per-tensor scale repeated per output row, so
  the fused gate/up projection carries the two tensor scales of its halves exactly.

That is 0.5625 bytes per parameter plus 4 bytes per row. :class:`NVFP4GroupedMM` dequantizes one expert at a time
into a transient ``[E, out, in]`` operand of the activation dtype, runs ``torch._grouped_mm`` on it and re-dequantizes
in backward instead of saving the operand, so the experts stay packed at steady state. No FP4 tensor cores are
needed: the GEMMs run in bf16 on Hopper or Blackwell alike. The weights receive no gradient (they are frozen under
LoRA), and the scale parameters are marked ``keep_in_fp32`` so ``Float16Module`` leaves their dtypes alone.

The module only imports Megatron-Core and the pack/unpack helpers, so it can move next to ``TEGroupedMLP`` later.
:func:`validate_packed_expert_config` states what a training run needs to use the packed experts;
``ConfigContainer`` calls it with the facts of the run.
"""

import dataclasses
import logging
from typing import Callable, Iterable, Optional, Sequence, Tuple

import torch
from megatron.core import process_groups_config
from megatron.core.dist_checkpointing.mapping import ShardedStateDict
from megatron.core.dist_checkpointing.utils import replace_prefix_for_sharding
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.layers import set_tensor_model_parallel_attributes
from megatron.core.transformer.module import MegatronModule, mark_keep_in_fp32
from megatron.core.transformer.moe.experts import GroupedMLPSubmodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.utils import ensure_metadata_has_dp_cp_group, make_sharded_tensors_for_checkpoint
from megatron.core.utils import divide, get_pg_rank, get_pg_size
from torch import nn

from megatron.bridge.models.conversion.quantization_utils import (
    NVFP4_BLOCK_SIZE,
    dequantize_nvfp4,
    is_nvfp4_export,
    quantize_nvfp4_modelopt,
)


logger = logging.getLogger(__name__)

#: Per-expert parameter name prefixes; the local expert index follows directly (``weight_packed0``).
PACKED_EXPERT_PARAM_PREFIXES: Tuple[str, str, str] = ("weight_packed", "weight_block_scale", "weight_global_scale")


def _grouped_mm(x: torch.Tensor, mat2: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """``out[offs[e-1]:offs[e]] = x[offs[e-1]:offs[e]] @ mat2[e]`` for every group ``e``.

    Runs ``torch._grouped_mm`` on CUDA (``mat2`` may be a transposed view) and a per-group loop elsewhere.
    """
    if x.shape[0] == 0:
        return x.new_empty((0, mat2.shape[-1]))
    # TODO(#7199): Check CUDA capability and operand dtype before the private grouped GEMM;
    # reject unsupported devices (including sm80) clearly or use the per-group fallback.
    if x.is_cuda:
        return torch._grouped_mm(x, mat2, offs=offs)
    out = x.new_empty((x.shape[0], mat2.shape[-1]))
    start = 0
    for group, end in enumerate(offs.tolist()):
        if end > start:
            torch.matmul(x[start:end], mat2[group], out=out[start:end])
        start = end
    return out


def _dequantize_experts(
    packed: Sequence[torch.Tensor],
    block_scales: Sequence[torch.Tensor],
    global_scales: Sequence[torch.Tensor],
    dtype: torch.dtype,
) -> torch.Tensor:
    """Decode the local experts into one ``[E, out, in]`` tensor of ``dtype``, one expert at a time."""
    # TODO(#7199): Profile peak memory and decode time across EP/recompute configurations;
    # evaluate ModelOpt Triton dequantization and avoiding the full local-expert BF16 operand
    # rebuilt in forward, backward, and activation recompute.
    out_features, half_in = packed[0].shape
    weights = torch.empty((len(packed), out_features, 2 * half_in), dtype=dtype, device=packed[0].device)
    for expert, (codes, scales, global_scale) in enumerate(zip(packed, block_scales, global_scales)):
        dequantize_nvfp4(codes, scales, global_scale, dtype=dtype, out=weights[expert])
    return weights


class NVFP4GroupedMM(torch.autograd.Function):
    """Grouped GEMM over NVFP4-packed frozen expert weights with dequantization on the fly.

    The packed codes and scales are the only tensors kept for backward; the floating-point weight operand is a
    transient of both passes. The weights are stored as ``[E, out, in]``, the natural dequantization output and the
    operand the backward GEMM needs directly (``grad_x = grad_out @ W``); the forward consumes the transposed view.
    No weight gradient is produced. A rank whose local experts received no tokens returns empty outputs and input
    gradients of the right shape without decoding its experts (at Beam EP8 dimensions, the fc1 operand alone would
    be 1.56 GiB of bf16 per pass).
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        offs: torch.Tensor,
        packed: Tuple[torch.Tensor, ...],
        block_scales: Tuple[torch.Tensor, ...],
        global_scales: Tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Multiply activations grouped by expert by the packed frozen weights.

        Args:
            x: ``[tokens, in]`` activations grouped contiguously by local expert.
            offs: ``int32`` ``[E]`` cumulative token counts per expert, on ``x``'s device.
            packed: Per-expert ``uint8`` ``[out, in // 2]`` codes.
            block_scales: Per-expert ``float8_e4m3fn`` ``[out, in // 16]`` block scales.
            global_scales: Per-expert ``float32`` ``[out]`` row scales.

        Returns:
            ``[tokens, out]`` in the activation dtype.
        """
        # TODO(#7199): Use save_for_backward for offsets and frozen tensors to retain autograd
        # version checks without saving the dequantized operand.
        # Frozen parameters, not autograd inputs: stash them on the context instead of save_for_backward.
        ctx.offs = offs
        ctx.packed = packed
        ctx.block_scales = block_scales
        ctx.global_scales = global_scales
        ctx.in_features = packed[0].shape[1] * 2
        if x.shape[0] == 0:
            # No token routed to this rank's experts: nothing to decode.
            return x.new_empty((0, packed[0].shape[0]))
        weights = _dequantize_experts(packed, block_scales, global_scales, x.dtype)  # [E, out, in]
        return _grouped_mm(x.contiguous(), weights.transpose(-2, -1), offs)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        """Backpropagate through the activations while keeping the packed base frozen."""
        if grad_out.shape[0] == 0:
            return grad_out.new_empty((0, ctx.in_features)), None, None, None, None
        weights = _dequantize_experts(ctx.packed, ctx.block_scales, ctx.global_scales, grad_out.dtype)
        grad_x = _grouped_mm(grad_out.contiguous(), weights, ctx.offs)
        return grad_x, None, None, None, None


# TODO(#7199): Coordinate compressed TEGroupedMLP + QuantLoRA support in ModelOpt so this
# implementation can serve other MoE families. Keep Beam wiring in Bridge; moving this into
# Core must not introduce a ModelOpt dependency (use TE primitives if Core owns the module).
class NVFP4GroupedLinear(MegatronModule):
    """Frozen grouped expert linear over NVFP4-packed weights with the Transformer Engine grouped-linear contract.

    Args:
        num_gemms: Number of local experts (one weight set each).
        input_size: Global input width of the projection.
        output_size: Global output width of the projection.
        num_virtual_experts: Must be 0; virtual expert slots are not implemented for packed storage.
        parallel_mode: ``"column"`` (``linear_fc1``, output split across expert TP) or ``"row"`` (``linear_fc2``,
            input split across expert TP).
        config: Transformer config; ``expert_model_parallel_size`` and ``expert_tensor_parallel_size`` select the
            process groups and the DDP topology of the parameters.
        init_method: Ignored; packed experts are loaded from a checkpoint (see :meth:`pack_weights` for tests).
        bias: Must be ``False``; the packed experts carry no bias.
        skip_bias_add: Kept for the interface; the forward always returns ``(out, None)``.
        is_expert: Must be ``True``.
        tp_comm_buffer_name: Ignored (no TP communication overlap).
        pg_collection: Process groups (``expt_tp``, ``ep``, ``expt_dp``); the global grid is used when omitted.
        name: Module instance name, kept for the interface.
    """

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        num_virtual_experts: int = 0,
        parallel_mode: str,
        config: TransformerConfig,
        init_method: Optional[Callable[[torch.Tensor], None]] = None,
        bias: bool = False,
        skip_bias_add: bool = False,
        is_expert: bool = True,
        tp_comm_buffer_name: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(config=config)
        if parallel_mode not in ("column", "row"):
            raise ValueError(f"parallel_mode must be 'column' or 'row', got {parallel_mode!r}")
        if num_virtual_experts:
            raise NotImplementedError("NVFP4GroupedLinear does not implement virtual expert slots.")
        if bias:
            raise NotImplementedError("NVFP4GroupedLinear has no bias: ModelOpt NVFP4 experts are bias-free.")
        if not is_expert:
            raise ValueError("NVFP4GroupedLinear only serves routed experts (is_expert=True).")
        if num_gemms <= 0:
            raise ValueError(f"num_gemms must be positive, got {num_gemms}")

        if pg_collection is None:
            # Older supported Core dev pins predate this diagnostic helper.
            warn_fallback = getattr(process_groups_config, "warn_global_process_group_fallback", None)
            if warn_fallback is not None:
                warn_fallback(type(self).__name__)
            else:
                logger.warning(
                    "%s is using global process groups; pass pg_collection explicitly.", type(self).__name__
                )
            pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        self._pg_collection = pg_collection
        self.name = name
        self.parallel_mode = parallel_mode
        self.num_gemms = num_gemms
        self.num_virtual_experts = 0
        self.is_expert = True
        self.use_bias = False
        self.skip_bias_add = skip_bias_add
        self.te_return_bias = False

        tp_group = getattr(pg_collection, "expt_tp", None)
        self._tp_group = tp_group
        self.tp_group = tp_group
        tp_size = get_pg_size(tp_group)
        self.tp_size = tp_size
        self.expert_parallel = (config.expert_model_parallel_size or 1) > 1
        # Like TE's grouped linear: the dispatcher owns the TP/EP communication, the module runs locally.
        self.explicit_expert_comm = tp_size > 1 or self.expert_parallel

        self.input_size = input_size
        self.output_size = output_size
        if parallel_mode == "column":
            output_size = divide(output_size, tp_size)
        else:
            input_size = divide(input_size, tp_size)
        if input_size % NVFP4_BLOCK_SIZE != 0:
            raise ValueError(
                f"the local input width {input_size} must be a multiple of {NVFP4_BLOCK_SIZE} for NVFP4 blocks"
            )
        self.in_features = input_size
        self.out_features = output_size

        if config.use_cpu_initialization or not torch.cuda.is_available():
            device = torch.device("cpu")
        elif getattr(config, "init_model_with_meta_device", False):
            device = torch.device("meta")
        else:
            device = torch.device("cuda", torch.cuda.current_device())

        # TODO(#7199): Verify expert_gtp_weight_remat_size against the pinned Core API;
        # getattr defaults must not silently hide missing expert topology support.
        expert_tp = config.expert_tensor_parallel_size or config.tensor_model_parallel_size
        use_expert_pgs = (
            self.expert_parallel
            or expert_tp != config.tensor_model_parallel_size
            or getattr(config, "expert_gtp_weight_remat_size", 1) != getattr(config, "gtp_weight_remat_size", 1)
        )
        row_partition = 0 if parallel_mode == "column" else 1
        for prefix in PACKED_EXPERT_PARAM_PREFIXES:
            for expert in range(num_gemms):
                if prefix == "weight_packed":
                    tensor = torch.zeros((output_size, input_size // 2), dtype=torch.uint8, device=device)
                    partition_dim = row_partition
                elif prefix == "weight_block_scale":
                    tensor = torch.zeros(
                        (output_size, input_size // NVFP4_BLOCK_SIZE), dtype=torch.float8_e4m3fn, device=device
                    )
                    partition_dim = row_partition
                else:
                    tensor = torch.ones((output_size,), dtype=torch.float32, device=device)
                    # A row-parallel projection replicates its per-row scale like a row-parallel bias.
                    partition_dim = 0 if parallel_mode == "column" else -1
                param = nn.Parameter(tensor, requires_grad=False)
                if prefix != "weight_packed":
                    # The attribute name is historical: Float16Module skips marked tensors whatever their dtype.
                    # TODO(#7199): Verify the pinned Core mark_keep_in_fp32/Float16Module
                    # contract preserves both FP8 block scales and FP32 global scales.
                    mark_keep_in_fp32(param)
                # ``allreduce=False`` routes the parameter through the expert data-parallel topology (DDP's
                # initial broadcast must not copy EP rank 0's experts over the other ranks' experts).
                param.allreduce = not use_expert_pgs
                set_tensor_model_parallel_attributes(param, partition_dim >= 0, partition_dim, 1)
                self.register_parameter(f"{prefix}{expert}", param)

    # ------------------------------------------------------------------
    # Parameter access
    # ------------------------------------------------------------------

    def _expert_params(self, prefix: str) -> Tuple[torch.Tensor, ...]:
        return tuple(getattr(self, f"{prefix}{expert}") for expert in range(self.num_gemms))

    def packed_parameter_names(self) -> Tuple[str, ...]:
        """Names of the packed codes and scales of every local expert, in registration order."""
        return tuple(
            f"{prefix}{expert}" for prefix in PACKED_EXPERT_PARAM_PREFIXES for expert in range(self.num_gemms)
        )

    @torch.no_grad()
    def pack_weights(self, weights: Sequence[torch.Tensor], *, row_scale_groups: int = 1) -> None:
        """Quantize floating-point expert weights into the packed parameters (tests and bf16 conversion).

        Args:
            weights: One ``[out, in]`` tensor per local expert in checkpoint orientation (local TP shard).
            row_scale_groups: Number of equal row groups that get their own per-tensor scale, as a ModelOpt export
                stores them: 2 for a fused gate/up projection (gate rows before up rows), 1 otherwise.
        """
        if len(weights) != self.num_gemms:
            raise ValueError(f"expected {self.num_gemms} expert weights, got {len(weights)}")
        for expert, weight in enumerate(weights):
            if tuple(weight.shape) != (self.out_features, self.in_features):
                raise ValueError(
                    f"expert {expert}: weight shape {tuple(weight.shape)} does not match "
                    f"[{self.out_features}, {self.in_features}]"
                )
            packed_parts, scale_parts, global_parts = [], [], []
            for rows in torch.chunk(weight, row_scale_groups, dim=0):
                packed, block_scale, tensor_scale = quantize_nvfp4_modelopt(rows)
                packed_parts.append(packed)
                scale_parts.append(block_scale)
                global_parts.append(tensor_scale.expand(rows.shape[0]))
            getattr(self, f"weight_packed{expert}").copy_(torch.cat(packed_parts, dim=0))
            getattr(self, f"weight_block_scale{expert}").copy_(torch.cat(scale_parts, dim=0))
            getattr(self, f"weight_global_scale{expert}").copy_(torch.cat(global_parts, dim=0))

    @torch.no_grad()
    def dequantize_weights(self, dtype: torch.dtype = torch.bfloat16) -> list[torch.Tensor]:
        """Decode every local expert to a ``[out, in]`` tensor of ``dtype`` (the GEMM operand)."""
        weights = _dequantize_experts(
            self._expert_params("weight_packed"),
            self._expert_params("weight_block_scale"),
            self._expert_params("weight_global_scale"),
            dtype,
        )
        return [weights[expert] for expert in range(self.num_gemms)]

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, m_splits) -> Tuple[torch.Tensor, None]:
        """Apply the packed experts to ``x``, grouped by ``m_splits`` tokens per local expert.

        Args:
            x: ``[tokens, in]`` activations ordered by local expert.
            m_splits: Tokens per local expert (a list, or a tensor), ``num_gemms`` entries.

        Returns:
            ``(out, None)``: ``[tokens, out]`` in the activation dtype, and no bias.
        """
        if isinstance(m_splits, torch.Tensor):
            splits = m_splits.to(device=x.device, dtype=torch.int32)
        else:
            splits = torch.tensor([int(split) for split in m_splits], dtype=torch.int32, device=x.device)
        if splits.numel() != self.num_gemms:
            raise ValueError(f"{type(self).__name__} expects {self.num_gemms} expert splits, got {splits.numel()}")
        offs = torch.cumsum(splits, dim=0, dtype=torch.int32)
        out = NVFP4GroupedMM.apply(
            x,
            offs,
            self._expert_params("weight_packed"),
            self._expert_params("weight_block_scale"),
            self._expert_params("weight_global_scale"),
        )
        return out, None

    def backward_dw(self) -> None:
        """No delayed weight gradients: the packed weights are frozen."""

    # ------------------------------------------------------------------
    # Distributed checkpointing
    # ------------------------------------------------------------------

    def sharded_state_dict(
        self, prefix: str = "", sharded_offsets: Tuple = (), metadata: Optional[dict] = None
    ) -> ShardedStateDict:
        """One sharded tensor per expert and packed parameter, with the expert-parallel axis prepended.

        Mirrors ``TEGroupedLinear._sharded_state_dict_grouped``: the local expert ``i`` becomes global expert
        ``ep_rank * num_gemms + i`` along a new leading axis, the codes and block scales shard across expert TP
        like the weight they replace, and the replica id is taken from the expert data-parallel group.
        """
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        singleton_local_shards = metadata.get("singleton_local_shards", False)
        ep_group = getattr(self._pg_collection, "ep", None)
        num_global_experts = get_pg_size(ep_group) * self.num_gemms
        local_expert_indices_offset = get_pg_rank(ep_group) * self.num_gemms
        ep_axis = len(sharded_offsets)
        tp_axis = 0 if self.parallel_mode == "column" else 1
        sharded_state_dict: ShardedStateDict = {}
        for expert in range(self.num_gemms):
            global_expert_idx = local_expert_indices_offset + expert
            state_dict = {
                f"{expert}.{name}": getattr(self, f"{name}{expert}") for name in PACKED_EXPERT_PARAM_PREFIXES
            }
            tp_axis_map = {f"{expert}.weight_packed": tp_axis, f"{expert}.weight_block_scale": tp_axis}
            if self.parallel_mode == "column":
                tp_axis_map[f"{expert}.weight_global_scale"] = 0
            if singleton_local_shards:
                expert_prefix = f"{global_expert_idx}.{prefix}"
                new_sharded_offsets = sharded_offsets
            else:
                expert_prefix = prefix
                new_sharded_offsets = (*sharded_offsets, (ep_axis, global_expert_idx, num_global_experts))
            sub_sd = make_sharded_tensors_for_checkpoint(
                state_dict,
                "",
                tp_axis_map,
                new_sharded_offsets,
                tp_group=self._tp_group,
                dp_cp_group=metadata["dp_cp_group"],
            )
            # Remove the expert index from the sharded keys; the expert-parallel axis carries it.
            replace_prefix_for_sharding(sub_sd, f"{expert}.", expert_prefix)
            for name in PACKED_EXPERT_PARAM_PREFIXES:
                sharded_state_dict[f"{prefix}{name}{expert}"] = sub_sd[f"{expert}.{name}"]
        expt_dp_rank = get_pg_rank(getattr(self._pg_collection, "expt_dp", None))
        for key, sh_ten in sharded_state_dict.items():
            replica_id = sh_ten.replica_id
            assert len(replica_id) == 3, (
                f"Expected replica_id for {key} to be in (PP, TP, DP) format, got: {replica_id}"
            )
            sh_ten.replica_id = (*replica_id[:2], expt_dp_rank)
        return sharded_state_dict

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(per expert([in={self.in_features}, out={self.out_features}]) "
            f"X num_gemms={self.num_gemms}, nvfp4, TP={self.tp_size})"
        )


class NVFP4ColumnParallelGroupedLinear(NVFP4GroupedLinear):
    """Packed NVFP4 grouped linear in column-parallel style (``linear_fc1``)."""

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        num_virtual_experts: int = 0,
        config: TransformerConfig,
        init_method: Optional[Callable[[torch.Tensor], None]] = None,
        bias: bool = False,
        skip_bias_add: bool = False,
        is_expert: bool = True,
        tp_comm_buffer_name: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(
            num_gemms,
            input_size,
            output_size,
            num_virtual_experts=num_virtual_experts,
            parallel_mode="column",
            config=config,
            init_method=init_method,
            bias=bias,
            skip_bias_add=skip_bias_add,
            is_expert=is_expert,
            tp_comm_buffer_name=tp_comm_buffer_name,
            pg_collection=pg_collection,
            name=name,
        )


class NVFP4RowParallelGroupedLinear(NVFP4GroupedLinear):
    """Packed NVFP4 grouped linear in row-parallel style (``linear_fc2``)."""

    def __init__(
        self,
        num_gemms: int,
        input_size: int,
        output_size: int,
        *,
        num_virtual_experts: int = 0,
        config: TransformerConfig,
        init_method: Optional[Callable[[torch.Tensor], None]] = None,
        bias: bool = False,
        skip_bias_add: bool = False,
        is_expert: bool = True,
        tp_comm_buffer_name: Optional[str] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        name: Optional[str] = None,
    ) -> None:
        super().__init__(
            num_gemms,
            input_size,
            output_size,
            num_virtual_experts=num_virtual_experts,
            parallel_mode="row",
            config=config,
            init_method=init_method,
            bias=bias,
            skip_bias_add=skip_bias_add,
            is_expert=is_expert,
            tp_comm_buffer_name=tp_comm_buffer_name,
            pg_collection=pg_collection,
            name=name,
        )


def nvfp4_grouped_mlp_submodules(submodules: GroupedMLPSubmodules) -> GroupedMLPSubmodules:
    """Return ``TEGroupedMLP`` submodules whose expert linears read packed NVFP4 weights."""
    return dataclasses.replace(
        submodules,
        linear_fc1=NVFP4ColumnParallelGroupedLinear,
        linear_fc2=NVFP4RowParallelGroupedLinear,
    )


def iter_packed_expert_modules(model: nn.Module | Iterable[nn.Module]) -> Iterable[Tuple[str, NVFP4GroupedLinear]]:
    """Yield ``(name, module)`` for every packed expert linear in a model or a list of model chunks."""
    chunks = [model] if isinstance(model, nn.Module) else list(model)
    for chunk in chunks:
        for name, module in chunk.named_modules():
            if isinstance(module, NVFP4GroupedLinear):
                yield name, module


def has_packed_experts(model: nn.Module | Iterable[nn.Module]) -> bool:
    """Return whether any routed expert linear of ``model`` keeps its weights packed (NVFP4)."""
    return next(iter(iter_packed_expert_modules(model)), None) is not None


def packed_expert_replicas(config: TransformerConfig, world_size: int) -> int:
    """Return how many expert-data-parallel ranks hold a copy of every packed expert.

    Megatron-Core lays the experts out on their own grid, ``expert_tensor_parallel_size x
    expert_model_parallel_size x pipeline_model_parallel_size``; the ranks left over replicate every packed expert,
    whatever the dense TP/CP layout. Returns 0 when the grid does not divide ``world_size`` (Megatron-Core's own
    checks report that).
    """
    expert_grid = (
        (config.expert_tensor_parallel_size or 1)
        * (config.expert_model_parallel_size or 1)
        * (config.pipeline_model_parallel_size or 1)
    )
    return world_size // expert_grid if world_size % expert_grid == 0 else 0


def validate_packed_expert_config(
    config: TransformerConfig,
    *,
    has_peft: bool,
    use_megatron_fsdp: bool,
    use_torch_fsdp2: bool,
    pretrained_checkpoint: str | None,
    world_size: int,
    warn: Callable[[str], None] | None = None,
) -> None:
    """Check a training run against the contract of packed NVFP4 experts (``expert_weight_format="nvfp4"``).

    The packed experts stay frozen and are loaded from an experts-only ModelOpt NVFP4 export through the HF import,
    so the run must be a PEFT run initialized from that export, wrapped with plain DDP (no Megatron-FSDP, no Torch
    FSDP2), with ``expert_tensor_parallel_size=1`` and bf16 execution without an fp8/fp4 recipe. Megatron-native
    checkpoints of the packed base are not supported in this version; resume uses the HF base load plus the
    adapter-only training checkpoints. Conversely, a model that keeps its experts in bf16 cannot start from an
    NVFP4 export: the packed experts are not dequantized on load. A model whose config does not declare
    ``expert_weight_format`` keeps its experts in bf16.

    Args:
        config: Transformer config of the model; ``expert_weight_format`` selects the expert storage.
        has_peft: Whether the run trains adapters (``cfg.peft`` is set).
        use_megatron_fsdp: Whether the model is wrapped with Megatron-FSDP.
        use_torch_fsdp2: Whether the model is wrapped with Torch FSDP2.
        pretrained_checkpoint: ``cfg.checkpoint.pretrained_checkpoint``, the base checkpoint of the run.
        world_size: Number of ranks of the run.
        warn: Receives the warning when the expert grid leaves every packed expert replicated across
            expert-data-parallel ranks; defaults to this module's logger.

    Raises:
        ValueError: If the run does not meet the contract.
    """
    expert_weight_format = getattr(config, "expert_weight_format", "bf16")
    if expert_weight_format != "nvfp4":
        if pretrained_checkpoint is not None and is_nvfp4_export(pretrained_checkpoint):
            raise ValueError(
                f"checkpoint.pretrained_checkpoint={pretrained_checkpoint!r} is an NVFP4 export, but the model keeps "
                f"its experts in {expert_weight_format}; set expert_weight_format='nvfp4' to load the packed experts "
                "or start from the bf16 checkpoint (an NVFP4 export is not dequantized on load)."
            )
        return
    prefix = "expert_weight_format='nvfp4'"
    if not has_peft:
        raise ValueError(f"{prefix} keeps the routed experts frozen and packed; it requires a PEFT config (cfg.peft).")
    if use_megatron_fsdp or use_torch_fsdp2:
        raise ValueError(f"{prefix} supports plain DDP only (no Megatron-FSDP, no Torch FSDP2).")
    if (config.expert_tensor_parallel_size or 1) != 1:
        raise ValueError(f"{prefix} requires expert_tensor_parallel_size=1.")
    if getattr(config, "fp8", None) or getattr(config, "fp4", None):
        raise ValueError(
            f"{prefix} runs bf16 grouped GEMMs on dequantized experts; use a mixed-precision recipe without fp8/fp4."
        )
    if not getattr(config, "bf16", False):
        raise ValueError(f"{prefix} expects bf16 execution (model.bf16=True).")
    if pretrained_checkpoint is None or not is_nvfp4_export(pretrained_checkpoint):
        raise ValueError(
            f"{prefix} loads the packed experts from an experts-only ModelOpt NVFP4 export; "
            "checkpoint.pretrained_checkpoint must be the HuggingFace directory of that export (bf16 checkpoints and "
            f"Megatron-native checkpoints of the packed base are not supported), got {pretrained_checkpoint!r}."
        )
    replicas = packed_expert_replicas(config, world_size)
    if replicas > 1:
        (warn or logger.warning)(
            f"{prefix}: with {world_size} ranks, expert_model_parallel_size={config.expert_model_parallel_size or 1}, "
            f"expert_tensor_parallel_size={config.expert_tensor_parallel_size or 1} and "
            f"pipeline_model_parallel_size={config.pipeline_model_parallel_size or 1}, every packed expert is "
            f"replicated on {replicas} expert-data-parallel ranks. Raise expert_model_parallel_size to spread the "
            "packed experts over more GPUs."
        )
