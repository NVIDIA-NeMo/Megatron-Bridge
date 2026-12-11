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

import inspect
import logging
import math
import os
import time
from collections import defaultdict
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, Any, Optional, Union

import torch
import torch.nn as nn
from megatron.core.models.hybrid.hybrid_layer_allocation import Symbols, parse_hybrid_pattern
from megatron.core.num_microbatches_calculator import get_num_microbatches
from megatron.core.tensor_parallel import param_is_not_tensor_parallel_duplicate
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.moe_utils import track_moe_metrics
from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper
from megatron.core.utils import get_data_parallel_group_if_dtensor, get_pg_rank, to_local_if_dtensor
from torch.distributed.tensor import DTensor, Shard

from megatron.bridge.models.common.heads import (
    LinearForLastLayer as LinearForLastLayer,
)
from megatron.bridge.models.common.heads import (
    ModelHook,
    ModelList,
    create_value_head_hook,
    ensure_model_list,
)
from megatron.bridge.training.config import ConfigContainer, ProfilingConfig, TrainingConfig
from megatron.bridge.training.forward_step_func_types import ForwardStepCallable
from megatron.bridge.training.state import GlobalState, TrainState
from megatron.bridge.training.utils.mlflow_utils import _sanitize_mlflow_metrics
from megatron.bridge.training.utils.pg_utils import get_pg_collection
from megatron.bridge.training.utils.theoretical_memory_utils import report_theoretical_memory
from megatron.bridge.utils.common_utils import get_rank_safe, get_world_size_safe, print_rank_0, print_rank_last


try:
    from megatron.core.distributed.fsdp.src.megatron_fsdp.experimental.parameter_group import (
        get_containing_parameter_group,
    )
except ImportError:
    # Older MCore versions expose DTensors and do not need the v2 layout lookup.
    get_containing_parameter_group = None


if TYPE_CHECKING:
    from torch.distributed.distributed_c10d import ProcessGroup as TorchProcessGroup


logger = logging.getLogger(__name__)


def make_value_model(hidden_size: int, sequence_parallel: bool) -> ModelHook:
    """Create a value-head hook compatible with existing external trainer code."""
    return create_value_head_hook(hidden_size=hidden_size, sequence_parallel=sequence_parallel)


def freeze_moe_router(model: ModelList | MegatronModule) -> ModelList:
    """Freeze MoE router and shared-expert gate parameters in model chunks.

    Args:
        model: Single Megatron module or list of virtual-pipeline model chunks.

    Returns:
        The normalized model chunk list with router parameters frozen in place.
    """
    model_chunks = ensure_model_list(model)
    for model_chunk in model_chunks:
        decoder = getattr(model_chunk, "decoder", None)
        layers = getattr(decoder, "layers", None)
        if layers is None:
            continue
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is None:
                continue
            router = getattr(mlp, "router", None)
            if router is not None:
                _freeze_parameter_if_present(router, "weight")
                _freeze_parameter_if_present(router, "bias")

            shared_experts = getattr(mlp, "shared_experts", None)
            if shared_experts is not None:
                _freeze_parameter_if_present(shared_experts, "gate_weight")
                _freeze_parameter_if_present(shared_experts, "gate_bias")

    return model_chunks


def _freeze_parameter_if_present(module: object, name: str) -> None:
    parameter = getattr(module, name, None)
    if parameter is not None:
        parameter.requires_grad = False


def start_memory_history_recording(profiling: ProfilingConfig | None) -> None:
    """Enable the CUDA caching allocator trace so memory snapshots contain history.

    ``torch.cuda.memory._snapshot()`` only includes allocation/free events and
    Python stack context after ``_record_memory_history()`` has been enabled.
    Without this call, dumped snapshots contain only the current live
    allocations — no timeline, no call sites.

    Must be invoked before model construction so every tensor allocation is
    captured. Guarded by ``profile_ranks`` so only ranks that will dump a
    snapshot pay the recording overhead.
    """
    if profiling is None or not profiling.record_memory_history:
        return
    if profiling.profile_ranks and get_rank_safe() not in profiling.profile_ranks:
        return

    torch.cuda.memory._record_memory_history(
        True,
        # Retain up to 100k alloc/free events.
        trace_alloc_max_entries=100_000,
        # Record the Python stack at each event — lets memory_viz show call sites.
        trace_alloc_record_context=True,
    )

    def _oom_observer(device: int, alloc: int, device_alloc: int, device_free: int) -> None:
        """Dump a snapshot on OOM so we can inspect what was live at the failure."""
        import pickle

        rank = get_rank_safe()
        base, ext = os.path.splitext(profiling.memory_snapshot_path)
        filename = f"{base}_oom_rank-{rank}{ext}"
        snapshot = torch.cuda.memory._snapshot()
        with open(filename, "wb") as f:
            pickle.dump(snapshot, f)
        # logger.info so the message reaches stderr on any profiled rank, not just rank 0.
        logger.info(f"[OOM] rank {rank} saved memory snapshot to {filename}")

    torch._C._cuda_attach_out_of_memory_observer(_oom_observer)
    print_rank_0(
        f"Memory history recording enabled (rank {get_rank_safe()}); "
        f"snapshots will be written to '{profiling.memory_snapshot_path}'."
    )


try:
    from transformer_engine.pytorch.optimizers import multi_tensor_applier, multi_tensor_l2norm
except ImportError:
    try:
        from amp_C import multi_tensor_l2norm
        from apex.multi_tensor_apply import multi_tensor_applier
    except ImportError:
        import warnings

        warnings.warn(
            "Transformer Engine and Apex are not installed. "
            "Falling back to local implementations of "
            "multi_tensor_applier and multi_tensor_l2norm"
        )

        from megatron.core.utils import local_multi_tensor_applier as multi_tensor_applier
        from megatron.core.utils import local_multi_tensor_l2_norm as multi_tensor_l2norm


MEMORY_KEYS: dict[str, str] = {
    "allocated_bytes.all.current": "mem-allocated-bytes",
    "active_bytes.all.current": "mem-active-bytes",
    "inactive_split_bytes.all.current": "mem-inactive-bytes",
    "reserved_bytes.all.current": "mem-reserved-bytes",
    "allocated_bytes.all.peak": "mem-max-allocated-bytes",
    "active_bytes.all.peak": "mem-max-active-bytes",
    "inactive_split_bytes.all.peak": "mem-max-inactive-bytes",
    "reserved_bytes.all.peak": "mem-max-reserved-bytes",
    "num_alloc_retries": "mem-alloc-retires",
    "allocation.all.current": "mem-allocated-count",
}


def param_is_not_shared(param: nn.Parameter) -> bool:
    """Check if a parameter is marked as not shared.

    Args:
        param (torch.nn.Parameter): The parameter to check.

    Returns:
        bool: True if the parameter does not have a 'shared' attribute or if
              param.shared is False.
    """
    return not hasattr(param, "shared") or not param.shared


def calc_params_l2_norm(
    model: Union[MegatronModule, list[MegatronModule]],
    model_config: Any,
    use_megatron_fsdp: bool = False,
    force_create_fp32_copy: bool = False,
) -> float:
    """Calculate the L2 norm of model parameters across all GPUs.

    Handles parameter sharding (DP, TP, PP, EP) and different parameter types
    (dense, MoE, sharded main params).

    Args:
        model (Union[torch.nn.Module, list[torch.nn.Module]]): The model or list of model chunks.
        model_config: The model configuration object.
        force_create_fp32_copy (bool, optional): If True, always creates an FP32 copy
            for norm calculation, ignoring potential `main_param` attributes.
            Defaults to False.

    Returns:
        float: The L2 norm of all parameters.
    """
    if not isinstance(model, list):
        model = [model]

    if use_megatron_fsdp:
        params = []
        for model_chunk in model:
            model_chunk.stop_communication()
            for _, param in model_chunk.named_parameters():
                params.append(param)

        return calc_dtensor_params_l2_norm(params)

    # Separate moe and dense params
    params_data = []
    moe_params_data = []
    sharded_params_data = []
    sharded_moe_params_data = []
    data_parallel_group = None
    pg_collection = get_pg_collection(model)
    gtp_rank = get_pg_rank(pg_collection.gtp_remat)
    expert_gtp_group = pg_collection.expt_gtp_remat
    expert_gtp_rank = get_pg_rank(expert_gtp_group)

    for model_chunk in model:
        for param in model_chunk.parameters():
            data_parallel_group = get_data_parallel_group_if_dtensor(param, data_parallel_group)
            is_gtp = getattr(param, "is_gtp_weight_remat", False)
            # MCore uses allreduce=False to mark parameters that use expert-parallel process groups.
            uses_expert_parallel_groups = not getattr(param, "allreduce", True)
            # GTP parameters are unique across TP ranks. Other parameters still need TP filtering.
            if not is_gtp and not param_is_not_tensor_parallel_duplicate(
                param,
                tp_group=pg_collection.tp,
                expert_tp_group=pg_collection.expt_tp,
            ):
                continue

            # Parameters that are not GTP-sharded are replicated across the corresponding GTP axis.
            if uses_expert_parallel_groups:
                if not is_gtp and expert_gtp_rank != 0:
                    continue
            elif not is_gtp and gtp_rank != 0:
                continue

            if uses_expert_parallel_groups:
                assert param_is_not_shared(param)
                param = to_local_if_dtensor(param)
                if model_config.bf16:
                    if not force_create_fp32_copy and hasattr(param, "main_param"):
                        if getattr(param, "main_param_sharded", False):
                            if param.main_param is not None:
                                sharded_moe_params_data.append(param.main_param)
                        else:
                            main_param = param.main_param
                            moe_params_data.append(main_param if main_param is not None else param.data.float())
                    else:
                        # Fallback to original logic of making a fp32 copy of the
                        # parameter if `.main_param` attribute is not available.
                        moe_params_data.append(param.data.float())
                else:
                    moe_params_data.append(param.data)
            else:
                if param_is_not_shared(param):
                    param = to_local_if_dtensor(param)
                    if model_config.bf16:
                        if not force_create_fp32_copy and hasattr(param, "main_param"):
                            if getattr(param, "main_param_sharded", False):
                                if param.main_param is not None:
                                    sharded_params_data.append(param.main_param)
                            else:
                                main_param = param.main_param
                                params_data.append(main_param if main_param is not None else param.data.float())
                        else:
                            # Fallback to original logic of making a fp32 copy of the
                            # parameter if `.main_param` attribute is not available.
                            params_data.append(param.data.float())
                    else:
                        params_data.append(param.data)

    # Calculate norm.
    dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device="cuda")
    if len(params_data) > 0:
        norm, _ = multi_tensor_applier(
            multi_tensor_l2norm,
            dummy_overflow_buf,
            [params_data],
            False,  # no per-parameter norm.
        )
        norm_2 = norm * norm
    else:
        norm_2 = torch.zeros((1,), dtype=torch.float32, device="cuda")

    if data_parallel_group is not None:
        torch.distributed.all_reduce(norm_2, op=torch.distributed.ReduceOp.SUM, group=data_parallel_group)

    # Add norm contribution from params with sharded main_params. These norms need to be
    # accumulated across the DP group since the main parameters are sharded because
    # of distributed optimizer.
    if len(sharded_params_data) > 0:
        dummy_overflow_buf = torch.tensor([0], dtype=torch.int, device="cuda")
        sharded_norm, _ = multi_tensor_applier(
            multi_tensor_l2norm,
            dummy_overflow_buf,
            [sharded_params_data],
            False,  # no per-parameter norm.
        )
        sharded_norm_2 = sharded_norm * sharded_norm
    else:
        sharded_norm_2 = torch.zeros((1,), dtype=torch.float32, device="cuda")
    # Sum over all DP groups, including CP since distributed optimizer state is
    # sharded jointly over DP+CP.
    torch.distributed.all_reduce(
        sharded_norm_2,
        op=torch.distributed.ReduceOp.SUM,
        group=pg_collection.dp_cp,
    )
    norm_2 += sharded_norm_2

    # Add norm contribution from expert layers in MoEs.
    if len(moe_params_data) > 0:
        moe_norm, _ = multi_tensor_applier(
            multi_tensor_l2norm,
            dummy_overflow_buf,
            [moe_params_data],
            False,  # no per-parameter norm.
        )
        moe_norm_2 = moe_norm * moe_norm

    # Account for MoE norm even if current rank doesn't have any expert params to prevent
    # hang in models with un-even numbers of MoE layers.
    # See details in https://gitlab-master.nvidia.com/ADLR/megatron-lm/-/issues/409
    else:
        moe_norm_2 = torch.zeros_like(norm_2)

    # Distributed optimizer shards expert main parameters over expert DP rather
    # than regular DP, so reduce their contribution separately.
    if len(sharded_moe_params_data) > 0:
        sharded_moe_norm, _ = multi_tensor_applier(
            multi_tensor_l2norm,
            dummy_overflow_buf,
            [sharded_moe_params_data],
            False,  # no per-parameter norm.
        )
        sharded_moe_norm_2 = sharded_moe_norm * sharded_moe_norm
    else:
        sharded_moe_norm_2 = torch.zeros((1,), dtype=torch.float32, device="cuda")
    torch.distributed.all_reduce(
        sharded_moe_norm_2,
        op=torch.distributed.ReduceOp.SUM,
        group=pg_collection.expt_dp,
    )
    moe_norm_2 += sharded_moe_norm_2

    # Expert model parallel excludes expert GTP. This reduction collects both unique GTP shards
    # and ordinary expert parameters, which are counted only on expert GTP rank zero above.
    if expert_gtp_group is not None:
        torch.distributed.all_reduce(
            moe_norm_2,
            op=torch.distributed.ReduceOp.SUM,
            group=expert_gtp_group,
        )

    # Reduce norm across model parallel groups (dense and expert).
    # Dense params should sum across all model-parallel GPUs (tensor + pipeline).
    dense_reduce_group = pg_collection.mp
    ranks_in_dense_reduce_group = torch.distributed.get_process_group_ranks(dense_reduce_group)
    # Expert params should sum across all model-parallel GPUs (expert + tensor + pipeline).
    expert_reduce_group = pg_collection.tp_ep_pp
    ranks_in_expert_reduce_group = torch.distributed.get_process_group_ranks(expert_reduce_group)

    # If dense and expert reduce groups are the same, sum then reduce.
    if ranks_in_dense_reduce_group == ranks_in_expert_reduce_group:
        norm_2 += moe_norm_2
        torch.distributed.all_reduce(norm_2, op=torch.distributed.ReduceOp.SUM, group=dense_reduce_group)
    # If dense and expert reduce groups are different, reduce then sum.
    else:
        torch.distributed.all_reduce(norm_2, op=torch.distributed.ReduceOp.SUM, group=dense_reduce_group)
        torch.distributed.all_reduce(moe_norm_2, op=torch.distributed.ReduceOp.SUM, group=expert_reduce_group)
        norm_2 += moe_norm_2

    return norm_2.item() ** 0.5


def calc_dtensor_params_l2_norm(params: list[torch.Tensor]) -> float:
    """Calculate L2 norm for DTensors or local MFSDP v2 parameters during the MCore transition."""
    params_by_sharding = defaultdict(list)
    for param in params:
        if isinstance(param, DTensor):
            mesh, placements = param.device_mesh, param.placements
            local_param = param.to_local()
        else:
            group = get_containing_parameter_group(param) if get_containing_parameter_group is not None else None
            if group is None:
                raise RuntimeError("Megatron FSDP parameter has no sharding layout.")
            mesh, placements = group.main_weight.mesh, group.main_weight.placements
            local_param = param
        # Packed-buffer shard placements are not hashable. Norm reduction only needs
        # to distinguish sharded and replicated mesh axes.
        placements = tuple(
            Shard(placement.dim) if isinstance(placement, Shard) else placement for placement in placements
        )
        params_by_sharding[(mesh, placements, local_param.dtype)].append(local_param)

    total_norm_2 = torch.zeros((1,), dtype=torch.float32, device="cuda")
    dummy_overflow_buf = torch.zeros((1,), dtype=torch.int, device="cuda")
    for (mesh, placements, _dtype), local_tensors in params_by_sharding.items():
        local_tensors = [t for t in local_tensors if t.numel() > 0]
        if len(local_tensors) == 0:
            norm = torch.zeros((1,), dtype=torch.float32, device="cuda")
        else:
            norm, _ = multi_tensor_applier(
                multi_tensor_l2norm,
                dummy_overflow_buf,
                [local_tensors],
                False,  # no per-parameter norm.
            )
        norm_2 = norm * norm
        for pg, placement in zip(mesh.get_all_groups(), placements):
            if placement.is_shard():
                torch.distributed.all_reduce(norm_2, op=torch.distributed.ReduceOp.SUM, group=pg)
            elif placement.is_replicate():
                # Replicated parameters are already summed across all ranks.
                pass
            else:
                raise RuntimeError(f"Unsupported placement {placement} for Megatron FSDP.")
        total_norm_2 += norm_2

    return float(total_norm_2.item() ** 0.5)


def reduce_max_stat_across_model_parallel_group(
    stat: Optional[float], mp_group: "TorchProcessGroup"
) -> Optional[float]:
    """Calculates the max of a stat across the model parallel group.

    Handles cases where some ranks might have the stat as None (e.g., grad norm
    on ranks without an optimizer).

    Args:
        stat (float): The statistic value (or None) on the current rank.
        mp_group: The process group to reduce across (typically pg_collection.mp).

    Returns:
        float: The maximum value of the statistic across the model parallel group,
               or None if all ranks had None.
    """
    if stat is None:
        stat = -1.0
    stat = torch.tensor([stat], dtype=torch.float32, device=torch.cuda.current_device())
    torch.distributed.all_reduce(stat, op=torch.distributed.ReduceOp.MAX, group=mp_group)
    if stat.item() == -1.0:
        return None
    else:
        return stat.item()


def _coerce_log_scalar(
    value: float | int | torch.Tensor | None,
    *,
    as_int: bool = False,
) -> float | int | None:
    """Convert optimizer stats to Python scalars for logging."""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.item()
    return int(value) if as_int else float(value)


def logical_and_across_model_parallel_group(input: bool, mp_group: "TorchProcessGroup") -> bool:
    """Performs a logical AND operation across the model parallel group.

    Args:
        input (bool): The boolean value on the current rank.
        mp_group: The process group to reduce across (typically pg_collection.mp).

    Returns:
        bool: The result of the logical AND across all ranks in the group.
    """
    if input is True:
        input = 1
    else:
        input = 0
    input = torch.tensor([input], dtype=torch.int, device=torch.cuda.current_device())
    torch.distributed.all_reduce(input, op=torch.distributed.ReduceOp.MIN, group=mp_group)
    return bool(input.item())


def reduce_max_memory_across_pp_group(
    memory_report: dict[str, Union[int, float]],
    pp_group: "TorchProcessGroup",
) -> dict[str, Union[int, float]]:
    """Reduce per-rank memory metrics across the PP group with MAX.

    With pipeline parallelism, peak GPU memory is typically dominated by the
    first PP stage (activation buildup). The TensorBoard / W&B / MLFlow / Comet
    writers, however, only initialize on the last rank (``world_size - 1``), so
    without aggregation the logged values reflect only the last PP stage and
    under-report true peak headroom.

    This helper performs a single bulk all-reduce with MAX over the PP group
    so that the writer rank emits the per-metric peak across the pipeline.
    Counter-style integer keys (e.g. ``alloc_retries``) are preserved as
    ``int`` so dashboards continue to render them correctly.

    No-op when distributed is uninitialized, the PP group has a single rank,
    or the report is empty.

    Args:
        memory_report: Mapping of metric name to per-rank value.
        pp_group: The pipeline-parallel process group to reduce across.

    Returns:
        A new dict with values replaced by the per-metric MAX across the PP
        group, or the input report unchanged when no reduction is needed.
    """
    if not memory_report:
        return memory_report
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return memory_report
    pp_size_attr = getattr(pp_group, "size", None)
    if not callable(pp_size_attr) or pp_size_attr() <= 1:
        return memory_report

    keys = list(memory_report.keys())
    values = torch.tensor(
        [memory_report[k] for k in keys],
        dtype=torch.float64,
        device=torch.cuda.current_device(),
    )
    torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.MAX, group=pp_group)

    reduced: dict[str, Union[int, float]] = {}
    for key, max_val in zip(keys, values.tolist()):
        original = memory_report[key]
        # Preserve int type for counter-style metrics; floats stay as floats.
        if not isinstance(original, bool) and isinstance(original, int):
            reduced[key] = int(max_val)
        else:
            reduced[key] = max_val
    return reduced


class _MoeMetricFanoutWriter:
    """SummaryWriter-shaped adapter that fans add_scalar to MLFlow / Comet.

    MCore's `track_moe_metrics` and `track_mtp_metrics` emit metrics through a
    TensorBoard `writer.add_scalar(name, value, iteration)` call (and a separate
    `wandb_writer.log(...)` call). They do not know about MLFlow or Comet, so
    those backends never see MoE / MTP metrics — see issue #2989.

    Rather than fork MCore, this adapter wraps the real TB writer (or stands in
    for a missing one) and forwards every `add_scalar` to MLFlow and Comet
    using the same per-step value. W&B is unaffected — the underlying functions
    still receive `wandb_writer` directly so their dict-based per-layer logging
    stays untouched.

    Tensors are sanitized with `.item()` before being handed to MLFlow / Comet,
    matching the float/int conversion the existing MoE TensorBoard path
    implicitly relies on (TB tolerates 0-d tensors; MLFlow / Comet do not).
    """

    def __init__(
        self,
        tb_writer: Optional[Any],
        comet_logger: Optional[Any],
        mlflow_logger: Optional[Any],
    ) -> None:
        self._tb_writer = tb_writer
        self._comet_logger = comet_logger
        self._mlflow_logger = mlflow_logger

    @staticmethod
    def _sanitize(value: Any) -> Any:
        """Convert 0-d torch tensors to Python scalars; pass other values through.

        MLFlow / Comet client APIs reject torch tensors silently or raise; the
        existing TB call accepts them. Force a scalar so all sinks behave.
        """
        if isinstance(value, torch.Tensor):
            try:
                return value.item()
            except (RuntimeError, ValueError):
                return value
        return value

    def add_scalar(self, name: str, value: Any, iteration: int) -> None:
        """Forward an add_scalar call to TB (if any), MLFlow, and Comet."""
        if self._tb_writer is not None:
            self._tb_writer.add_scalar(name, value, iteration)
        # Only sanitize for the MLFlow / Comet sinks — the TB writer tolerates
        # tensors and we do not want to perturb its behavior.
        if self._mlflow_logger is not None or self._comet_logger is not None:
            scalar = self._sanitize(value)
            metrics = {name: scalar}
            if self._mlflow_logger is not None:
                self._mlflow_logger.log_metrics(_sanitize_mlflow_metrics(metrics), step=iteration)
            if self._comet_logger is not None:
                self._comet_logger.log_metrics(metrics, step=iteration)


def _build_moe_metric_writer(
    tb_writer: Optional[Any],
    comet_logger: Optional[Any],
    mlflow_logger: Optional[Any],
) -> Optional[Any]:
    """Return a writer suitable for MCore's MoE/MTP metric helpers.

    - When neither MLFlow nor Comet is wired up, the real TB writer is returned
      unchanged (zero overhead, no behavior change).
    - When at least one of MLFlow / Comet is wired up, return a fanout adapter
      that forwards `add_scalar` to all configured backends. The adapter is
      returned even when the TB writer itself is None, which is required to
      surface MoE / MTP metrics in Comet / MLFlow on rank N-1 even if the user
      hasn't enabled TensorBoard.
    """
    if comet_logger is None and mlflow_logger is None:
        return tb_writer
    return _MoeMetricFanoutWriter(tb_writer, comet_logger, mlflow_logger)


def _step_num_microbatches(global_state: GlobalState) -> int:
    """Return the microbatches this step ran: the packing scheduler's count, else the configured one."""
    return getattr(global_state, "global_batch_packing_num_microbatches", None) or get_num_microbatches()


def _mtp_loss_scale(global_state: GlobalState) -> float:
    """Return the factor that turns the MTP loss tracker into a per-step loss for logging.

    Megatron-Core releases that track MTP loss per token (with ``calculate_per_token_loss``)
    already reduce raw loss sums and token counts into a per-token mean; earlier releases, and
    microbatch-normalized training, accumulate one normalized loss per microbatch, which is
    averaged over the microbatches this step ran. Megatron-LM's training loop applies the same rule.
    """
    if MTPLossLoggingHelper.tracker.get("calculate_per_token_loss", False):
        return 1.0
    return 1 / _step_num_microbatches(global_state)


def _track_moe_metrics_supports_num_moe_layers() -> bool:
    """Return whether the active MCore accepts explicit MoE layer counts."""
    return "num_moe_layers" in inspect.signature(track_moe_metrics).parameters


def _get_num_moe_layers(model_config: Any) -> int:
    """Count MoE aux-loss contributors for MCore metric averaging."""
    num_layers = model_config.num_layers
    mtp_num_layers = getattr(model_config, "mtp_num_layers", None) or 0
    repeated_mtp = getattr(model_config, "mtp_use_repeated_layer", False)

    is_hybrid = getattr(model_config, "is_hybrid_model", False) or getattr(model_config, "hybrid_layer_pattern", None)
    # Full-block hybrid symbols include their MLP, so their MoE placement is
    # defined by moe_layer_freq rather than separate E symbols in the pattern.
    if is_hybrid and not getattr(model_config, "hybrid_attention_layers_include_mlp", False):
        pattern = parse_hybrid_pattern(getattr(model_config, "hybrid_layer_pattern", None))
        main_moe_layers = (pattern.main_pattern or "").count(Symbols.MOE)
        mtp_moe_layers = (pattern.mtp_pattern or "").count(Symbols.MOE)
        mtp_depth = pattern.mtp_num_depths
    else:
        moe_layer_freq = getattr(model_config, "moe_layer_freq", None)
        if moe_layer_freq is None:
            main_moe_layers = num_layers
            last_layer_is_moe = True
        elif isinstance(moe_layer_freq, int):
            main_moe_layers = sum(i % moe_layer_freq == 0 for i in range(num_layers))
            last_layer_is_moe = (num_layers - 1) % moe_layer_freq == 0
        elif isinstance(moe_layer_freq, list):
            main_moe_layers = sum(moe_layer_freq)
            last_layer_is_moe = bool(moe_layer_freq[-1])
        else:
            raise ValueError(f"Invalid moe_layer_freq: {moe_layer_freq}")

        # Transformer and full-block hybrid MTP copy the final main layer's layout.
        mtp_moe_layers = int(last_layer_is_moe and mtp_num_layers > 0)
        mtp_depth = mtp_num_layers

    # A reused MTP block contributes once; distinct blocks contribute at each depth.
    if not repeated_mtp:
        mtp_moe_layers *= mtp_depth

    return main_moe_layers + mtp_moe_layers


def _dsa_indexer_metric_num_layers(model_config: Any) -> Optional[int]:
    """Divisor of the logged DSA indexer loss, or ``None`` for Megatron-Core's (the tracker size).

    A model config may define ``dsa_indexer_metric_num_layers()`` to choose its convention; ERNIE 5.5
    divides the sum over its indexer layers by its layer count plus MTP depths, as its reference does.
    """
    divisor = getattr(model_config, "dsa_indexer_metric_num_layers", None)
    return divisor() if callable(divisor) else None


def initialize_dsa_indexer_metric_tracker(model_config: Any, model: list[MegatronModule], pg_collection: Any) -> int:
    """Fix the DSA indexer-loss tracker's capacity for a new model, before its first forward.

    Megatron-Core's training setup does the same (``initialize_dsa_metric_tracker``): the capacity is agreed over the
    pipeline stages once, so no stage grows (rebinds) the tracker later, when :func:`_track_dsa_indexer_metrics`
    first reduces it, and CUDA graphs captured before that keep writing into the tensor that is logged. Only models
    that train an indexer loss (``dsa_indexer_loss_coeff > 0``) are affected. The tracker is process-wide, so what an
    earlier model in this process left in it is cleared first. Megatron-Core builds without the function (main)
    keep their lazily sized tracker.

    Args:
        model_config: The run's model config (``dsa_indexer_loss_coeff``), the one the logging reads.
        model: This rank's model chunks, wrapped or not.
        pg_collection: The model's process groups.

    Returns:
        The tracker capacity, or 0 when nothing was initialized.
    """
    if (getattr(model_config, "dsa_indexer_loss_coeff", None) or 0.0) <= 0:
        return 0
    try:
        from megatron.core.transformer.experimental_attention_variant.dsa_logging import (
            DSAIndexerLossLoggingHelper,
            initialize_dsa_metric_tracker,
        )
    except ImportError:
        return 0
    DSAIndexerLossLoggingHelper.tracker.clear()
    return initialize_dsa_metric_tracker(model, pg_collection)


def _track_dsa_indexer_metrics(
    config: ConfigContainer,
    global_state: GlobalState,
    iteration: int,
    writer: Optional[Any],
    wandb_writer: Optional[Any],
    total_loss_dict: dict[str, Any],
    pg_collection: Optional[Any],
) -> None:
    """Log the DSA indexer loss of models that train one (``dsa_indexer_loss_coeff > 0``).

    Megatron-Core's DSA layers record their indexer losses in ``DSAIndexerLossLoggingHelper``'s tracker; this
    reduces them over the pipeline and data-parallel ranks and logs ``indexer loss`` (and ``indexer raw loss``,
    before the coefficient), averaged over the step's micro-batches. Dynamic context parallelism needs its
    physical DP x CP group for the reduction and is left out.
    """
    if (getattr(config.model, "dsa_indexer_loss_coeff", None) or 0.0) <= 0:
        return
    if getattr(config.model, "dynamic_context_parallel", False):
        return
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.experimental_attention_variant.dsa import DSAIndexerLossLoggingHelper

    DSAIndexerLossLoggingHelper.track_indexer_metrics(
        loss_scale=1 / _step_num_microbatches(global_state),
        iteration=iteration,
        writer=writer,
        pg_collection=pg_collection if pg_collection is not None else ProcessGroupCollection.use_mpu_process_groups(),
        wandb_writer=wandb_writer,
        total_loss_dict=total_loss_dict,
        num_indexer_layers=_dsa_indexer_metric_num_layers(config.model),
        preserve_groups=getattr(config.model, "cuda_graph_impl", "none") not in (None, "none"),
    )


# Attribute on GlobalState holding the running count of steps whose global token
# count was zero. GlobalState clears it when restarting an interrupted attempt.
ZERO_TOKEN_ITERS_ATTR = "_zero_token_iters"


def accumulate_zero_token_step(global_state: GlobalState, zero_token_step: torch.Tensor) -> None:
    """Record whether this step reduced an empty global token count.

    A zero global token count means every rank in the data-parallel x context-parallel
    group had a fully masked batch, so the reported loss is a substituted zero rather
    than a measured value. Counting these keeps a data or masking bug visible instead
    of it reading as a genuine 0.0 loss.

    The count stays on device and is only read back at the logging interval, so the
    training step itself never synchronizes with the host.

    Args:
        global_state: The global training state the counter is attached to.
        zero_token_step: Bool tensor that is True when the step had no tokens.
    """
    counter = getattr(global_state, ZERO_TOKEN_ITERS_ATTR, None)
    # isinstance rather than "is None" so a mocked state does not masquerade as a counter.
    if not isinstance(counter, torch.Tensor):
        counter = torch.zeros((), dtype=torch.int32, device=zero_token_step.device)
        setattr(global_state, ZERO_TOKEN_ITERS_ATTR, counter)
    counter += zero_token_step


def _consume_zero_token_iters(global_state: GlobalState) -> int:
    """Read and reset the zero-token step counter. Returns 0 when never recorded.

    Only pipeline-last-stage ranks compute a reduced loss, so ranks without a counter
    report zero.
    """
    counter = getattr(global_state, ZERO_TOKEN_ITERS_ATTR, None)
    if not isinstance(counter, torch.Tensor):
        return 0
    count = int(counter.item())
    counter.zero_()
    return count


def training_log(
    loss_dict: dict[str, torch.Tensor],
    total_loss_dict: dict[str, Any],
    learning_rate: Optional[float],
    decoupled_learning_rate: Optional[float],
    loss_scale: float,
    report_memory_flag: bool,
    skipped_iter: int,
    grad_norm: Optional[float],
    params_norm: Optional[float],
    num_zeros_in_grad: Optional[int],
    config: ConfigContainer,
    global_state: GlobalState,
    history_wct: list,
    model: list[MegatronModule],
    *,
    pg_collection: Optional[Any] = None,
    log_max_attention_logit: Optional[float] = None,
    loaded_iteration: int = 0,
    seq_length: Optional[int] = None,
) -> bool:
    """Log training stats (losses, learning rate, timings, etc.).

    Aggregates losses, logs metrics to TensorBoard and WandB (if enabled),
    and prints a formatted log string to the console on the last rank.

    Args:
        loss_dict (dict[str, torch.Tensor]): Dictionary of losses for the current step.
        total_loss_dict (dict[str, Any]): Dictionary to accumulate losses and stats
                                         across logging intervals.
        learning_rate (Optional[float]): Current learning rate.
        decoupled_learning_rate (Optional[float]): Current decoupled learning rate (if used).
        loss_scale (float): Current loss scale value.
        report_memory_flag (bool): Flag to indicate if memory usage should be reported.
        skipped_iter (int): 1 if the iteration was skipped, 0 otherwise.
        grad_norm (Optional[float]): Gradient norm if computed, else None.
        params_norm (Optional[float]): Parameter L2 norm if computed, else None.
        num_zeros_in_grad (Optional[int]): Number of zeros in gradient if computed, else None.
        config: The main configuration container.
        global_state: The global training state.
        history_wct (list): list of elapsed time per each iteration.
        model (list[MegatronModule]): megatron model state.
        pg_collection (Optional[Any]): ProcessGroupCollection to use for logging reductions.
            If None, falls back to extracting from model wrappers.
        log_max_attention_logit (Optional[float]): Maximum attention logit if available, None otherwise.
    Returns:
        bool: The updated report_memory_flag.
    """
    timers = global_state.timers
    train_state = global_state.train_state
    iteration = train_state.step
    writer = global_state.tensorboard_logger
    wandb_writer = global_state.wandb_logger
    mlflow_logger = global_state.mlflow_logger
    comet_logger = global_state.comet_logger
    energy_monitor = global_state.energy_monitor
    logger_config = config.logger
    train_config = config.train
    pg_collection = pg_collection or get_pg_collection(model)

    grad_norm = _coerce_log_scalar(grad_norm)
    params_norm = _coerce_log_scalar(params_norm)
    num_zeros_in_grad = _coerce_log_scalar(num_zeros_in_grad, as_int=True)
    log_max_attention_logit = _coerce_log_scalar(log_max_attention_logit)

    loggers_exist = (
        writer is not None or wandb_writer is not None or mlflow_logger is not None or comet_logger is not None
    )

    # Advanced, skipped, and Nan iterations.
    advanced_iters_key = "advanced iterations"
    skipped_iters_key = "skipped iterations"
    nan_iters_key = "nan iterations"
    # Advanced iterations.
    if not skipped_iter:
        total_loss_dict[advanced_iters_key] = total_loss_dict.get(advanced_iters_key, 0) + 1
    else:
        if advanced_iters_key not in total_loss_dict:
            total_loss_dict[advanced_iters_key] = 0
    # Skipped iterations.
    total_loss_dict[skipped_iters_key] = total_loss_dict.get(skipped_iters_key, 0) + skipped_iter
    got_nan = False
    for key in loss_dict:
        if not skipped_iter:
            total_loss_dict[key] = (
                total_loss_dict.get(key, torch.tensor([0.0], dtype=torch.float, device="cuda")) + loss_dict[key]
            )
        else:
            value = loss_dict[key].float().sum().item()
            is_nan = value == float("inf") or value == -float("inf") or value != value
            got_nan = got_nan or is_nan
    total_loss_dict[nan_iters_key] = total_loss_dict.get(nan_iters_key, 0) + int(got_nan)

    # Logging.
    timers_to_log = []
    if logger_config.timing_log_level >= 1:
        timers_to_log.extend(
            [
                "forward-backward",
                "layernorm-grads-all-reduce",
                "embedding-grads-all-reduce",
                "all-grads-sync",
                "params-all-gather",
                "optimizer-copy-to-main-grad",
                "optimizer-unscale-and-check-inf",
                "optimizer-clip-main-grad",
                "optimizer-count-zeros",
                "optimizer-inner-step",
                "optimizer-copy-main-to-model-params",
                "optimizer",
            ]
        )
    if logger_config.timing_log_level >= 2:
        timers_to_log.extend(
            [
                "batch-generator",
                "forward-compute",
                "backward-compute",
                "forward-recv",
                "forward-send",
                "backward-recv",
                "backward-send",
                "forward-send-forward-recv",
                "forward-send-backward-recv",
                "backward-send-forward-recv",
                "backward-send-backward-recv",
                "forward-backward-send-forward-backward-recv",
            ]
        )

    # Calculate batch size.
    batch_size = train_config.micro_batch_size * config.data_parallel_size * get_num_microbatches()

    total_iterations = total_loss_dict[advanced_iters_key] + total_loss_dict[skipped_iters_key]

    # learning rate will be None on ranks without trainable params, so we must gather across mp ranks
    learning_rate = reduce_max_stat_across_model_parallel_group(learning_rate, mp_group=pg_collection.mp)
    # Tensorboard values.
    # Timer requires all the ranks to call.
    if logger_config.log_timers_to_tensorboard and (iteration % logger_config.tensorboard_log_interval == 0):
        timer_backends = [
            (getattr(timers, "write_to_wandb", None), wandb_writer),
            (getattr(timers, "write_to_mlflow", None), mlflow_logger),
            (getattr(timers, "write_to_comet", None), comet_logger),
        ]
        timer_backends = [(write_fn, backend) for write_fn, backend in timer_backends if write_fn is not None]
        timers.write(timers_to_log, writer, iteration, normalizer=total_iterations, reset=not timer_backends)
        for index, (write_fn, backend) in enumerate(timer_backends):
            write_fn(
                timers_to_log,
                backend,
                iteration,
                normalizer=total_iterations,
                reset=index == len(timer_backends) - 1,
            )

    if config.profiling and config.profiling.record_memory_history and iteration == config.profiling.profile_step_end:
        rank = get_rank_safe()
        if not config.profiling.profile_ranks or rank in config.profiling.profile_ranks:
            snapshot = torch.cuda.memory._snapshot()
            from pickle import dump

            filename, ext = os.path.splitext(config.profiling.memory_snapshot_path)
            filename = f"{filename}_{rank}{ext}"
            with open(filename, "wb") as f:
                dump(snapshot, f)
                print_rank_0(f"Saved memory snapshot to {filename}")

    # Memory metrics must be aggregated across the PP group BEFORE the
    # writer-gated block below. The TensorBoard / W&B / MLFlow / Comet writers
    # only initialize on the last rank, but peak GPU memory typically lives on
    # the first PP stage. Compute and reduce on all ranks so the writer rank
    # emits the per-metric peak across the pipeline (issue #3167).
    memory_report: Optional[dict[str, Union[int, float]]] = None
    if logger_config.log_memory_to_tensorboard and iteration % logger_config.tensorboard_log_interval == 0:
        memory_report = report_memory(
            memory_keys=logger_config.memory_keys,
            log_device_memory_used=logger_config.log_device_memory_used,
        )
        memory_report = reduce_max_memory_across_pp_group(memory_report, pg_collection.pp)
        memory_report = {f"memory/{mem_stat}": val for (mem_stat, val) in memory_report.items()}

    if loggers_exist and iteration % logger_config.tensorboard_log_interval == 0:
        if logger_config.log_throughput_to_tensorboard:
            throughput_report = report_throughput(
                iteration=iteration,
                train_config=train_config,
                seq_length=config.dataset.seq_length,
                history_wct=history_wct,
                window_size=logger_config.throughput_window_size,
            )
            if writer:
                for metric, value in throughput_report.items():
                    writer.add_scalar(metric, value, iteration)
            if wandb_writer:
                wandb_writer.log(throughput_report, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics(_sanitize_mlflow_metrics(throughput_report), step=iteration)
            if comet_logger:
                comet_logger.log_metrics(throughput_report, step=iteration)
        if logger_config.log_memory_to_tensorboard and memory_report is not None:
            if writer:
                for metric, value in memory_report.items():
                    writer.add_scalar(metric, value, iteration)
            if wandb_writer:
                wandb_writer.log(memory_report, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics(_sanitize_mlflow_metrics(memory_report), step=iteration)
            if comet_logger:
                comet_logger.log_metrics(memory_report, step=iteration)
        if logger_config.log_runtime_to_tensorboard:
            runtime_report = report_runtime(
                train_state=train_state,
                start_time=global_state.start_time,
                seq_length=config.dataset.seq_length,
                train_iters=train_config.train_iters,
                time_unit=logger_config.runtime_time_unit,
            )
            if writer:
                for metric, value in runtime_report.items():
                    writer.add_scalar(metric, value, iteration)
            if wandb_writer:
                wandb_writer.log(runtime_report, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics(_sanitize_mlflow_metrics(runtime_report), step=iteration)
            if comet_logger:
                comet_logger.log_metrics(runtime_report, step=iteration)

        # l2 grad norm
        if logger_config.log_l2_norm_grad_to_tensorboard:
            l2_report = report_l2_norm_grad(model)
            if writer:
                for metric, value in l2_report.items():
                    writer.add_scalar(metric, value, iteration)
            if wandb_writer:
                wandb_writer.log(l2_report, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics(_sanitize_mlflow_metrics(l2_report), step=iteration)
            if comet_logger:
                comet_logger.log_metrics(l2_report, step=iteration)
        if wandb_writer:
            wandb_writer.log({"samples vs steps": train_state.consumed_train_samples}, iteration)
        if mlflow_logger:
            mlflow_logger.log_metrics({"samples vs steps": train_state.consumed_train_samples}, step=iteration)

        # learning rate
        if learning_rate is not None:
            if writer:
                writer.add_scalar("learning-rate", learning_rate, iteration)
                writer.add_scalar("learning-rate vs samples", learning_rate, train_state.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({"learning-rate": learning_rate}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics({"learning-rate": learning_rate}, step=iteration)
            if comet_logger:
                comet_logger.log_metrics({"learning-rate": learning_rate}, step=iteration)

        # decoupled lr
        if config.optimizer.decoupled_lr is not None:
            if writer:
                writer.add_scalar("decoupled-learning-rate", decoupled_learning_rate, iteration)

        # skipped samples
        if global_state.train_state.skipped_train_samples > 0:
            if writer:
                writer.add_scalar("skipped-train-samples", global_state.train_state.skipped_train_samples, iteration)
            if wandb_writer:
                wandb_writer.log({"skipped-train-samples": global_state.train_state.skipped_train_samples}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics(
                    {"skipped-train-samples": global_state.train_state.skipped_train_samples},
                    step=iteration,
                )
            if comet_logger:
                comet_logger.log_metrics(
                    {"skipped-train-samples": global_state.train_state.skipped_train_samples},
                    step=iteration,
                )

        # batch size
        if writer:
            writer.add_scalar("batch-size", batch_size, iteration)
            writer.add_scalar("batch-size vs samples", batch_size, global_state.train_state.consumed_train_samples)
        if wandb_writer:
            wandb_writer.log({"batch-size": batch_size}, iteration)
        if mlflow_logger:
            mlflow_logger.log_metrics({"batch-size": batch_size}, step=iteration)
        if comet_logger:
            comet_logger.log_metrics({"batch-size": batch_size}, step=iteration)

        # loss dict
        for key in loss_dict:
            if writer:
                writer.add_scalar(key, loss_dict[key], iteration)
                writer.add_scalar(key + " vs samples", loss_dict[key], global_state.train_state.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({key: loss_dict[key]}, iteration)
        if mlflow_logger:
            loss_metrics = {key: float(val) for key, val in loss_dict.items()}
            mlflow_logger.log_metrics(loss_metrics, step=iteration)
        if comet_logger:
            comet_logger.log_metrics({key: float(val) for key, val in loss_dict.items()}, step=iteration)

        # loss scale
        if logger_config.log_loss_scale_to_tensorboard:
            if writer:
                writer.add_scalar("loss-scale", loss_scale, iteration)
                writer.add_scalar("loss-scale vs samples", loss_scale, global_state.train_state.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({"loss-scale": loss_scale}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics({"loss-scale": loss_scale}, step=iteration)
            if comet_logger:
                comet_logger.log_metrics({"loss-scale": loss_scale}, step=iteration)

        # world size
        if logger_config.log_world_size_to_tensorboard:
            if writer:
                writer.add_scalar("world-size", get_world_size_safe(), iteration)
                writer.add_scalar(
                    "world-size vs samples", get_world_size_safe(), global_state.train_state.consumed_train_samples
                )
            if wandb_writer:
                wandb_writer.log({"world-size": get_world_size_safe()}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics({"world-size": get_world_size_safe()}, step=iteration)
            if comet_logger:
                comet_logger.log_metrics({"world-size": get_world_size_safe()}, step=iteration)

        # grad norm
        if grad_norm is not None:
            if writer:
                writer.add_scalar("grad-norm", grad_norm, iteration)
                writer.add_scalar("grad-norm vs samples", grad_norm, global_state.train_state.consumed_train_samples)
            if wandb_writer:
                wandb_writer.log({"grad-norm": grad_norm}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics({"grad-norm": grad_norm}, step=iteration)
            if comet_logger:
                comet_logger.log_metrics({"grad-norm": grad_norm}, step=iteration)

        # num zeros in grad
        if num_zeros_in_grad is not None:
            if writer:
                writer.add_scalar("num-zeros", num_zeros_in_grad, iteration)
                writer.add_scalar(
                    "num-zeros vs samples", num_zeros_in_grad, global_state.train_state.consumed_train_samples
                )
            if wandb_writer:
                wandb_writer.log({"num-zeros": num_zeros_in_grad}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics({"num-zeros": num_zeros_in_grad}, step=iteration)
            if comet_logger:
                comet_logger.log_metrics({"num-zeros": num_zeros_in_grad}, step=iteration)

        # params norm
        if params_norm is not None:
            if writer:
                writer.add_scalar("params-norm", params_norm, iteration)
                writer.add_scalar(
                    "params-norm vs samples", params_norm, global_state.train_state.consumed_train_samples
                )
            if wandb_writer:
                wandb_writer.log({"params-norm": params_norm}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics({"params-norm": params_norm}, step=iteration)
            if comet_logger:
                comet_logger.log_metrics({"params-norm": params_norm}, step=iteration)

        # max attention logit
        if log_max_attention_logit is not None:
            if writer:
                writer.add_scalar("max-attention-logit", log_max_attention_logit, iteration)
                writer.add_scalar(
                    "max-attention-logit vs samples",
                    log_max_attention_logit,
                    global_state.train_state.consumed_train_samples,
                )
            if wandb_writer:
                wandb_writer.log({"max-attention-logit": log_max_attention_logit}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics({"max-attention-logit": log_max_attention_logit}, step=iteration)
            if comet_logger:
                comet_logger.log_metrics({"max-attention-logit": log_max_attention_logit}, step=iteration)

    num_moe_experts = getattr(config.model, "num_moe_experts", None)
    if num_moe_experts is not None:
        moe_loss_scale = 1 / _step_num_microbatches(global_state)
        track_names = []

        moe_router_load_balancing_type = getattr(config.model, "moe_router_load_balancing_type", "")
        if "aux_loss" in moe_router_load_balancing_type:
            track_names.append("load_balancing_loss")
        if "seq_aux_loss" in moe_router_load_balancing_type:
            track_names.append("seq_load_balancing_loss")
        if "global_aux_loss" in moe_router_load_balancing_type:
            track_names.append("global_load_balancing_loss")
        if getattr(config.model, "moe_z_loss_coeff", None) is not None:
            track_names.append("z_loss")

        # Wrap the TB writer so MoE/MTP metrics also reach MLFlow / Comet (issue #2989).
        # No-op when neither logger is configured: the original writer is returned as-is.
        moe_metric_writer = _build_moe_metric_writer(writer, comet_logger, mlflow_logger)
        track_moe_metrics_kwargs = {
            "loss_scale": moe_loss_scale,
            "iteration": iteration,
            "writer": moe_metric_writer,
            "wandb_writer": wandb_writer,
            "total_loss_dict": total_loss_dict,
            "per_layer_logging": getattr(config.model, "moe_per_layer_logging", False),
            "force_initialize": True,
            "track_names": track_names,
            "num_layers": config.model.num_layers,
            "moe_layer_freq": getattr(config.model, "moe_layer_freq", None),
            "mtp_num_layers": getattr(config.model, "mtp_num_layers", None),
            "pg_collection": pg_collection,
        }
        if _track_moe_metrics_supports_num_moe_layers():
            track_moe_metrics_kwargs["num_moe_layers"] = _get_num_moe_layers(config.model)
        track_moe_metrics(**track_moe_metrics_kwargs)
    if getattr(config.model, "mtp_num_layers", None) is not None:
        mtp_loss_scale = _mtp_loss_scale(global_state)
        mtp_metric_writer = _build_moe_metric_writer(writer, comet_logger, mlflow_logger)
        MTPLossLoggingHelper.track_mtp_metrics(
            mtp_loss_scale, iteration, mtp_metric_writer, wandb_writer, total_loss_dict
        )
    _track_dsa_indexer_metrics(
        config,
        global_state,
        iteration,
        _build_moe_metric_writer(writer, comet_logger, mlflow_logger),
        wandb_writer,
        total_loss_dict,
        pg_collection,
    )

    if iteration % logger_config.log_interval == 0:
        elapsed_time = timers("interval-time").elapsed(barrier=True)
        elapsed_time_per_iteration = elapsed_time / total_iterations

        # Calculate GPU utilization (interval-average achieved throughput).
        #
        # The main training loop folds each step's DP-exact FLOPS (Σ tokens for the
        # linear terms, Σᵢ sᵢ² for THD attention) into
        # ``train_state.floating_point_operations_so_far`` every step, so the FLOPS
        # performed over this logging interval is exactly the delta since the last
        # log. Dividing that interval total by the *interval* elapsed time (not the
        # per-iteration average) keeps numerator and denominator over the same window.
        # This matters for variable-length THD packing: a per-step numerator (the
        # log-boundary step alone) divided by an interval-averaged time would over- or
        # under-report whenever that step is heavier/lighter than the interval mean.
        # Using the cumulative delta is also the single source of truth — it cannot
        # disagree with ``floating_point_operations_so_far`` and needs no extra reduce.
        num_flops = None
        if hasattr(config.model, "kv_channels") and hasattr(config.model, "num_attention_heads"):
            # Coerce to float — floating_point_operations_so_far is a float in
            # production, but getattr on a MagicMock test double (and an unset anchor)
            # returns a MagicMock; treat non-numerics as 0 so the math stays valid.
            flops_so_far = train_state.floating_point_operations_so_far
            if not isinstance(flops_so_far, (int, float)):
                flops_so_far = 0.0
            prev_flops = getattr(global_state, "_flops_at_last_log", 0.0)
            if not isinstance(prev_flops, (int, float)):
                prev_flops = flops_so_far
            num_flops = max(flops_so_far - prev_flops, 0.0)
            global_state._flops_at_last_log = flops_so_far
            per_gpu_tf = num_flops / elapsed_time / get_world_size_safe() / 1e12
            print_rank_0(
                f"Step Time : {elapsed_time_per_iteration:.2f}s GPU utilization: {per_gpu_tf:.1f}MODEL_TFLOP/s/GPU"
            )

        # throughput
        if num_flops is not None and logger_config.log_throughput_to_tensorboard:
            if writer:
                writer.add_scalar("throughput/tflops/device", per_gpu_tf, iteration)
                writer.add_scalar("throughput/tflops", per_gpu_tf * get_world_size_safe(), iteration)
            if wandb_writer:
                wandb_writer.log({"throughput/tflops/device": per_gpu_tf}, iteration)
                wandb_writer.log({"throughput/tflops": per_gpu_tf * get_world_size_safe()}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics(
                    metrics={
                        "throughput/tflops_per_device": per_gpu_tf,
                        "throughput/tflops": per_gpu_tf * get_world_size_safe(),
                    },
                    step=iteration,
                )
            if comet_logger:
                comet_logger.log_metrics(
                    {
                        "throughput/tflops/device": per_gpu_tf,
                        "throughput/tflops": per_gpu_tf * get_world_size_safe(),
                    },
                    step=iteration,
                )
        # timers
        if logger_config.log_timers_to_tensorboard:
            if writer:
                writer.add_scalar("iteration-time", elapsed_time_per_iteration, iteration)
            if wandb_writer:
                wandb_writer.log({"iteration-time": elapsed_time_per_iteration}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics({"iteration-time": elapsed_time_per_iteration}, step=iteration)
            if comet_logger:
                comet_logger.log_metrics({"iteration-time": elapsed_time_per_iteration}, step=iteration)

        log_string = f" [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}]"
        log_string += " iteration {:8d}/{:8d} |".format(iteration, train_config.train_iters)
        log_string += " consumed samples: {:12d} |".format(global_state.train_state.consumed_train_samples)
        if global_state.train_state.skipped_train_samples > 0:
            log_string += " skipped samples: {:12d} |".format(global_state.train_state.skipped_train_samples)
        log_string += " elapsed time per iteration (ms): {:.1f} |".format(elapsed_time_per_iteration * 1000.0)

        if num_flops is not None and logger_config.log_throughput:
            log_string += f" throughput per GPU (TFLOP/s/GPU): {per_gpu_tf:.1f} |"

        if energy_monitor is not None:
            energy = (energy_monitor.lap() / total_iterations) / get_world_size_safe()
            power = energy / elapsed_time_per_iteration
            log_string += f" energy per GPU (J/iter/GPU): {energy:.1f} |"
            log_string += f" power per GPU (W/GPU): {power:.1f} |"
            if writer:
                writer.add_scalar("iter-energy/gpu", energy, iteration)
                writer.add_scalar("power/gpu", power, iteration)
            if wandb_writer:
                wandb_writer.log({"iter-energy/gpu": energy}, iteration)
                wandb_writer.log({"power/gpu": power}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics(
                    _sanitize_mlflow_metrics({"iter-energy/gpu": float(energy), "power/gpu": float(power)}),
                    step=iteration,
                )
            if comet_logger:
                comet_logger.log_metrics({"iter-energy/gpu": float(energy), "power/gpu": float(power)}, step=iteration)

        # A fully frozen module can have no LR even after the MP reduction.
        if learning_rate is not None:
            log_string += f" learning rate: {learning_rate:.6E} |"
        log_string += f" global batch size: {batch_size:5d} |"
        for key in total_loss_dict:
            if key not in [advanced_iters_key, skipped_iters_key, nan_iters_key]:
                avg = total_loss_dict[key].item() / float(max(1, total_loss_dict[advanced_iters_key]))
                if avg >= 0.0:
                    log_string += " {}: {:.6E} |".format(key, avg)
                total_loss_dict[key] = torch.tensor([0.0], dtype=torch.float, device="cuda")
        log_string += f" loss scale: {loss_scale:.1f} |"
        if grad_norm is not None:
            log_string += f" grad norm: {grad_norm:.3f} |"
        if num_zeros_in_grad is not None:
            log_string += f" num zeros: {num_zeros_in_grad} |"
        if params_norm is not None:
            log_string += f" params norm: {params_norm:.3f} |"
        if log_max_attention_logit is not None:
            log_string += f" max attention logit: {log_max_attention_logit:.3f} |"
        log_string += " number of skipped iterations: {:3d} |".format(total_loss_dict[skipped_iters_key])
        log_string += " number of nan iterations: {:3d} |".format(total_loss_dict[nan_iters_key])
        # Only surfaced when non-zero: these steps report a substituted 0.0 loss, which
        # is otherwise indistinguishable from a real one. Keeping the field out of the
        # normal log line leaves existing log output unchanged.
        zero_token_iters = _consume_zero_token_iters(global_state)
        if zero_token_iters > 0:
            log_string += " number of zero-token iterations: {:3d} |".format(zero_token_iters)
            # The substituted 0.0 loss also reaches the metric writers, so record the count
            # next to it there. Written only when non-zero, so healthy runs log the same metrics.
            if writer:
                writer.add_scalar("zero-token-iterations", zero_token_iters, iteration)
            if wandb_writer:
                wandb_writer.log({"zero-token-iterations": zero_token_iters}, iteration)
            if mlflow_logger:
                mlflow_logger.log_metrics({"zero-token-iterations": zero_token_iters}, step=iteration)
            if comet_logger:
                comet_logger.log_metrics({"zero-token-iterations": zero_token_iters}, step=iteration)
        total_loss_dict[advanced_iters_key] = 0
        total_loss_dict[skipped_iters_key] = 0
        total_loss_dict[nan_iters_key] = 0
        print_rank_last(log_string)
        if report_memory_flag:
            # Report memory after optimizer state has been initialized.
            if torch.distributed.get_rank() == 0:
                num_microbatches = get_num_microbatches()
                report_theoretical_memory(config, num_microbatches=num_microbatches, verbose=True)
            memory_string = f"(after {iteration} iterations) memory (GB)"
            for metric, value in report_memory(
                logger_config.memory_keys, log_device_memory_used=logger_config.log_device_memory_used
            ).items():
                memory_string += f" | {metric}: {value}"
            if torch.distributed.get_rank(group=pg_collection.dp) == 0:
                print("[Rank {}] {}".format(torch.distributed.get_rank(), memory_string), flush=True)
            cuda_graphs_enabled = (
                getattr(config.model, "cuda_graph_impl", "none") != "none"
                or config.optimizer.optimizer_cuda_graph
                or getattr(config.model, "vision_cuda_graph_impl", None) == "transformer_engine"
            )
            memory_reporting_iterations = 2
            if cuda_graphs_enabled:
                # Capture runs at the zero-based warmup-step offset. training_log runs
                # after that step, so warmup_steps + 1 is the post-capture iteration.
                memory_reporting_iterations = max(
                    memory_reporting_iterations,
                    getattr(config.model, "cuda_graph_warmup_steps", 0) + 1,
                )
            if iteration >= loaded_iteration + memory_reporting_iterations:
                # Always include optimizer state memory and, when enabled, CUDA graph
                # capture memory before disabling the one-shot report.
                report_memory_flag = False
        timers.log(timers_to_log, normalizer=logger_config.log_interval)

    return report_memory_flag


def report_memory(memory_keys: Optional[dict[str, str]], *, log_device_memory_used: bool = False) -> dict:
    """
    Logs the memory usage of the model.
    This metric calls the torch memory stats API for CUDA and reports different memory statistics.
    The following statistics are recorded:
    +------------------------+----------------------------------------------------------------------------------------+
    | Statistic              | Description                                                                            |
    +========================+========================================================================================+
    | current_allocated_mem  | Current amount of allocated memory in gigabytes.                                       |
    +------------------------+----------------------------------------------------------------------------------------+
    | current_active_mem     | Current amount of active memory in gigabytes at the time of recording.                 |
    +------------------------+----------------------------------------------------------------------------------------+
    | current_inactive_mem   | Current amount of inactive, non-releaseable memory in gigabytes.                       |
    +------------------------+----------------------------------------------------------------------------------------+
    | current_reserved_mem   | Current amount of reserved memory in gigabytes at the time of recording.               |
    +------------------------+----------------------------------------------------------------------------------------+
    | peak_allocated_mem     | Peak amount of allocated memory in gigabytes.                                          |
    +------------------------+----------------------------------------------------------------------------------------+
    | peak_active_mem        | Peak amount of active memory in gigabytes at the time of recording.                    |
    +------------------------+----------------------------------------------------------------------------------------+
    | peak_inactive_mem      | Peak amount of inactive, non-releaseable memory in gigabytes at the time of recording. |
    +------------------------+----------------------------------------------------------------------------------------+
    | peak_reserved_mem      | Peak amount of reserved memory in gigabytes at the time of recording.                  |
    +------------------------+----------------------------------------------------------------------------------------+
    | alloc_retries          | Number of failed cudaMalloc calls that result in a cache flush and retry.              |
    +------------------------+----------------------------------------------------------------------------------------+
    Args:
        memory_keys (dict[str, str], optional): A dict specifying memory statistics to log. Keys
            are the names of memory statistics to log from `torch.cuda.memory_stats()`, and values
            are the names they will be logged under. If not provided, the above statistics are
            logged. Defaults to None.
        log_device_memory_used (bool): If True, also report ``mem-device-used-gigabytes``, the total
            memory currently in use on the device as reported by NVML (``torch.cuda.device_memory_used``,
            the same figure ``nvidia-smi`` shows). Unlike the allocator statistics above this covers
            memory outside the caching allocator (CUDA context, NCCL / dispatcher buffers, other
            processes). It is a point-in-time value, not a peak. Defaults to False.
    Returns:
        Memory metrics dictionary.
    """

    def _to_gigabytes(num_bytes: int | float) -> float:
        gigabytes = num_bytes / 1.0e9
        # Round to preserve 5 significant digits
        if gigabytes != 0:
            order_of_magnitude = int(math.floor(math.log10(abs(gigabytes))))
            gigabytes = round(gigabytes, -order_of_magnitude + 4)
        return gigabytes

    memory_stats = torch.cuda.memory_stats()
    memory_keys = memory_keys if memory_keys else MEMORY_KEYS

    # simplify and reformat the memory_stats
    memory_report = {}
    for torch_name, name in memory_keys.items():
        if torch_name in memory_stats:
            # Convert to gigabytes
            if "bytes" in torch_name:
                memory_report[name.replace("bytes", "gigabytes")] = _to_gigabytes(memory_stats[torch_name])
            else:
                memory_report[name] = memory_stats[torch_name]

    if log_device_memory_used:
        device_memory_used = getattr(torch.cuda, "device_memory_used", None)
        if device_memory_used is None:
            raise RuntimeError(
                "logger.log_device_memory_used requires torch.cuda.device_memory_used (PyTorch >= 2.7); "
                "disable the option or upgrade PyTorch."
            )
        memory_report["mem-device-used-gigabytes"] = _to_gigabytes(device_memory_used())

    return memory_report


def report_l2_norm_grad(model: list[MegatronModule]) -> dict:
    """
    Computes and logs the L2 norm of gradients.
    L2 norms are calculated after the reduction of gradients across GPUs. This function iterates over the parameters
    of the model and may cause a reduction in throughput while training large models. In order to ensure the
    correctness of the norm, this function should be called after gradient unscaling in cases where gradients
    are scaled.
    The following statistics are recorded:
    +-----------------------------------------------+-----------------------------------------------------+
    | Key                                           | Logged data                                         |
    +===============================================+=====================================================+
    |                                               | L2 norm of the gradients of all parameters in       |
    | ``l2_norm/grad/global``                       | the model.                                          |
    +-----------------------------------------------+-----------------------------------------------------+
    |                                               | Layer-wise L2 norms                                 |
    | ``l2_norm/grad/LAYER_NAME``                   |                                                     |
    |                                               |                                                     |
    +-----------------------------------------------+-----------------------------------------------------+
    Args:
        model (Union[MegatronModule, list[MegatronModule]]): megatron model state.
    Returns:
        Dictionary with L2 norms for each layer.
    """
    norm = 0.0
    optimizer_metrics = {}

    for model_chunk in model:
        for name, p in model_chunk.named_parameters():
            if p.requires_grad and p.main_grad is not None:
                if f"l2_norm/grad/{name}" not in optimizer_metrics:
                    param_grad_norm = torch.linalg.vector_norm(p.main_grad)
                    optimizer_metrics[f"l2_norm/grad/{name}"] = param_grad_norm

        for metric in optimizer_metrics:
            if metric.startswith("l2_norm/grad"):
                norm += optimizer_metrics[metric] ** 2

        optimizer_metrics["l2_norm/grad/global"] = norm**0.5

        for metric in optimizer_metrics:
            if isinstance(optimizer_metrics[metric], torch.Tensor):
                optimizer_metrics[metric] = optimizer_metrics[metric].item()

    return optimizer_metrics


def report_runtime(
    train_state: TrainState, start_time: int, seq_length: int, train_iters: int, time_unit: str = "seconds"
) -> dict:
    """
    Estimates total training time.
    The training time is computed by taking the time elapsed for the current duration and multiplying
    out to the full extended length of the training run.
    This metric provides a best attempt estimate. This estimate may be inaccurate if throughput
    changes through training or other significant changes are made to the model or dataloader.
    The following statistics are recorded:
    +-----------------------------+-------------------------------+
    | Key                         | Logged data                   |
    +=============================+===============================+
    | `time/remaining_estimate`   | Estimated time to completion  |
    +-----------------------------+-------------------------------+
    | `time/tokens`               | Number of consumed tokens     |
    +-----------------------------+-------------------------------+
    | `time/samples`              | Number of consumed samples    |
    +-----------------------------+-------------------------------+
    | `time/batches`              | Number of consumed batches    |
    +-----------------------------+-------------------------------+
    | `time/total`                | Total training time           |
    +-----------------------------+-------------------------------+
    Args:
        train_state,
        start_time (int): time when training was started.
        seq_length (int): model sequence length.
        train_iters (int): number of train iters to be done per training.
        time_unit (str, optional): Time unit to use for `time` logging. Can be one of
            'seconds', 'minutes', 'hours', or 'days'. Defaults to 'hours'.
    """
    elapsed_dur = train_state.step / train_iters

    divider = 1
    if time_unit == "seconds":
        divider = 1
    elif time_unit == "minutes":
        divider = 60
    elif time_unit == "hours":
        divider = 60 * 60
    elif time_unit == "days":
        divider = 60 * 60 * 24
    else:
        raise ValueError(
            f'Invalid time_unit: {time_unit}. Must be one of "seconds", "minutes", "hours", or "days".',
        )

    time_metrics = {}
    elapsed_time = time.time() - start_time
    rate = elapsed_time / elapsed_dur
    remaining_time = rate * (1 - elapsed_dur)
    time_metrics["time/remaining_estimate"] = remaining_time / divider

    time_metrics["time/tokens"] = train_state.consumed_train_samples * seq_length
    time_metrics["time/samples"] = train_state.consumed_train_samples
    time_metrics["time/batches"] = train_state.step
    time_metrics["time/total"] = (time.time() - start_time) / divider

    return time_metrics


def report_throughput(
    train_config: TrainingConfig,
    iteration: int,
    seq_length: int,
    history_wct: list,
    window_size: int,
) -> dict:
    """
    Logs the training throughput and utilization.
    The training throughput is logged on the event once we have reached the `window_size` threshold.
    The following statistics are recorded:
    +-------------------------------------+-----------------------------------------------------------+
    | Key                                 | Logged data                                               |
    +=====================================+===========================================================+
    |                                     | Rolling average (over `window_size` most recent           |
    | `throughput/batches_per_sec`        | batches) of the number of batches processed per second.   |
    |                                     |                                                           |
    +-------------------------------------+-----------------------------------------------------------+
    |                                     | Rolling average (over `window_size` most recent           |
    | `throughput/samples_per_sec`        | batches) of the number of samples processed per second.   |
    |                                     |                                                           |
    +-------------------------------------+-----------------------------------------------------------+
    |                                     | Rolling average (over `window_size` most recent           |
    | `throughput/tokens_per_sec`         | batches) of the number of tokens processed per second.    |
    |                                     | Only logged if dataspec returns tokens per batch.         |
    +-------------------------------------+-----------------------------------------------------------+
    | `throughput/device/batches_per_sec` | `throughput/batches_per_sec` divided by world size.       |
    +-------------------------------------+-----------------------------------------------------------+
    | `throughput/device/samples_per_sec` | `throughput/samples_per_sec` divided by world size.       |
    +-------------------------------------+-----------------------------------------------------------+
    |                                     | `throughput/tokens_per_sec` divided by world size. Only   |
    | `throughput/device/tokens_per_sec`  | logged if dataspec returns tokens per batch.              |
    |                                     |                                                           |
    +-------------------------------------+-----------------------------------------------------------+
    Args:
        train_config (TrainingConfig): model train config.
        iteration (int): current train iteration.
        seq_length (int): model sequence length.
        history_wct (list): list of elapsed time per each iteration.
        window_size (int, optional): Number of batches to use for a rolling average of throughput.
    Returns:
        Dictionary with throughput metrics.
    """
    if len(history_wct) >= window_size:
        history_iters = [i for i in range(iteration - window_size + 1, iteration + 1)]
        history_samples = [i * train_config.global_batch_size for i in history_iters]
        history_tokens = [i * seq_length for i in history_samples]
        world_size = get_world_size_safe()
        elapsed_batches = len(history_samples) - 1
        elapsed_samples = int(history_samples[-1]) - int(history_samples[0])
        elapsed_tokens = int(history_tokens[-1]) - int(history_tokens[0])
        elapsed_wct = history_wct[-1] - history_wct[0]

        # Skip throughput calculation if elapsed_wct is zero or negative
        # This can happen during checkpoint resumption when history_wct is reinitialized
        # and the first few iterations are very fast or have identical timestamps
        if elapsed_wct <= 0:
            print_rank_0(
                f"Warning: elapsed_wct is {elapsed_wct}, skipping throughput calculation at iteration {iteration}"
            )
            return {}

        batches_per_sec = elapsed_batches / elapsed_wct
        samples_per_sec = elapsed_samples / elapsed_wct
        dev_batches_per_sec = batches_per_sec / world_size
        dev_samples_per_sec = samples_per_sec / world_size
        metrics = {
            "throughput/batches_per_sec": batches_per_sec,
            "throughput/samples_per_sec": samples_per_sec,
            "throughput/device/batches_per_sec": dev_batches_per_sec,
            "throughput/device/samples_per_sec": dev_samples_per_sec,
            "throughput/micro_batch_size": train_config.micro_batch_size,
            "throughput/global_batch_size": train_config.global_batch_size,
        }
        if elapsed_tokens > 0:
            tokens_per_sec = elapsed_tokens / elapsed_wct
            dev_tokens_per_sec = tokens_per_sec / world_size
            metrics.update({"throughput/tokens_per_sec": tokens_per_sec})
            metrics.update({"throughput/device/tokens_per_sec": dev_tokens_per_sec})

        return metrics

    return {}


def prepare_forward_step_func(forward_step_func: ForwardStepCallable, state: GlobalState) -> ForwardStepCallable:
    """Convenience function to check and inject GlobalState in one call.

    This combines needs_global_state_injection() and maybe_inject_state() for cleaner code.
    Call this once at the beginning of train() or evaluate() to prevent creating new
    partial objects every iteration.

    Wrapping once is safe since:
    - functools.partial stores a reference to the state object, not a copy
    - When state.train_state.step or other fields change, the partial sees those changes
    - No staleness issues because GlobalState is mutable and passed by reference

    Functor support:
    - Works with both regular functions (def forward_step(...)) and callable classes
    - For functors: inspect.signature() inspects the __call__ method
    - For functors: partial(functor_instance, state) preserves functor's internal state
    - Example: If functor has self.call_count, it still increments correctly

    Args:
        forward_step_func: The original forward step function or functor
        state: The GlobalState object to inject if needed

    Returns:
        The wrapped function (if injection needed) or original function
    """
    needs_injection = needs_global_state_injection(forward_step_func)
    return maybe_inject_state(forward_step_func, state, needs_injection=needs_injection)


def needs_global_state_injection(forward_step_func: ForwardStepCallable) -> bool:
    """Check if a forward step function needs GlobalState injection.

    This function does the signature inspection once to determine if state should be injected.
    It's more efficient than repeated signature inspection in the training loop.

    Detection logic:
    1. First checks for GlobalState type annotation in any parameter
    2. Falls back to checking if first parameter is named 'state' or 'global_state'

    Args:
        forward_step_func: The forward step function to inspect.

    Returns:
        True if GlobalState should be injected, False otherwise.
    """
    signature = inspect.signature(forward_step_func)
    parameters = signature.parameters
    param_names = list(parameters.keys())

    # Check for GlobalState type annotation in any parameter
    for param_name, param in parameters.items():
        if param.annotation != inspect.Parameter.empty:
            # Handle both direct GlobalState and string annotations
            if (
                param.annotation == GlobalState
                or (isinstance(param.annotation, str) and "GlobalState" in param.annotation)
                or (hasattr(param.annotation, "__name__") and param.annotation.__name__ == "GlobalState")
            ):
                # Found GlobalState annotation - needs injection
                return True

    # Fallback: Check if the first parameter is named 'state' or 'global_state'
    return param_names and param_names[0] in ("state", "global_state")


def maybe_inject_state(
    forward_step_func: ForwardStepCallable, state: GlobalState, needs_injection: Optional[bool] = None
) -> ForwardStepCallable:
    """Optionally inject GlobalState into forward_step functions that expect it.

    Determines whether to inject state by inspecting function signature:
    1. First checks for GlobalState type annotation in any parameter
    2. Falls back to checking if first parameter is named 'state'
    3. Otherwise assumes the function doesn't expect state

    Supported signatures:
    - (data_iterator, model) → no injection
    - (data_iterator, model, return_schedule_plan) → no injection
    - (state: GlobalState, data_iterator, model) → inject state
    - (state: GlobalState, data_iterator, model, return_schedule_plan) → inject state
    - (state, data_iterator, model) → inject state (fallback to name-based detection)

    Args:
        forward_step_func: The original forward step function.
        state: The GlobalState object to potentially inject.
        needs_injection: Whether injection is needed (optional, will be inspected if None).
                        Pass this to avoid repeated signature inspection in training loops.

    Returns:
        The original function or a partial function with GlobalState injected.
    """
    if needs_injection is None:
        needs_injection = needs_global_state_injection(forward_step_func)

    if needs_injection:
        return partial(forward_step_func, state)
    else:
        return forward_step_func
