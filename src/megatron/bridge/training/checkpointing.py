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

"""Input/output checkpointing."""

import contextlib
import gc
import inspect
import os
import random
import shutil
import sys
import threading
from abc import ABC
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum, auto
from functools import partial
from logging import getLogger
from pathlib import Path
from time import time
from types import SimpleNamespace
from typing import Any, Callable, Literal, Optional, Protocol, Union, runtime_checkable

import numpy as np
import torch
import torch.nn.functional as F
from megatron.core import dist_checkpointing, tensor_parallel
from megatron.core.dist_checkpointing.dict_utils import nested_values
from megatron.core.dist_checkpointing.mapping import (
    ShardedObject,
    ShardedStateDict,
    ShardedTensor,
    ShardedTensorFactory,
)
from megatron.core.dist_checkpointing.serialization import StateDict
from megatron.core.dist_checkpointing.strategies.fully_parallel import (
    FullyParallelLoadStrategyWrapper,
    FullyParallelSaveStrategyWrapper,
)
from megatron.core.dist_checkpointing.strategies.torch import (
    TorchDistLoadShardedStrategy,
    TorchDistSaveShardedStrategy,
    _get_filesystem_reader,
)
from megatron.core.dist_checkpointing.utils import _clean_metadata_for_serialization
from megatron.core.distributed import DistributedDataParallel
from megatron.core.fp8_utils import FP8_TENSOR_CLASS, HAVE_TE_FP8_TENSOR_CLASS
from megatron.core.msc_utils import MultiStorageClientFeature
from megatron.core.num_microbatches_calculator import update_num_microbatches
from megatron.core.optimizer import DistributedOptimizer, MegatronOptimizer, distrib_optimizer
from megatron.core.optimizer.layer_wise_optimizer import LayerWiseDistributedOptimizer
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.rerun_state_machine import get_rerun_state_machine
from megatron.core.transformer import MegatronModule
from megatron.core.transformer.module import Float16Module
from megatron.core.utils import (
    get_model_config,
    get_pg_rank,
    get_pg_size,
    grant_shape_mismatch_for_gtp_padding,
    resolve_gtp_pad_for_alignment,
    unwrap_model,
)
from megatron.training.checkpointing import save_tokenizer_assets
from modelopt.torch.opt.plugins import (
    restore_modelopt_state,
    save_modelopt_state,
    save_sharded_modelopt_state,
)
from torch.distributed.tensor import DTensor

from megatron.bridge.models.conversion.glu import (
    classify_glu_fc1,
    get_glu_interleave_size,
)
from megatron.bridge.models.conversion.glu import (
    deinterleave_glu_tensor as _deinterleave_glu_tensor,
)
from megatron.bridge.models.conversion.glu import (
    interleave_glu_tensor as _interleave_glu_tensor,
)
from megatron.bridge.peft.base import PEFT
from megatron.bridge.training import fault_tolerance
from megatron.bridge.training.callbacks import CallbackContext, CallbackManager, should_fire
from megatron.bridge.training.config import CheckpointConfig, ConfigContainer
from megatron.bridge.training.gtp import (
    _get_checkpoint_weight_topology,
    _get_dataloader_process_group,
    _validate_checkpoint_weight_topology,
    get_data_distribution_group,
    get_transformer_config,
)
from megatron.bridge.training.optim import (
    hybrid_optimizer_state_loading,
    memory_efficient_precision_aware_optimizer_state_checkpointing,
    sync_hybrid_device_optimizer_fp32_master_copies,
)
from megatron.bridge.training.state import GlobalState, TrainState
from megatron.bridge.training.utils import comet_utils, mlflow_utils, wandb_utils
from megatron.bridge.training.utils.checkpoint_utils import (
    checkpoint_exists,
    ensure_directory_exists,
    file_exists,
    get_checkpoint_name,
    get_checkpoint_run_config_filename,
    get_checkpoint_tracker_filename,
    get_checkpoint_train_state_filename,
    get_hf_source_from_model_config,
    is_checkpoint_iteration_directory,
    is_hf_checkpoint_dir,
    join_paths,
    read_run_config,
    read_train_state,
)
from megatron.bridge.training.utils.log_utils import append_to_progress_log
from megatron.bridge.training.utils.optimizer_utils import uses_distributed_optimizer
from megatron.bridge.training.utils.pg_utils import get_pg_collection
from megatron.bridge.utils.common_utils import (
    get_rank_safe,
    is_last_rank,
    print_rank_0,
)
from megatron.bridge.utils.import_utils import safe_import
from megatron.bridge.utils.instantiate_utils import _validate_target_prefix
from megatron.bridge.utils.safe_pickle import energon_torch_load


# MCore main uses FQN-safe optimizer keys; the supported dev pin still uses tuple keys.
_get_legacy_grad_dtypes = getattr(distrib_optimizer, "get_legacy_grad_dtypes", None)
_CHECKPOINT_FORMAT_VERSION = 3.1 if _get_legacy_grad_dtypes is not None else 3.0
# The supported dev pin predates per-rank object loading.
_FULLY_PARALLEL_LOAD_HAS_PER_RANK_OBJECTS = (
    "per_rank_object_load" in inspect.signature(FullyParallelLoadStrategyWrapper).parameters
)

# The supported dev pin exposes a load-only policy and has no save-side opt-out.
_FULLY_PARALLEL_SAVE_HAS_VALIDATION_POLICY = (
    "validate_access_integrity" in inspect.signature(FullyParallelSaveStrategyWrapper).parameters
)


_, HAVE_RESIL = safe_import("nvidia_resiliency_ext.checkpointing")

try:
    from megatron.core.distributed.fsdp.src.megatron_fsdp import MegatronFSDP
    from megatron.core.distributed.fsdp.src.megatron_fsdp.uneven_dtensor import (
        gather_uneven_dtensor_to_full_tensor,
        preprocess_state_dict_for_uneven_dtensor,
    )
    from megatron.core.transformer.fsdp_dtensor_checkpoint import (
        handle_experts_in_state_dict,
        handle_fp8_extra_state_case,
        handle_swiglu_in_state_dict,
        print_diff_in_state_dicts,
    )

    HAVE_MEGATRON_FSDP = True
except ImportError:
    HAVE_MEGATRON_FSDP = False

try:
    from megatron.core.transformer.fsdp_dtensor_checkpoint import handle_gdn_in_state_dict
except ImportError:
    handle_gdn_in_state_dict = None

# Available from megatron-core with fused-MLA / MTP fsdp_dtensor support; None on older cores,
# where the corresponding preprocessing and validation steps are skipped.
try:
    from megatron.core.transformer.fsdp_dtensor_checkpoint import (
        handle_mla_down_proj_in_state_dict,
        handle_mtp_in_state_dict,
        validate_fsdp_dtensor_model_load,
    )
except ImportError:
    handle_mla_down_proj_in_state_dict = None
    handle_mtp_in_state_dict = None
    validate_fsdp_dtensor_model_load = None

try:
    from nvidia_resiliency_ext.checkpointing.async_ckpt.core import AsyncRequest as NVRxAsyncRequest
    from nvidia_resiliency_ext.checkpointing.async_ckpt.filesystem_async import FileSystemWriterAsync
    from nvidia_resiliency_ext.checkpointing.async_ckpt.state_dict_saver import (
        save_state_dict_async_finalize,
        save_state_dict_async_plan,
    )

    HAVE_NVRX = True
except (ImportError, ModuleNotFoundError):
    NVRxAsyncRequest = ABC
    HAVE_NVRX = False

TRACKER_PREFIX = "latest"
_CHECKPOINT_VERSION = None

logger = getLogger(__name__)
_NON_PERSISTENT_CKPT_SUBDIR = "non_persistent"
_DIRECT_ITERATION_DIR_SENTINEL = -2
_CHECKPOINT_CLEANUP_LOCK = threading.Lock()

HF_WEIGHTS_SUBDIR = "hf"
# Subdirectory of the model checkpoint dir where dataloader stream-position state is colocated by
# default (currently only Megatron Energon). Used to derive dataloader_save / dataloader_load when
# those config fields are left unset.
DATALOADER_STATE_SUBDIR = "energon"


def _get_run_config_tp_pp(model_config: Mapping[str, Any]) -> tuple[int, int]:
    """Read TP/PP sizes from a flat provider or nested HybridModel config."""
    transformer_config = model_config.get("transformer")
    parallel_config = transformer_config if isinstance(transformer_config, Mapping) else model_config
    return (
        parallel_config["tensor_model_parallel_size"],
        parallel_config["pipeline_model_parallel_size"],
    )


class _CpuTorchDistSaveShardedStrategy(TorchDistSaveShardedStrategy):
    """Run MCore's synchronous torch-dist writer without a CUDA staging barrier."""

    @staticmethod
    def _run_finalize(finalize_fn: Callable[[], None]) -> None:
        """Use a backend-compatible device for MCore's failure-status tensor."""
        if torch.distributed.is_initialized() and torch.distributed.get_backend() == "nccl":
            finalize_fn()
            return

        current_device = torch.cuda.current_device
        try:
            torch.cuda.current_device = lambda: torch.device("cpu")
            finalize_fn()
        finally:
            torch.cuda.current_device = current_device

    def save(self, sharded_state_dict: ShardedStateDict, checkpoint_dir: Path) -> None:
        """Save CPU tensors synchronously without calling ``torch.cuda.synchronize``."""
        if "async_strategy" not in inspect.signature(TorchDistSaveShardedStrategy.async_save).parameters:
            # New MCore uses PyTorch's CPU-safe synchronous writer directly.
            return super().save(sharded_state_dict, checkpoint_dir)

        # Older MCore pins still stage synchronous saves through their async writer.
        async_request = self.async_save(sharded_state_dict, checkpoint_dir, async_strategy="mcore")
        preload_fn = async_request.preload_fn
        if preload_fn is not None:
            if not isinstance(preload_fn, partial):
                raise TypeError(f"Expected a partial CPU preload callback, got {type(preload_fn).__name__}.")
            bound = inspect.signature(preload_fn.func).bind_partial(
                *preload_fn.args,
                **(preload_fn.keywords or {}),
            )
            if "non_blocking" not in bound.signature.parameters:
                raise TypeError("MCore checkpoint preload callback does not accept non_blocking.")
            bound.arguments["non_blocking"] = False
            async_request = async_request._replace(
                preload_fn=partial(preload_fn.func, *bound.args, **bound.kwargs),
            )
        async_request = async_request._replace(
            finalize_fns=[partial(self._run_finalize, finalize_fn) for finalize_fn in async_request.finalize_fns],
        )
        async_request.execute_sync()


# ============================================================================
# Checkpoint version and utilities
# ============================================================================


def _get_global_non_persistent_checkpoint_dirs(
    load_dir: str | None,
    ckpt_cfg: CheckpointConfig,
) -> tuple[str, ...]:
    """Return the configured global non-persistent checkpoint sources."""
    if ckpt_cfg.non_persistent_global_ckpt_dir:
        return (ckpt_cfg.non_persistent_global_ckpt_dir,)

    checkpoint_dirs = []
    for checkpoint_root in (getattr(ckpt_cfg, "save", None), load_dir):
        if isinstance(checkpoint_root, str) and checkpoint_root:
            checkpoint_dir = os.path.join(checkpoint_root, _NON_PERSISTENT_CKPT_SUBDIR)
            if checkpoint_dir not in checkpoint_dirs:
                checkpoint_dirs.append(checkpoint_dir)
    return tuple(checkpoint_dirs)


def _has_global_non_persistent_checkpoint(load_dir: str | None, ckpt_cfg: CheckpointConfig) -> bool:
    """Return whether the configured global non-persistent checkpoint source exists."""
    if ckpt_cfg.non_persistent_ckpt_type != "global":
        return False

    return any(checkpoint_exists(path) for path in _get_global_non_persistent_checkpoint_dirs(load_dir, ckpt_cfg))


def set_checkpoint_version(value: float) -> None:
    """Set the global checkpoint version number.

    Args:
        value: The checkpoint version number (e.g., 3.0).
    """
    global _CHECKPOINT_VERSION
    if _CHECKPOINT_VERSION is not None:
        # Minor versions change optimizer keys, not the QKV layout controlled by this global.
        assert value is not None and int(_CHECKPOINT_VERSION) == int(value), "checkpoint versions do not match"
    _CHECKPOINT_VERSION = value


def get_checkpoint_version() -> Optional[float]:
    """Get the global checkpoint version number.

    Returns:
        The checkpoint version number, or None if not set.
    """
    global _CHECKPOINT_VERSION
    return _CHECKPOINT_VERSION


def delete_extra_state(state_dict):
    """Delete all extra state keys from the model state dictionary.

    This function removes all keys containing '_extra_state' from the model
    portion of the state dictionary. This is useful for cleaning up corrupted
    or problematic extra state that can cause issues during model loading.

    Args:
        state_dict: The state dictionary. Can be either:
                   - A full checkpoint dict with a "model" key, or
                   - A model state dict directly

    Returns:
        The modified state dictionary with extra state keys removed.
    """
    # Handle both cases: full checkpoint dict with "model" key or direct model state dict
    if isinstance(state_dict, dict) and "model" in state_dict:
        # Full checkpoint dict case
        target_dict = state_dict["model"]
    else:
        # Direct model state dict case
        target_dict = state_dict

    # If target is not a mapping-like object, nothing to clean
    if not hasattr(target_dict, "keys"):
        return state_dict

    # Some objects may implement keys() but not be directly iterable into a list (e.g., mocks)
    try:
        keys = list(target_dict.keys())
    except Exception:
        return state_dict

    for key in keys:
        if isinstance(key, str) and "_extra_state" in key:
            del target_dict[key]
    return state_dict


def _get_checkpoint_format(checkpoint_path: str) -> str:
    """Determine the checkpoint format by examining the checkpoint directory.

    Args:
        checkpoint_path: Path to the checkpoint directory.

    Returns:
        The checkpoint format string. One of ``"torch_dist"``, ``"fsdp_dtensor"`` or ``"hf"``.
    """
    # Check for Megatron Core distributed checkpoint first
    if dist_checkpointing.check_is_distributed_checkpoint(checkpoint_path):
        print_rank_0(f" Auto-detected checkpoint format as 'torch_dist' from {checkpoint_path}.")
        return "torch_dist"

    # Check for PyTorch DCP format (.metadata file exists)
    if MultiStorageClientFeature.is_enabled():
        msc = MultiStorageClientFeature.import_package()
        checkpoint_dir = msc.Path(checkpoint_path)
        is_torch_dcp = checkpoint_dir.joinpath(".metadata").exists()
    else:
        is_torch_dcp = os.path.exists(os.path.join(checkpoint_path, ".metadata"))

    if is_torch_dcp:
        # Assume fsdp_dtensor for PyTorch DCP format
        return "fsdp_dtensor"

    # HuggingFace full-model format (raw HF repo OR the extra ``iter_*/hf`` export written
    # by Bridge with ``also_save_hf_checkpoint=True``).
    if is_hf_checkpoint_dir(checkpoint_path):
        print_rank_0(f" Auto-detected checkpoint format as 'hf' from {checkpoint_path}.")
        return "hf"

    raise NotImplementedError(f"Unknown checkpoint format in {checkpoint_path}")


def find_checkpoint_rank_0(checkpoints_path: str, iteration: int, release: bool = False) -> Optional[str]:
    """Find the checkpoint directory for a given iteration, assuming distributed checkpoints.

    Args:
        checkpoints_path: Base directory where checkpoints are stored.
        iteration: The training iteration number.
        release: If True, searches within the 'release' directory.

    Returns:
        The full path to the checkpoint directory if it's a valid distributed checkpoint, else None.
    """
    # Get the base directory for the iteration using the simplified get_checkpoint_name
    checkpoint_dir = get_checkpoint_name(checkpoints_path, iteration, release=release)

    # Check if this directory is a valid distributed checkpoint
    if dist_checkpointing.check_is_distributed_checkpoint(checkpoint_dir):
        return checkpoint_dir

    return None


def read_metadata(tracker_filename: str) -> tuple[int, bool]:
    """Read the metadata from the Megatron-LM tracker file.

    Args:
        tracker_filename: Path to the tracker file.

    Returns:
        A tuple containing the iteration number and a boolean indicating if it's a release checkpoint.
    """
    iteration = 0
    release = False

    if MultiStorageClientFeature.is_enabled():
        msc = MultiStorageClientFeature.import_package()
        open_file = msc.open
    else:
        open_file = open

    with open_file(tracker_filename, "r") as f:
        metastring = f.read().strip()
        try:
            iteration = int(metastring)
        except ValueError:
            release = metastring == "release"
            if not release:
                print_rank_0("ERROR: Invalid metadata file {}. Exiting".format(tracker_filename))
                sys.exit()
    assert iteration > 0 or release, "error parsing metadata file {}".format(tracker_filename)

    # Get the max iteration retrieved across the ranks.
    if torch.distributed.is_initialized():
        iters_cuda = torch.tensor([iteration], dtype=torch.long, device="cuda")
        torch.distributed.all_reduce(iters_cuda, op=torch.distributed.ReduceOp.MAX)
        max_iter = iters_cuda[0].item()

        # We should now have all the same iteration.
        # If not, print a warning and chose the maximum
        # iteration across all ranks.
        if iteration != max_iter:
            rank = torch.distributed.get_rank()
            print_rank_0(
                "WARNING: on rank {} found iteration {} in the "
                "metadata while max iteration across the ranks "
                "is {}, replacing it with max iteration.".format(rank, iteration, max_iter),
                flush=True,
            )
    else:
        # When loading a checkpoint outside of training (for example,
        # when editing it), we might not have torch distributed
        # initialized, in this case, just assume we have the latest
        max_iter = iteration
    return max_iter, release


def _extract_megatron_lm_args_from_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Extract and convert legacy Megatron-LM args from checkpoint state_dict to Megatron-Bridge config format.

    Args:
        state_dict: The loaded checkpoint state dictionary.

    Returns:
        A dictionary in Megatron-Bridge config format with the essential fields.

    Raises:
        RuntimeError: If args are not found in the state_dict.
    """
    if "args" not in state_dict:
        raise RuntimeError("Legacy checkpoint missing 'args' field in state_dict")

    args = state_dict["args"]

    # Convert args to minimal config container dict format
    config = {
        "model": {
            "tensor_model_parallel_size": getattr(args, "tensor_model_parallel_size", 1),
            "pipeline_model_parallel_size": getattr(args, "pipeline_model_parallel_size", 1),
            "encoder_tensor_model_parallel_size": getattr(args, "encoder_tensor_model_parallel_size", 0),
            "encoder_pipeline_model_parallel_size": getattr(args, "encoder_pipeline_model_parallel_size", 0),
        },
        "checkpoint": {
            "save_optim": not getattr(args, "no_save_optim", False),  # Invert no_save_optim
            "save_rng": not getattr(args, "no_save_rng", False),  # Invert no_save_rng
            "fully_parallel_save": getattr(args, "ckpt_fully_parallel_save", False),
        },
        "rng": {
            "data_parallel_random_init": getattr(args, "data_parallel_random_init", False),
        },
    }

    for name in (
        "expert_tensor_parallel_size",
        "tensor_parallel_num_weight_shards",
        "expert_tensor_parallel_num_weight_shards",
        "gtp_weight_remat_size",
        "expert_gtp_weight_remat_size",
    ):
        value = getattr(args, name, None)
        if isinstance(value, int):
            config["model"][name] = value

    return config


# ============================================================================
# Async checkpoint utilities
# ============================================================================


def schedule_async_save(global_state: GlobalState, async_request: NVRxAsyncRequest) -> None:
    """Schedule the async save request.

    Args:
        global_state: The global training state containing the async calls queue.
        async_request: the async save request.
    """
    async_queue = global_state.async_calls_queue
    if async_queue is not None:
        async_queue.schedule_async_request(async_request)


def maybe_finalize_async_save(
    global_state: GlobalState, ckpt_cfg: CheckpointConfig, blocking: bool = False, terminate: bool = False
) -> None:
    """Finalizes active async save calls.

    Args:
        global_state: The global training state containing the async calls queue.
        ckpt_cfg (CheckpointConfig): The checkpoint configuration.
        blocking (bool, optional): if True, will wait until all active requests
            are done. Otherwise, finalizes only the async request that already
            finished. Defaults to False.
        terminate (bool, optional): if True, the asynchronous queue will
                be closed as the last action of this function.
    """
    if not ckpt_cfg.async_save:
        return

    async_queue = global_state.async_calls_queue

    if blocking and not is_empty_async_queue(global_state):
        print_rank_0("Unfinalized async checkpoint saves. Finalizing them synchronously now.")

    if async_queue is not None:
        async_queue.maybe_finalize_async_calls(blocking)

    if terminate and async_queue is not None:
        async_queue.close()


def is_empty_async_queue(global_state: GlobalState) -> bool:
    """Check if async calls queue is empty. This result is consistent across ranks.

    Args:
        global_state: The global training state containing the async calls queue.

    Returns:
        bool: True if there is no in-flight async checkpoint work.
    """
    async_queue = global_state.async_calls_queue
    if async_queue is not None and async_queue.get_num_unfinalized_calls() > 0:
        return False
    return True


def get_save_and_finalize_callbacks(writer, save_state_dict_ret) -> NVRxAsyncRequest:
    """Creates an async save request for fsdp_dtensor & torch_dcp with a finalize function."""
    save_fn, preload_fn, save_args = writer.get_save_function_and_args()

    def finalize_fn():
        """Finalizes async checkpointing and synchronizes processes."""
        save_state_dict_async_finalize(*save_state_dict_ret)

    return NVRxAsyncRequest(save_fn, save_args, [finalize_fn], async_fn_kwargs={}, preload_fn=preload_fn)


def _checkpoint_has_gtp_remat(pg_collection: ProcessGroupCollection) -> bool:
    """Check both dense and expert weight-rematerialization axes."""
    for name in ("gtp_remat", "expt_gtp_remat"):
        group = getattr(pg_collection, name, None)
        if group is not None and group.size() > 1:
            return True
    return False


def get_rng_state(
    data_parallel_random_init: bool,
    ckpt_format: str = "torch_dist",
    *,
    pg_collection: ProcessGroupCollection,
    module_name: str | None = None,
) -> ShardedObject | dict:
    """Get the random number generator states for all necessary libraries.

    Collects states from random, numpy, torch, cuda, and the Megatron RNG tracker.
    Optionally gathers states across data parallel ranks.
    Returns format depends on checkpoint format.

    For torch_dist, RNG states are sharded by (PP, TP, DP/CP/GTP). Ordinary data
    parallel peers may also consume different random streams during training.

    Args:
        data_parallel_random_init: Historical parameter name. When True, serializes one RNG state
            per DP/CP rank. This controls checkpoint layout independently of how ranks were seeded.
        ckpt_format: The checkpoint format being used.
        pg_collection: Process group collection for accessing parallel ranks/sizes.
        module_name: Optional module name for MegatronMIMO per-module RNG namespacing.
            When set, the ShardedObject key becomes ``"rng_state.{module_name}"``
            to avoid duplicate shard keys across modules that share the same
            (pp_rank, tp_rank) coordinates from module-local process groups.

    Returns:
        For torch_dist: A ShardedObject containing the RNG states, sharded by
            (PP, TP, DP/CP/GTP), independently of expert parallelism.
        For fsdp_dtensor: A dict mapping (pp_rank, tp_rank) to RNG state lists.
    """
    rng_state = {
        "random_rng_state": random.getstate(),
        "np_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state(),
        "rng_tracker_states": tensor_parallel.get_cuda_rng_tracker().get_states(),
    }

    dp_cp_group = _checkpoint_dp_cp_group(pg_collection)
    rng_state_list = None
    if torch.distributed.is_initialized() and dp_cp_group.size() > 1 and data_parallel_random_init:
        rng_state_list = [None for i in range(dp_cp_group.size())]
        torch.distributed.all_gather_object(rng_state_list, rng_state, group=dp_cp_group)
    else:
        rng_state_list = [rng_state]

    if ckpt_format == "torch_dist":
        pp_rank = pg_collection.pp.rank()
        pp_size = pg_collection.pp.size()
        tp_rank = pg_collection.tp.rank()
        tp_size = pg_collection.tp.size()

        # MegatronMIMO per-module namespacing: use "rng_state.{module_name}" to avoid
        # duplicate ShardedObject keys when different modules have the same
        # (pp_rank, tp_rank) from their module-local process groups.
        key = f"rng_state.{module_name}" if module_name else "rng_state"

        rng_state_list = ShardedObject(
            key,
            rng_state_list,
            (pp_size, tp_size, dp_cp_group.size()),
            (pp_rank, tp_rank, dp_cp_group.rank()),
            replica_id=0,
        )
    elif ckpt_format == "fsdp_dtensor":
        pp_rank = pg_collection.pp.rank()
        tp_rank = pg_collection.tp.rank()
        rng_state_list = {f"({pp_rank}, {tp_rank})": rng_state_list}

    return rng_state_list


def _checkpoint_has_per_dp_rng_states(run_config: dict[str, Any]) -> bool:
    """Return whether a checkpoint stores one RNG state per DP/CP rank."""
    return run_config.get("checkpoint", {}).get("save_rng_state_per_dp_rank", False) or run_config.get("rng", {}).get(
        "data_parallel_random_init", False
    )


def _select_rng_state(
    rng_state_list: list[dict[str, Any]], per_dp_rank: bool, pg_collection: ProcessGroupCollection
) -> dict[str, Any]:
    """Select the RNG state matching the saved checkpoint layout."""
    return rng_state_list[_checkpoint_dp_cp_group(pg_collection).rank() if per_dp_rank else 0]


def _align_rng_state_sharded_metadata(rng_state: ShardedObject, checkpoint_name: str) -> ShardedObject | None:
    """Align RNG load metadata with the layout stored in a torch-dist checkpoint.

    Newer MCore checkpoints shard RNG state across PP, TP, and DP/CP, while
    older checkpoints encode DP as a replica ID. Keep the generated metadata
    when its exact key exists; otherwise adopt a unique stored layout whose
    PP/TP prefix matches this rank. Return ``None`` for new DP/CP ranks or when
    shrinking the DP/CP world. A smaller world cannot request every saved RNG
    shard required by checkpoint access validation; keep fresh RNG in that case.
    """
    checkpoint_path: str | Path
    if MultiStorageClientFeature.is_enabled():
        checkpoint_path = checkpoint_name
        has_metadata = file_exists(join_paths(checkpoint_name, ".metadata"))
    else:
        checkpoint_path = Path(checkpoint_name)
        has_metadata = (checkpoint_path / ".metadata").is_file()
    if not has_metadata:
        return rng_state

    sharded_metadata = TorchDistLoadShardedStrategy().load_sharded_metadata(checkpoint_path)
    return _match_rng_state_metadata(rng_state, sharded_metadata)


def _match_rng_state_metadata(
    rng_state: ShardedObject, sharded_metadata: dict[str, ShardedObject]
) -> ShardedObject | None:
    """Match current or legacy RNG coordinates without substituting another data rank."""
    if rng_state.unique_key in sharded_metadata:
        return rng_state
    dp_rank = rng_state.global_offset[2] if len(rng_state.global_offset) == 3 else rng_state.replica_id
    candidates = [
        metadata
        for metadata in sharded_metadata.values()
        if isinstance(metadata, ShardedObject)
        and metadata.key == rng_state.key
        and metadata.global_offset[:2] == rng_state.global_offset[:2]
        and metadata.replica_id == 0
        and len(metadata.global_offset) in (2, 3)
    ]
    if len(rng_state.global_shape) == 3 and any(
        len(metadata.global_shape) == 3 and metadata.global_shape[2] > rng_state.global_shape[2]
        for metadata in candidates
    ):
        return None
    matches = [
        metadata for metadata in candidates if len(metadata.global_offset) == 2 or metadata.global_offset[2] == dp_rank
    ]
    if len(matches) != 1:
        if candidates and all(
            len(metadata.global_shape) == 3 and dp_rank >= metadata.global_shape[2] for metadata in candidates
        ):
            return None
        return rng_state
    stored = matches[0]
    return replace(
        rng_state,
        global_shape=stored.global_shape,
        global_offset=stored.global_offset,
        replica_id=dp_rank if len(stored.global_offset) == 2 else 0,
    )


class CheckpointType(Enum):
    """Types of checkpoints to save."""

    LOCAL = auto()
    GLOBAL = auto()
    FSDP_DTENSOR = auto()


@dataclass
class CheckpointSaveContext:
    """Context containing all state needed for a checkpoint save operation.

    Attributes:
        state: The GlobalState object containing config, train_state, etc.
        model: List of model modules (MegatronModule instances).
        optimizer: The optimizer instance (may be None for inference checkpoints).
        opt_param_scheduler: The learning rate scheduler instance.
        num_floating_point_operations_so_far: Cumulative FLOPs computed up to this point.
        train_data_iterator: Optional training data iterator to save its state.
        non_persistent_ckpt: If True, saves as a non-persistent (temporary) checkpoint.
    """

    state: GlobalState
    model: list[MegatronModule]
    optimizer: MegatronOptimizer | None
    opt_param_scheduler: Any | None
    num_floating_point_operations_so_far: int

    train_data_iterator: Any | None = None
    non_persistent_ckpt: bool = False
    pg_collection: ProcessGroupCollection | None = None
    module_name: str | None = None


@dataclass
class CheckpointLoadContext:
    """Context containing all state needed for a checkpoint load operation.

    Attributes:
        state: The GlobalState object containing config, train_state, etc.
        model: List of model modules to load state into.
        optimizer: The optimizer instance to load state into.
        opt_param_scheduler: The learning rate scheduler instance.
        strict: Whether to enforce strict loading (see torch.nn.Module.load_state_dict).
        skip_load_to_model_and_opt: If True, only loads metadata but skips loading
            state into model and optimizer modules.
    """

    state: GlobalState
    model: list[MegatronModule]
    optimizer: MegatronOptimizer | None
    opt_param_scheduler: Any | None

    strict: bool = True
    skip_load_to_model_and_opt: bool = False
    pg_collection: ProcessGroupCollection | None = None
    module_name: str | None = None


@runtime_checkable
class CheckpointManager(Protocol):
    """Protocol defining the checkpoint manager interface.

    Implement this protocol to create custom checkpoint save/load behavior.
    The default implementation (DefaultCheckpointManager) delegates to the
    existing functional checkpoint code.
    """

    def __init__(self, checkpoint_config: CheckpointConfig) -> None:
        """Initialize the checkpoint manager.

        Args:
            checkpoint_config: The checkpoint configuration.
        """
        ...

    def save(self, ctx: CheckpointSaveContext, callback_manager: Optional[CallbackManager]) -> None:
        """Save a checkpoint.

        Args:
            ctx: CheckpointSaveContext containing all state needed for save.
        """
        ...

    def load(self, ctx: CheckpointLoadContext) -> tuple[int, int]:
        """Load a checkpoint.

        Args:
            ctx: CheckpointLoadContext containing all state needed for load.

        Returns:
            A tuple of (iteration, num_floating_point_operations_so_far).
            Returns (0, 0) if no checkpoint was loaded.
        """
        ...

    def finalize_async_saves(self, state: GlobalState, blocking: bool = False, terminate: bool = False) -> None:
        """Finalize any pending asynchronous checkpoint saves.

        Args:
            state: The GlobalState object (needed for async_calls_queue access).
            blocking: If True, wait for all pending saves to complete.
            terminate: If True, close the async queue after finalization.
        """
        ...


class DefaultCheckpointManager:
    """Default checkpoint manager that delegates to existing functional code.

    This implementation wraps the default save_checkpoint and load_checkpoint
    functions.

    The manager owns the checkpointing_context dictionary, which is used to
    cache strategies and local checkpoint managers across save/load operations.

    Attributes:
        checkpoint_config: The CheckpointConfig instance.
        _context: Internal context dictionary for caching checkpoint strategies.
    """

    def __init__(self, checkpoint_config: CheckpointConfig) -> None:
        """Initialize the checkpoint manager.

        Args:
            checkpoint_config: The checkpoint configuration.
        """
        self.checkpoint_config = checkpoint_config
        self._context: dict[str, Any] = init_checkpointing_context(checkpoint_config)

    @property
    def checkpointing_context(self) -> dict[str, Any]:
        """The internal checkpointing context dictionary.

        This context is passed to save/load functions and caches:
        - Save/load strategies for distributed checkpointing
        - Local checkpoint manager (for non-persistent local checkpoints)
        - Cached metadata for constant-structure optimization
        """
        return self._context

    def save(self, ctx: CheckpointSaveContext, callback_manager: Optional[CallbackManager]) -> None:
        """Save a checkpoint using the default implementation.

        Delegates to save_checkpoint function.

        Args:
            ctx: CheckpointSaveContext containing all state needed for save.
        """
        save_checkpoint(
            state=ctx.state,
            model=ctx.model,
            optimizer=ctx.optimizer,
            opt_param_scheduler=ctx.opt_param_scheduler,
            num_floating_point_operations_so_far=ctx.num_floating_point_operations_so_far,
            checkpointing_context=self._context,
            non_persistent_ckpt=ctx.non_persistent_ckpt,
            train_data_iterator=ctx.train_data_iterator,
            pg_collection=ctx.pg_collection,
            callback_manager=callback_manager,
            module_name=ctx.module_name,
        )

    def load(self, ctx: CheckpointLoadContext) -> tuple[int, int]:
        """Load a checkpoint using the default implementation.

        Delegates to load_checkpoint function.

        Args:
            ctx: CheckpointLoadContext containing all state needed for load.

        Returns:
            A tuple of (iteration, num_floating_point_operations_so_far).
        """
        return load_checkpoint(
            state=ctx.state,
            model=ctx.model,
            optimizer=ctx.optimizer,
            opt_param_scheduler=ctx.opt_param_scheduler,
            strict=ctx.strict,
            checkpointing_context=self._context,
            skip_load_to_model_and_opt=ctx.skip_load_to_model_and_opt,
            pg_collection=ctx.pg_collection,
            module_name=ctx.module_name,
        )

    def finalize_async_saves(self, state: GlobalState, blocking: bool = False, terminate: bool = False) -> None:
        """Finalize any pending asynchronous checkpoint saves.

        Args:
            state: The GlobalState object (needed for async_calls_queue access).
            blocking: If True, wait for all pending saves to complete.
            terminate: If True, close the async queue after finalization.
        """
        maybe_finalize_async_save(
            global_state=state,
            ckpt_cfg=self.checkpoint_config,
            blocking=blocking,
            terminate=terminate,
        )


def create_checkpoint_manager(checkpoint_config: CheckpointConfig) -> CheckpointManager:
    """Factory function to create a checkpoint manager.

    Creates either the default checkpoint manager or a custom manager
    based on the checkpoint_config.custom_manager_class setting.

    Args:
        checkpoint_config: The checkpoint configuration. If custom_manager_class is set,
            it should be a fully qualified class name (e.g., "mypackage.module.MyManager").

    Returns:
        A CheckpointManager instance.

    Raises:
        ImportError: If the custom manager module cannot be imported.
        AttributeError: If the custom manager class is not found in the module.
        ValueError: If custom_manager_class format is invalid.
        TypeError: If the custom manager does not implement the CheckpointManager protocol.

    Example:
        # Default manager
        config = CheckpointConfig(save="/path/to/checkpoints")
        manager = create_checkpoint_manager(config)

        # Custom manager
        config = CheckpointConfig(
            save="/path/to/checkpoints",
            custom_manager_class="mypackage.checkpoint.MyCheckpointManager",
        )
        manager = create_checkpoint_manager(config)
    """
    if checkpoint_config.custom_manager_class is not None:
        import importlib

        try:
            module_path, class_name = checkpoint_config.custom_manager_class.rsplit(".", 1)
        except ValueError as err:
            raise ValueError(
                f"Invalid custom_manager_class format: '{checkpoint_config.custom_manager_class}'. "
                f"Expected fully qualified class name like 'mypackage.module.ClassName'."
            ) from err

        _validate_target_prefix(
            target=checkpoint_config.custom_manager_class,
            full_key="checkpoint.custom_manager_class",
        )

        try:
            module = importlib.import_module(module_path)
        except ImportError as e:
            raise ImportError(f"Could not import module '{module_path}' for custom checkpoint manager: {e}") from e

        try:
            custom_manager_class = getattr(module, class_name)
        except AttributeError as e:
            raise AttributeError(f"Module '{module_path}' does not have class '{class_name}': {e}") from e

        manager = custom_manager_class(checkpoint_config)

        if not isinstance(manager, CheckpointManager):
            raise TypeError(
                f"Custom checkpoint manager '{checkpoint_config.custom_manager_class}' "
                f"does not implement the CheckpointManager protocol."
            )

        try:
            inspect.signature(manager.save).bind(None, None)
        except (TypeError, ValueError) as err:
            raise TypeError(
                f"Custom checkpoint manager '{checkpoint_config.custom_manager_class}' save method "
                "must accept (ctx, callback_manager)."
            ) from err

        return manager

    return DefaultCheckpointManager(checkpoint_config)


# ============================================================================
# HuggingFace sidecar export helpers (also_save_hf_checkpoint=True)
# ============================================================================


def _resolve_hf_source(cfg: ConfigContainer) -> Optional[str]:
    """Resolve the HuggingFace model identifier / local path used as a template.

    Resolution order (first non-empty wins):
      1. ``cfg.checkpoint.hf_source_path`` — explicit override.
      2. The source recorded on ``cfg.model`` by ``AutoBridge`` (preferred): ``extra_checkpoint_metadata``
         for builder-backed configs, ``hf_model_id`` for providers.
      3. ``cfg.tokenizer.tokenizer_model`` — may be a tokenizer file path; only used as fallback when
         the above are unset (recipes that point this at an HF model id still work).

    Returns ``None`` when no source could be determined.
    """
    if cfg is None:
        return None
    ckpt_cfg = getattr(cfg, "checkpoint", None)
    if ckpt_cfg is not None and getattr(ckpt_cfg, "hf_source_path", None):
        return ckpt_cfg.hf_source_path
    model_cfg = getattr(cfg, "model", None)
    if model_cfg is not None:
        hf_id, _ = get_hf_source_from_model_config(model_cfg)
        if hf_id:
            return hf_id
    tokenizer_cfg = getattr(cfg, "tokenizer", None)
    if tokenizer_cfg is not None and getattr(tokenizer_cfg, "tokenizer_model", None):
        return tokenizer_cfg.tokenizer_model
    return None


_AUTO_BRIDGE_CACHE: dict[tuple, Any] = {}


def _clear_auto_bridge_cache() -> None:
    """Clear cached AutoBridge instances for tests or multi-stage in-process runs."""
    _AUTO_BRIDGE_CACHE.clear()


def _build_auto_bridge_for_save(cfg: ConfigContainer, hf_source: Optional[str] = None):
    """Build (or fetch from cache) an ``AutoBridge`` instance from the resolved HF source path.

    Raises:
        ValueError: When no HF source could be resolved.
    """
    from megatron.bridge.models.conversion.auto_bridge import AutoBridge

    source = hf_source or _resolve_hf_source(cfg)
    if not source:
        raise ValueError(
            "also_save_hf_checkpoint=True requires an HF source to template config/tokenizer files. "
            "Set cfg.checkpoint.hf_source_path, record the source on cfg.model (AutoBridge and recipes "
            "do this), or set cfg.tokenizer.tokenizer_model when it points at an HF model id."
        )
    trust_remote_code = bool(getattr(cfg.checkpoint, "hf_trust_remote_code", False))
    text_only = getattr(cfg.model, "hf_model_text_only", False) is True
    # Initialization and artifact templates may override the original HF source.
    recorded_id, recorded_revision = get_hf_source_from_model_config(cfg.model)
    revision = recorded_revision if str(source) == str(recorded_id) else None
    cache_key = (str(source), bool(trust_remote_code))
    if text_only:
        cache_key += (text_only, revision)
    bridge = _AUTO_BRIDGE_CACHE.get(cache_key)
    if bridge is None:
        kwargs = {"trust_remote_code": trust_remote_code}
        if text_only:
            kwargs.update(text_only=True, revision=revision)
        bridge = AutoBridge.from_hf_pretrained(source, **kwargs)
        _AUTO_BRIDGE_CACHE[cache_key] = bridge
    return bridge


def _hf_weights_dir(iter_dir: str) -> str:
    """Sub-directory under ``iter_*/`` that stores exported HuggingFace weights."""
    return os.path.join(iter_dir, HF_WEIGHTS_SUBDIR)


def _save_hf_weights(
    state: GlobalState,
    model: list[MegatronModule],
    iter_dir: str,
) -> None:
    """Save model weights as a HuggingFace directory under ``iter_dir``.

    All ranks participate in the bridge's streaming export generator (collectives).
    Rank 0 performs streaming safetensors I/O via ``SafeTensorsStateSource.save_generator``.
    When ``hf_distributed_save=True``, writes are spread across ranks synchronously.

    HF weight I/O completes on the main thread for collective safety.  This includes
    PEFT adapter exports, which are small and share the same collective constraints.

    PEFT-aware: when ``cfg.peft is not None`` this delegates to
    :func:`_save_hf_adapter_weights`.
    """
    cfg = state.cfg
    ckpt_cfg = cfg.checkpoint

    if cfg.peft is not None:
        _save_hf_adapter_weights(state, model, iter_dir)
        return

    hf_source = _resolve_hf_source(cfg)
    bridge = _build_auto_bridge_for_save(cfg, hf_source=hf_source)
    model_bridge = bridge._model_bridge
    if not model_bridge.SUPPORTS_HF_PRETRAINED_EXPORT:
        raise NotImplementedError(
            f"{type(model_bridge).__name__} does not support standalone Hugging Face checkpoint export."
        )
    distributed_save = bool(getattr(ckpt_cfg, "hf_distributed_save", False))
    save_every_n_ranks = int(getattr(ckpt_cfg, "hf_save_every_n_ranks", 1))

    is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0

    if rank == 0:
        ensure_directory_exists(iter_dir, check_parent=False)
    if is_distributed:
        torch.distributed.barrier()

    if get_rank_safe() == 0:
        logger.warning(
            "also_save_hf_checkpoint=True performs full-model HuggingFace export synchronously on the "
            "checkpoint save critical path. This can considerably slow down checkpoint saving and is "
            "intended for small models or debugging. For larger models, run a separate background "
            "conversion job that scans for new native Megatron checkpoints."
        )
        logger.info(
            "Saving HuggingFace full model weights to %s (hf_source=%s, distributed_save=%s, "
            "hf_save_every_n_ranks=%s)",
            iter_dir,
            hf_source,
            distributed_save,
            save_every_n_ranks,
        )

    hf_export_t0 = time()
    # Step 1: gather full HF tensors (collectives on the main process)
    raw_generator = bridge.export_hf_weights(
        model,
        cpu=True,
        show_progress=False,
        merge_adapter_weights=True,
    )

    # Step 2 depends on async behaviour
    state_source = getattr(bridge.hf_pretrained, "state", None)
    state_source = getattr(state_source, "source", None)
    if state_source is None or not hasattr(state_source, "save_generator"):
        raise RuntimeError(
            "The HF source does not expose a SafeTensorsStateSource; cannot save weights in 'hf' format."
        )

    if distributed_save:
        # ``save_generator`` already implements per-rank distributed writes; we
        # cannot easily pipeline it into a separate thread because each rank
        # both produces and consumes the generator.  Fall back to a synchronous
        # save while still keeping process-group collectives on the main thread.
        if is_distributed:
            torch.distributed.barrier()
        state_source.save_generator(
            raw_generator,
            iter_dir,
            strict=False,
            distributed_save=True,
            save_every_n_ranks=save_every_n_ranks,
        )
        if rank == 0:
            bridge.hf_pretrained.save_artifacts(iter_dir, original_source_path=hf_source)
        if is_distributed:
            torch.distributed.barrier()
        if get_rank_safe() == 0:
            logger.info(
                "Finished HuggingFace full model weight save (distributed_save) in %.2fs -> %s",
                time() - hf_export_t0,
                iter_dir,
            )
        return

    # Non-distributed save: rank 0 runs streaming safetensors I/O inside ``save_generator`` (which
    # buffers only one shard at a time).  Other ranks drain the streaming export generator so TP/PP/EP
    # collectives complete.  We intentionally do **not** buffer the entire model into CPU RAM nor
    # offload disk writes to a background thread — both would violate collective/threading rules or
    # double peak memory.
    if rank != 0:
        for _ in raw_generator:
            pass
        return

    state_source.save_generator(raw_generator, iter_dir, strict=False)
    bridge.hf_pretrained.save_artifacts(iter_dir, original_source_path=hf_source)
    if get_rank_safe() == 0:
        logger.info(
            "Finished HuggingFace full model weight save (rank0 streaming safetensors) in %.2fs -> %s",
            time() - hf_export_t0,
            iter_dir,
        )


def _save_hf_adapter_weights(
    state: GlobalState,
    model: list[MegatronModule],
    iter_dir: str,
) -> None:
    """Save PEFT adapter weights as a HuggingFace PEFT directory under ``iter_dir``.

    Writes ``adapter_model.safetensors`` and ``adapter_config.json`` so the
    output can be loaded directly with ``peft.PeftModel.from_pretrained``.

    The adapter export is intentionally synchronous.  It may issue collectives,
    and the resulting adapter files are small enough that a separate HF async
    state machine is not worth the resume/finalization complexity.
    """
    cfg = state.cfg

    bridge = _build_auto_bridge_for_save(cfg)
    peft_config = cfg.peft
    base_model_name_or_path = _resolve_hf_source(cfg)
    if not base_model_name_or_path:
        base_model_name_or_path = str(
            getattr(bridge.hf_pretrained, "model_name_or_path", "")
            or getattr(bridge.hf_pretrained, "name_or_path", "")
        )

    is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0

    if is_distributed:
        torch.distributed.barrier()

    if get_rank_safe() == 0:
        logger.info(
            "Starting HuggingFace PEFT adapter export to %s (rank=%s)",
            iter_dir,
            rank,
        )

    bridge.save_hf_adapter(
        model,
        iter_dir,
        peft_config=peft_config,
        base_model_name_or_path=base_model_name_or_path,
        show_progress=False,
    )
    if get_rank_safe() == 0:
        logger.info("Finished HuggingFace PEFT adapter save -> %s", iter_dir)

    if is_distributed:
        torch.distributed.barrier()


def save_checkpoint(
    state: GlobalState,
    model: list[MegatronModule],
    optimizer: Optional[MegatronOptimizer],
    opt_param_scheduler: Optional[Any],
    num_floating_point_operations_so_far: int,
    checkpointing_context: Optional[dict[str, Any]] = None,
    pipeline_rank: Optional[int] = None,
    tensor_rank: Optional[int] = None,
    non_persistent_ckpt: bool = False,
    train_data_iterator: Optional[Any] = None,
    preprocess_common_state_dict_fn: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None,
    prebuilt_state_dict: Optional[dict[str, Any]] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
    callback_manager: Optional[CallbackManager] = None,
    module_name: str | None = None,
) -> None:
    """Save a model checkpoint.

    Handles saving the model state, optimizer state, scheduler state, RNG state,
    and other metadata based on the configuration and checkpoint type (global or local).
    Supports synchronous and asynchronous saving.

    Args:
        state: The GlobalState object.
        model: The model module(s) to save.
        optimizer: The optimizer instance.
        opt_param_scheduler: The optimizer parameter scheduler instance.
        num_floating_point_operations_so_far: Total FLOPs computed so far.
        checkpointing_context: Dictionary to store context across saves (e.g., strategies).
        pipeline_rank: Pipeline parallel rank (defaults to current rank).
        tensor_rank: Tensor parallel rank (defaults to current rank).
        non_persistent_ckpt: If True, saves as a non-persistent checkpoint.
        train_data_iterator: The training data iterator (for saving state if supported).
        preprocess_common_state_dict_fn: Optional function to preprocess the common state dict
                                         before consistency checks in distributed checkpointing.
        prebuilt_state_dict: Optional pre-built state dict. When provided, skips state dict
                            generation and uses this directly. Used for low-memory save mode
                            where factories are expanded and model deleted before save.
        pg_collection: Optional ProcessGroupCollection. When provided, uses this instead of
                      extracting from model. Required when model is empty (e.g., low-memory save).
        module_name: Optional MegatronMIMO module name for per-module RNG state namespacing.
                    When set, RNG ShardedObject keys are namespaced to avoid collisions
                    across modules with identical (pp_rank, tp_rank) coordinates.
    """

    train_state = state.train_state
    start_ckpt = time()
    cfg = state.cfg
    ckpt_cfg = cfg.checkpoint

    if ckpt_cfg.async_save and not is_empty_async_queue(state):
        print_rank_0(
            "WARNING: Starting a checkpoint save before previous has finished. "
            "Consider increasing the checkpoint interval."
        )

    # Monitor for the checkpointing timeout (no-op if FT is not enabled)
    fault_tolerance.on_checkpointing_start(state)

    # Only rank zero of the data parallel writes to the disk.
    model = unwrap_model(model)

    # Determine checkpoint type and save directory
    save_dir = ckpt_cfg.save
    is_global_non_persistent_ckpt = non_persistent_ckpt and ckpt_cfg.non_persistent_ckpt_type == "global"
    checkpoint_step = train_state.step
    global_non_persistent_keep_count = 0
    if is_global_non_persistent_ckpt:
        # Global non-persistent saves must leave a durable resume point, even when retention is configured as zero.
        global_non_persistent_keep_count = 2 if ckpt_cfg.most_recent_k < 0 else max(1, ckpt_cfg.most_recent_k)
    if non_persistent_ckpt and ckpt_cfg.non_persistent_ckpt_type == "local":
        ckpt_type = CheckpointType.LOCAL
        save_dir = checkpointing_context["local_checkpoint_manager"].local_ckpt_dir
    elif is_global_non_persistent_ckpt:
        ckpt_type = CheckpointType.GLOBAL
        save_dir = (
            ckpt_cfg.non_persistent_global_ckpt_dir
            if ckpt_cfg.non_persistent_global_ckpt_dir
            else os.path.join(save_dir, _NON_PERSISTENT_CKPT_SUBDIR)
        )
    elif non_persistent_ckpt:
        # Invalid non_persistent_ckpt_type value
        raise ValueError(
            f"Invalid non_persistent_ckpt_type: {ckpt_cfg.non_persistent_ckpt_type}. Must be 'local' or 'global'."
        )
    else:
        # Regular persistent checkpoint - always GLOBAL
        ckpt_type = CheckpointType.GLOBAL

    ckpt_format = ckpt_cfg.ckpt_format if ckpt_type == CheckpointType.GLOBAL else "torch"  # torch for local
    print_rank_0(f"saving checkpoint at iteration {train_state.step:7d} to {save_dir} in {ckpt_format} format")

    # Collect rng state across data parallel ranks.
    if pg_collection is None:
        pg_collection = get_pg_collection(model)
    rng_state = None
    if ckpt_cfg.save_rng:
        rng_state = get_rng_state(
            data_parallel_random_init=(cfg.rng.data_parallel_random_init or cfg.checkpoint.save_rng_state_per_dp_rank),
            ckpt_format=ckpt_cfg.ckpt_format,
            pg_collection=pg_collection,
            module_name=module_name,
        )

    # Collect rerun state across all ranks
    rerun_state_machine = get_rerun_state_machine()
    rerun_state = rerun_state_machine.state_dict(
        data_iterator=train_data_iterator,
        ckpt_format=ckpt_cfg.ckpt_format,
    )

    # Checkpoint name.
    checkpoint_name = get_checkpoint_name(save_dir, train_state.step, release=False)

    # Save LayerWiseDistributedOptimizer state - only for 'torch' (local) checkpoints.
    # For torch_dist/fsdp_dtensor formats, optimizer state is already included in the
    # distributed checkpoint via optimizer.sharded_state_dict(), so writing separate
    # per-rank files is unnecessary and the files would never be loaded on resume.
    if isinstance(optimizer, LayerWiseDistributedOptimizer) and ckpt_format == "torch":
        dp_rank = get_data_distribution_group(pg_collection, cfg.model).rank()
        optim_checkpoint_name = os.path.join(save_dir, f"layer_wise_optimizer_{dp_rank}.pt")
        ensure_directory_exists(optim_checkpoint_name)
        if not optimizer.is_stub_optimizer:
            optimizer.save_state_dict_to_file(optim_checkpoint_name)

    async_save_request = None
    if ckpt_cfg.async_save:
        if ckpt_type == CheckpointType.GLOBAL and ckpt_cfg.ckpt_format not in ["torch_dist", "fsdp_dtensor"]:
            raise NotImplementedError(
                f"Async checkpoint save not implemented for {ckpt_cfg.ckpt_format} distributed checkpoint format"
            )

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    # Collect cfg, model, RNG.
    use_distributed_optimizer = _uses_distributed_optimizer(cfg.optimizer, optimizer)
    sharded_sd_metadata = _build_sharded_state_dict_metadata(use_distributed_optimizer, ckpt_cfg)
    sharded_sd_metadata["dp_cp_group"] = _checkpoint_dp_cp_group(pg_collection)
    if use_distributed_optimizer:
        print_rank_0(
            f"Storing distributed optimizer sharded state of type {sharded_sd_metadata['distrib_optim_sharding_type']}"
        )

    if prebuilt_state_dict is not None:
        # Use pre-built state dict (low-memory save mode)
        # Factories should already be expanded and model can be deleted by caller
        state_dict = prebuilt_state_dict
        print_rank_0("Using pre-built state dict (low-memory save mode)")
    else:
        state_dict = generate_state_dict(
            ckpt_cfg,
            model,
            optimizer,
            opt_param_scheduler,
            rng_state,
            iteration=train_state.step,
            optim_sd_kwargs=dict(metadata=sharded_sd_metadata),
            model_sd_kwargs=dict(metadata=sharded_sd_metadata),
            rerun_state=rerun_state,
            pg_collection=pg_collection,
        )

    # De-interleave GLU weights/biases if model has interleaved weights in memory.
    # Checkpoints are always saved in contiguous format.
    routed_interleave_size, shared_interleave_size = _get_model_glu_interleave_sizes(model, cfg)
    if routed_interleave_size is not None:
        print_rank_0(
            "[GLU Interleaving] De-interleaving routed/dense GLU weights on save: "
            f"model has interleaved weights (size={routed_interleave_size}), "
            "converting to contiguous format for checkpoint"
        )
    if shared_interleave_size is not None:
        print_rank_0(
            "[GLU Interleaving] De-interleaving shared expert GLU weights on save: "
            f"model has interleaved weights (size={shared_interleave_size}), "
            "converting to contiguous format for checkpoint"
        )
    if routed_interleave_size is not None or shared_interleave_size is not None:
        use_megatron_fsdp = cfg.ddp is not None and cfg.ddp.use_megatron_fsdp
        model_keys = (
            ["model"]
            if "model" in state_dict
            else sorted(key for key in state_dict if key.startswith("model") and key.removeprefix("model").isdigit())
        )
        for model_key in model_keys:
            state_dict[model_key] = _process_state_dict_for_model_glu_interleaving(
                state_dict[model_key],
                routed_interleave_size,
                shared_interleave_size,
                interleave=False,
                use_megatron_fsdp=use_megatron_fsdp,
            )

    # Apply PEFT filtering to preserve the existing adapter-only Megatron
    # checkpoint behavior.  ``also_save_hf_checkpoint=True`` only adds the
    # extra HF artifact under ``iter_*/hf/``.
    if cfg.peft is not None:
        state_dict = apply_peft_adapter_filter_to_state_dict(state_dict, cfg.peft)

    # ``also_save_hf_checkpoint=True`` is an extra export:
    # keep the native Megatron checkpoint behavior at ``iter_*/`` and write HF
    # artifacts under ``iter_*/hf/`` after the Megatron state is scheduled.
    is_hf_save = ckpt_type == CheckpointType.GLOBAL and ckpt_cfg.also_save_hf_checkpoint and bool(model)
    pending_hf_save_dir = _hf_weights_dir(checkpoint_name) if is_hf_save else None
    dist_save_target = checkpoint_name

    if ckpt_type == CheckpointType.GLOBAL:
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            # TODO Handle non-empty directories (e.g., after a crash during saving).
            ensure_directory_exists(checkpoint_name, check_parent=False)

        if ckpt_cfg.ckpt_format == "fsdp_dtensor":
            if not model:
                raise ValueError(
                    "FSDP DTensor format requires a model, but model list is empty. "
                    "This can happen with low_memory_save=True. Use ckpt_format='torch_dist' instead."
                )

            # FSDP DTensor checkpoint save path using PyTorch Distributed Checkpointing
            if ckpt_cfg.async_save and HAVE_NVRX:
                state_dict = preprocess_fsdp_dtensor_state_dict(cfg, state_dict, model[0])
                planner = torch.distributed.checkpoint.DefaultSavePlanner()
                coordinator_rank = 0
                fs_storage_writer = FileSystemWriterAsync(
                    checkpoint_name,
                    thread_count=ckpt_cfg.dist_ckpt_workers,
                    use_msc=MultiStorageClientFeature.is_enabled(),
                )

                save_state_dict_ret = save_state_dict_async_plan(
                    state_dict,
                    fs_storage_writer,
                    None,
                    coordinator_rank,
                    planner=planner,
                    enable_cache=ckpt_cfg.ckpt_assume_constant_structure,
                )
                async_save_request = get_save_and_finalize_callbacks(fs_storage_writer, save_state_dict_ret)
            else:
                save_fsdp_dtensor_checkpoint(
                    checkpoint_name,
                    state_dict,
                    cfg=cfg,
                    model=model[0],
                    barrier=False,
                )
        else:
            # torch_dist and other formats using MCore distributed checkpointing
            if checkpointing_context is not None and "save_strategy" in checkpointing_context:
                save_strategy = checkpointing_context["save_strategy"]
                # Already saved once before - don't need to rerun sharding validation
                validate_sharding_integrity = not ckpt_cfg.ckpt_assume_constant_structure
            else:
                validate_sharding_integrity = True
                if ckpt_cfg.ckpt_format == "torch_dist":
                    save_strategy = TorchDistSaveShardedStrategy(
                        "torch_dist",
                        1,
                        thread_count=ckpt_cfg.storage_writers_per_rank,
                    )
                else:
                    save_strategy = TorchDistSaveShardedStrategy()
                if ckpt_cfg.ckpt_assume_constant_structure and ckpt_cfg.ckpt_format == "torch_dist":
                    save_strategy.use_cached_ckpt_structure = ckpt_cfg.ckpt_assume_constant_structure
                    if checkpointing_context is not None and "load_strategy" in checkpointing_context:
                        cached_global_metadata = getattr(
                            checkpointing_context["load_strategy"], "cached_global_metadata", None
                        )
                        if cached_global_metadata is not None:
                            logger.debug("Plugging in the read metadata from the load strategy...")
                            save_strategy.cached_global_metadata = cached_global_metadata
                        else:
                            logger.debug("Failed to plug in the read metadata from the load strategy...")

                if ckpt_cfg.fully_parallel_save:
                    validation_kwargs = (
                        {"validate_access_integrity": ckpt_cfg.ckpt_load_validate_sharding_integrity}
                        if _FULLY_PARALLEL_SAVE_HAS_VALIDATION_POLICY
                        else {}
                    )
                    save_strategy = FullyParallelSaveStrategyWrapper(
                        save_strategy,
                        _checkpoint_dp_cp_group(pg_collection),
                        ckpt_cfg.ckpt_assume_constant_structure,
                        **validation_kwargs,
                    )
            if _FULLY_PARALLEL_SAVE_HAS_VALIDATION_POLICY and not ckpt_cfg.ckpt_load_validate_sharding_integrity:
                validate_sharding_integrity = False
            # MegatronMIMO + torch_dist can hit known access-pattern validation failures
            # for nested DDP language model tensors in PP>1 runs when
            # fully_parallel_save is disabled. Keep validation enabled otherwise.
            is_megatron_mimo = len(model) == 1 and hasattr(model[0], "mimo_config")
            if is_megatron_mimo and ckpt_cfg.ckpt_format == "torch_dist" and not ckpt_cfg.fully_parallel_save:
                validate_sharding_integrity = False
            # Store save strategy for future checkpoint saves
            if checkpointing_context is not None:
                checkpointing_context["save_strategy"] = save_strategy
            end_ckpt = time()
            logger.debug(f"rank: {rank}, takes {end_ckpt - start_ckpt} to prepare state dict for ckpt ")
            async_save_request = dist_checkpointing.save(
                state_dict,
                dist_save_target,
                save_strategy,
                async_sharded_save=ckpt_cfg.async_save,
                validate_access_integrity=validate_sharding_integrity,
                preprocess_common_before_consistancy_check=preprocess_common_state_dict_fn,
                content_metadata=_clean_metadata_for_serialization(sharded_sd_metadata),
                verify_integrity=ckpt_cfg.verify_integrity,
            )
            # [ModelOpt]: save sharded modelopt_state (skip if model is empty, e.g., low-memory save mode).
            # We always anchor modelopt_state at the iteration directory (``checkpoint_name``) so
            # that ``has_modelopt_state`` / ``load_modelopt_state`` can discover it via the
            # standard ``<iter>/modelopt_state/`` path regardless of HF sidecar export.
            if model:
                # cfg.dist can be None during checkpoint conversion (save_megatron_model)
                if not (cfg.dist and cfg.dist.use_decentralized_pg):
                    save_sharded_modelopt_state(model, checkpoint_name, (ckpt_cfg.ckpt_format, 1))
            if pending_hf_save_dir is not None and not ckpt_cfg.async_save:
                _save_hf_weights(state, model, pending_hf_save_dir)
                pending_hf_save_dir = None
    else:
        # [ModelOpt]: Inject modelopt_state into state_dict (skip if model is empty)
        if ckpt_type == CheckpointType.LOCAL:
            print_rank_0("WARNING: Local checkpointing does not support nvidia_modelopt.")
        elif model:  # GLOBAL checkpoint type, only if model is available
            save_modelopt_state(model, state_dict)

        if ckpt_type == CheckpointType.LOCAL:
            try:
                from megatron.core.dist_checkpointing.tensor_aware_state_dict import MCoreTensorAwareStateDict
            except ModuleNotFoundError:
                raise RuntimeError(
                    "The 'nvidia_resiliency_ext' module is required for local "
                    "checkpointing but was not found. Please ensure it is installed."
                )
            # Embed TrainState so consumed_train_samples and other counters
            # survive a local-checkpoint resume.  Goes into the ``common``
            # part of MCoreTensorAwareStateDict (replicated, atomic).
            state_dict["train_state_metadata"] = train_state.state_dict()

            algo = ckpt_cfg.non_persistent_local_ckpt_algo
            cached_metadata = None
            if ckpt_cfg.ckpt_assume_constant_structure and "local_checkpoint_cache" in checkpointing_context:
                cached_metadata = checkpointing_context["local_checkpoint_cache"]
            state_dict_for_save, cacheable_metadata = MCoreTensorAwareStateDict.from_state_dict(
                state_dict,
                algo=algo,
                cached_metadata=cached_metadata,
                parallelization_group=_checkpoint_dp_cp_group(pg_collection),
            )
            async_save_request = checkpointing_context["local_checkpoint_manager"].save(
                state_dict_for_save, train_state.step, is_async=bool(ckpt_cfg.async_save)
            )
            checkpointing_context["local_checkpoint_cache"] = cacheable_metadata

    # Save dataloader state if the dataloader supports it (currently only Megatron Energon).
    # Default the destination to an `energon` subdir of the checkpoint dir so a resumed run
    # reproduces the data stream without extra config; an explicit dataset.dataloader_save overrides.
    dataloader_save_path = getattr(cfg.dataset, "dataloader_save", None)
    if (
        dataloader_save_path is None
        and ckpt_cfg.save
        and hasattr(getattr(train_data_iterator, "iterable", None), "save_state")
    ):
        dataloader_save_path = os.path.join(ckpt_cfg.save, DATALOADER_STATE_SUBDIR)
    maybe_save_dataloader_state(
        model,
        train_data_iterator,
        train_state.step,
        dataloader_save_path,
        pg_collection=pg_collection,
        data_parallel_group=(
            get_data_distribution_group(pg_collection, cfg.model)
            if train_data_iterator is not None and dataloader_save_path
            else None
        ),
    )

    start_misc = time()
    if ckpt_type != CheckpointType.LOCAL:
        if not ckpt_cfg.async_save:
            assert async_save_request is None
            # Wait so everyone is done (necessary)
            if torch.distributed.is_initialized():
                torch.distributed.barrier()

    # And update the latest train state
    if get_rank_safe() == 0:
        train_state_local_filename = get_checkpoint_train_state_filename(checkpoint_name)
        train_state_global_filename = get_checkpoint_train_state_filename(save_dir, prefix=TRACKER_PREFIX)
        config_filename = get_checkpoint_run_config_filename(checkpoint_name)
        tracker_filename = get_checkpoint_tracker_filename(save_dir)

        step = train_state.step
        if ckpt_type == CheckpointType.LOCAL:

            def train_state_finalize_fn():
                print_rank_0(f"  successfully saved local checkpoint from iteration {step:7d}")
                if cfg.logger.log_progress and ckpt_cfg.async_save:
                    append_to_progress_log(
                        ckpt_cfg.save, f"Saved async local checkpoint\tIteration: {step}", barrier=False
                    )

        else:
            train_state_dict = train_state.state_dict()

            def train_state_finalize_fn() -> None:
                previous_step = 0
                if (
                    ckpt_cfg.save_retain_interval is not None
                    and not is_global_non_persistent_ckpt
                    and file_exists(tracker_filename)
                ):
                    if MultiStorageClientFeature.is_enabled():
                        msc = MultiStorageClientFeature.import_package()
                        open_file = msc.open
                    else:
                        open_file = open
                    with open_file(tracker_filename, "r") as f:
                        previous_metadata = f.read().strip()
                        if previous_metadata != "release":
                            previous_step = int(previous_metadata)

                train_state_dict["floating_point_operations_so_far"] = torch.tensor(
                    num_floating_point_operations_so_far, dtype=torch.float64
                )
                if MultiStorageClientFeature.is_enabled():
                    msc = MultiStorageClientFeature.import_package()
                    msc.torch.save(train_state_dict, train_state_local_filename)
                else:
                    torch.save(train_state_dict, train_state_local_filename)

                cfg.to_yaml(config_filename)

                # Save tokenizer files for self-contained checkpoints (if enabled)
                if ckpt_cfg.save_tokenizer_assets:
                    tokenizer_instance = getattr(cfg.dataset, "tokenizer", None) if cfg.dataset else None
                    if tokenizer_instance is not None:
                        save_tokenizer_assets(tokenizer_instance, cfg.tokenizer, checkpoint_name)

                if MultiStorageClientFeature.is_enabled():
                    msc = MultiStorageClientFeature.import_package()
                    msc.torch.save(train_state_dict, train_state_global_filename)
                    # Write Megatron-LM tracker file for compatibility
                    with msc.open(tracker_filename, "w") as f:
                        f.write(str(step))
                else:
                    shutil.copy(train_state_local_filename, train_state_global_filename)
                    # Write Megatron-LM tracker file for compatibility
                    with open(tracker_filename, "w") as f:
                        f.write(str(step))

                if (
                    ckpt_cfg.save_retain_interval is not None
                    and not is_global_non_persistent_ckpt
                    and previous_step > 0
                    and previous_step != step
                    and previous_step % ckpt_cfg.save_retain_interval != 0
                ):
                    previous_checkpoint = get_checkpoint_name(save_dir, previous_step)
                    if os.path.islink(previous_checkpoint):
                        print_rank_0(
                            f"  skipping deleting checkpoint from iteration {previous_step:7d} "
                            f"at {ckpt_cfg.save} since it is a symbolic link"
                        )
                    else:

                        def remove_previous_checkpoint() -> None:
                            with _CHECKPOINT_CLEANUP_LOCK:
                                if MultiStorageClientFeature.is_enabled():
                                    msc = MultiStorageClientFeature.import_package()
                                    if msc.os.path.exists(previous_checkpoint):
                                        msc.delete(previous_checkpoint, recursive=True)
                                elif os.path.isdir(previous_checkpoint):
                                    shutil.rmtree(previous_checkpoint)

                        if ckpt_cfg.async_save:
                            threading.Thread(target=remove_previous_checkpoint).start()
                        else:
                            remove_previous_checkpoint()

                tp_rank = (tensor_rank if tensor_rank is not None else pg_collection.tp.rank()) + 1
                tp_world_size = pg_collection.tp.size()
                pp_rank = (pipeline_rank if pipeline_rank is not None else pg_collection.pp.rank()) + 1
                pp_world_size = pg_collection.pp.size()
                print_rank_0(
                    f"  successfully saved checkpoint from iteration {train_state_dict['step'].item():7d} "
                    f"to {ckpt_cfg.save} [ t {tp_rank}/{tp_world_size}, p {pp_rank}/{pp_world_size} ]"
                )

                if cfg.logger.log_progress and ckpt_cfg.async_save:
                    append_to_progress_log(
                        ckpt_cfg.save,
                        f"Saved async checkpoint\tIteration: {train_state_dict['step'].item()}",
                        barrier=False,
                    )

        if ckpt_cfg.async_save:
            assert async_save_request is not None
            async_save_request.add_finalize_fn(train_state_finalize_fn)
        else:
            train_state_finalize_fn()

    # Ensure all ranks see a fully written checkpoint (e.g., run_config.yaml) before W&B scans.
    def _post_save_global_barrier() -> None:
        if torch.distributed.is_initialized():
            torch.distributed.barrier()

    if ckpt_cfg.async_save:
        assert async_save_request is not None
        async_save_request.add_finalize_fn(_post_save_global_barrier)
    else:
        _post_save_global_barrier()

    # Additional callback for wandb/mlflow (last rank, global checkpoints only)
    if ckpt_type != CheckpointType.LOCAL and (not torch.distributed.is_initialized() or is_last_rank()):

        def wandb_finalize_fn() -> None:
            wandb_utils.on_save_checkpoint_success(
                checkpoint_name,
                save_dir,
                checkpoint_step,
                wandb_writer=state.wandb_logger,
            )

        def mlflow_finalize_fn() -> None:
            if not state.cfg.logger.mlflow_log_artifacts:
                return
            mlflow_utils.on_save_checkpoint_success(
                checkpoint_name,
                save_dir,
                checkpoint_step,
                mlflow_logger=state.mlflow_logger,
            )

        def comet_finalize_fn() -> None:
            comet_utils.on_save_checkpoint_success(
                checkpoint_name,
                save_dir,
                checkpoint_step,
                comet_logger=state.comet_logger,
            )

        if ckpt_cfg.async_save:
            assert async_save_request is not None
            async_save_request.add_finalize_fn(wandb_finalize_fn)
            async_save_request.add_finalize_fn(mlflow_finalize_fn)
            async_save_request.add_finalize_fn(comet_finalize_fn)
        else:
            wandb_finalize_fn()
            mlflow_finalize_fn()
            comet_finalize_fn()

    if should_fire(callback_manager, "on_checkpoint_save"):

        def fire_callback():
            callback_manager.fire(
                "on_checkpoint_save",
                CallbackContext(
                    state=state,
                    model=model,
                    user_state=callback_manager.user_state,
                    optimizer=optimizer,
                ),
            )

        if ckpt_cfg.async_save:
            assert async_save_request is not None
            async_save_request.add_finalize_fn(fire_callback)

        else:
            fire_callback()

    # Keep the tracker-selected checkpoint until the async replacement is durable. Only checkpoints at
    # or before this finalized step participate, because later iteration directories may still be incomplete.
    if ckpt_cfg.async_save and is_global_non_persistent_ckpt:

        def cleanup_old_non_persistent_checkpoints_finalize_fn() -> None:
            cleanup_old_non_persistent_checkpoint(
                save_dir,
                leave_ckpt_num=global_non_persistent_keep_count,
                do_async=True,
                max_iteration=checkpoint_step,
            )

        assert async_save_request is not None
        async_save_request.add_finalize_fn(cleanup_old_non_persistent_checkpoints_finalize_fn)

    # Do not remove the tracker-selected checkpoint until its async replacement is durable.
    if (
        ckpt_cfg.async_save
        and ckpt_cfg.most_recent_k > -1
        and ckpt_type != CheckpointType.LOCAL
        and not is_global_non_persistent_ckpt
    ):

        def cleanup_old_checkpoints_finalize_fn() -> None:
            cleanup_old_non_persistent_checkpoint(
                save_dir,
                leave_ckpt_num=ckpt_cfg.most_recent_k,
                do_async=ckpt_cfg.async_save,
                max_iteration=checkpoint_step,
            )

        assert async_save_request is not None
        async_save_request.add_finalize_fn(cleanup_old_checkpoints_finalize_fn)

    if ckpt_cfg.async_save:
        schedule_async_save(state, async_save_request)
        print_rank_0(f"  scheduled an async checkpoint save at iteration {train_state.step:7d} to {save_dir}")
        if pending_hf_save_dir is not None:
            _save_hf_weights(state, model, pending_hf_save_dir)

    end_misc = time()
    logger.debug(f"rank: {rank}, takes {end_misc - start_misc} to finalize ckpt save ")

    fault_tolerance.on_checkpointing_end(global_state=state, is_async_finalization=False)

    if not ckpt_cfg.async_save and is_global_non_persistent_ckpt:
        cleanup_old_non_persistent_checkpoint(
            save_dir,
            leave_ckpt_num=global_non_persistent_keep_count,
            do_async=False,
            max_iteration=checkpoint_step,
        )

    # Keep synchronous cleanup after the fault-tolerance checkpointing section.
    # Skip for LOCAL checkpoints — LocalCheckpointManager manages its own cleanup.
    if (
        not ckpt_cfg.async_save
        and ckpt_cfg.most_recent_k > -1
        and ckpt_type != CheckpointType.LOCAL
        and not is_global_non_persistent_ckpt
    ):
        cleanup_old_non_persistent_checkpoint(save_dir, leave_ckpt_num=ckpt_cfg.most_recent_k, do_async=False)

    # Wait so everyone is done (not necessary)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def cleanup_old_non_persistent_checkpoint(
    save_dir: str,
    leave_ckpt_num: int = 1,
    do_async: bool = False,
    *,
    max_iteration: int | None = None,
) -> None:
    """Clean up old non-persistent checkpoints in a directory.

    Keeps the specified number of latest checkpoints and removes older ones.
    Currently only cleans up directories matching "iter_*".

    Args:
        save_dir: The directory containing non-persistent checkpoints.
        leave_ckpt_num: The number of latest checkpoints to keep.
        do_async: If True, performs cleanup in a background thread.
        max_iteration: If set, ignores newer iteration directories that may still be incomplete.
    """
    if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
        return
    if MultiStorageClientFeature.is_enabled():
        msc = MultiStorageClientFeature.import_package()
        save_dir = msc.Path(save_dir)
    else:
        msc = None
        save_dir = Path(save_dir)

    iter_prefix = "iter_"
    iter_ckpts = save_dir.glob(f"{iter_prefix}*")
    if max_iteration is not None:
        iter_ckpts = (
            ckpt_path for ckpt_path in iter_ckpts if int(ckpt_path.name[len(iter_prefix) :]) <= max_iteration
        )
    sorted_iter_ckpts = sorted(iter_ckpts, key=lambda ckpt_name: int(ckpt_name.name[len(iter_prefix) :]))
    if not sorted_iter_ckpts:
        return
    # `leave_ckpt_num == 0` means keep none: slice with `[:-0]` would be `[:0]` (empty),
    # so nothing would be removed. Guard it explicitly to remove all instead.
    if leave_ckpt_num > 0:
        rm_iter_ckpts = sorted_iter_ckpts[:-leave_ckpt_num]
        keep_iter_ckpts = sorted_iter_ckpts[-leave_ckpt_num:]
    else:
        rm_iter_ckpts = sorted_iter_ckpts
        keep_iter_ckpts = []
    print_rank_0(f"Non-persistent checkpoints scheduled for removal: {rm_iter_ckpts}")
    print_rank_0(f"Non-persistent checkpoints to be kept: {keep_iter_ckpts}")

    def remove_iter_ckpts(_iter_ckpts):
        with _CHECKPOINT_CLEANUP_LOCK:
            for ckpt in _iter_ckpts:
                if ckpt.exists():
                    if msc is not None:
                        msc.delete(str(ckpt), recursive=True)
                    else:
                        shutil.rmtree(ckpt)

    if do_async:
        threading.Thread(target=remove_iter_ckpts, args=(rm_iter_ckpts,)).start()
    else:
        remove_iter_ckpts(rm_iter_ckpts)


def _record_dataloader_state_dir(checkpointing_context: dict[str, Any] | None, base_dir: str | None) -> None:
    """Record where setup() should restore Energon dataloader state from: ``{base_dir}/energon`` or None."""
    if checkpointing_context is not None:
        checkpointing_context["dataloader_state_dir"] = (
            os.path.join(base_dir, DATALOADER_STATE_SUBDIR) if base_dir else None
        )


def maybe_save_dataloader_state(
    model: list[MegatronModule] | MegatronModule,
    train_iterator: Any,
    iteration: int,
    dataloader_save_path: str | None = None,
    *,
    pg_collection: ProcessGroupCollection | None = None,
    data_parallel_group: torch.distributed.ProcessGroup | None = None,
) -> None:
    """Save the dataloader state if the iterator supports it.

    Checks if the train_iterator has a `save_state` method and calls it.

    Args:
        train_iterator: The training data iterator.
        iteration: The current training iteration.
        dataloader_save_path: The path where the dataloader state should be saved.
        data_parallel_group: Group spanning distinct data consumers, including GTP peers.
            Rank-independent iterables write only rank zero; their save_state must not be collective.
    """
    # If no dataloader or saving path is provided, exit early, otherwise, raise an error.
    if train_iterator is None or dataloader_save_path is None or dataloader_save_path == "":
        return

    # If dataloader doesn't support saving state, raise an error.
    if not hasattr(train_iterator.iterable, "save_state"):
        raise RuntimeError(f"Could not find a save_state for the train_iterator of type {type(train_iterator)}")

    # Each DP/GTP rank consumes a distinct stream. Tensor-, pipeline-, and
    # context-parallel peers repeat it, so only the tp/pp/cp leader writes
    # each stream's state, avoiding racing to write the same
    # train_dataloader_dprank{dp}.pt file.
    pg_collection = pg_collection or get_pg_collection(model)
    is_first_rank = (
        (get_pg_rank(pg_collection.pp) == 0)
        and (get_pg_rank(pg_collection.tp) == 0)
        and (get_pg_rank(pg_collection.cp) == 0)
    )
    if not is_first_rank:
        return

    data_parallel_group = (
        data_parallel_group if data_parallel_group is not None else _get_dataloader_process_group(pg_collection)
    )
    dp_rank = get_pg_rank(data_parallel_group)
    print_rank_0(f"saving dataloader checkpoint at iteration {iteration} to {dataloader_save_path}")
    rank_independent = getattr(train_iterator.iterable, "is_save_state_rank_independent", False) is True
    writes_state = dp_rank == 0 or not rank_independent
    train_dataloader_state_dict = train_iterator.iterable.save_state() if writes_state else None
    # Get the base directory for the current iteration
    iter_dir = get_checkpoint_name(dataloader_save_path, iteration)
    # Construct the specific filename within that iteration directory
    data_state_save_path = os.path.join(iter_dir, f"train_dataloader_dprank{dp_rank:03d}.pt")

    torch.distributed.barrier(group=data_parallel_group)

    if dp_rank == 0:
        # Remove only loader shards: the model may share this iteration directory.
        if MultiStorageClientFeature.is_enabled():
            msc = MultiStorageClientFeature.import_package()
            for path in msc.glob(os.path.join(iter_dir, "train_dataloader_dprank*.pt")):
                msc.delete(path)
        elif os.path.isdir(iter_dir):
            for path in Path(iter_dir).glob("train_dataloader_dprank*.pt"):
                path.unlink()
        ensure_directory_exists(data_state_save_path)

    torch.distributed.barrier(group=data_parallel_group)

    if not writes_state:
        return

    dataloader_save_dict = {}
    dataloader_save_dict["dataloader_state_dict"] = train_dataloader_state_dict
    if MultiStorageClientFeature.is_enabled():
        msc = MultiStorageClientFeature.import_package()
        msc.torch.save(dataloader_save_dict, data_state_save_path)
    else:
        torch.save(dataloader_save_dict, data_state_save_path)


def maybe_load_dataloader_state(
    train_iterator: Any,
    iteration: int,
    dataloader_load_path: str | None = None,
    *,
    pg_collection: ProcessGroupCollection,
    data_parallel_group: torch.distributed.ProcessGroup | None = None,
) -> None:
    """Restore the dataloader state written by :func:`maybe_save_dataloader_state`, if present.

    Mirrors the save side: reads ``{dataloader_load_path}/iter_{iteration}/
    train_dataloader_dprank{dp_rank:03d}.pt`` and calls ``restore_state`` on the iterator's iterable
    (currently only Megatron Energon) so a resumed run continues over the same data stream. No-op
    when the path or iterator is missing or the iterable does not support ``restore_state``
    (non-Energon dataloaders).

    Note on per-rank gating, which is **not** symmetric to the save side. Save writes one file per
    DP/GTP data-stream rank, gated to a single model-parallel writer because that state is
    identical across the tensor/pipeline/context ranks of a DP replica. Load, by contrast, restores
    on *every* rank: each tensor/pipeline/context rank pulls from its own data iterator (e.g.
    ``qwen3_vl`` ``get_batch``), so all of them must be rewound to the saved position.

    Restore failure modes distinguish checkpoint generations. If the dataloader state root or the
    selected iteration is absent, that checkpoint predates dataloader-state saving and the
    dataloader starts fresh. If the selected iteration exists while the current rank's state file
    does not, the data-parallel size almost certainly changed since the checkpoint was saved;
    rather than silently resume with a different data order, this raises.

    Restoring is only correct when the task encoder is deterministic per sample (Energon replays the
    samples since the last checkpoint by re-running the pipeline) — see
    :meth:`megatron.bridge.data.energon.base_energon_datamodule.EnergonDataloader.restore_state`.

    Args:
        train_iterator: The training data iterator (built after the model checkpoint load).
        iteration: The iteration the run resumed from (used to locate the state file).
        dataloader_load_path: Base directory the dataloader state was saved under. ``None`` or empty
            disables restore.
        pg_collection: Process groups, used to resolve the per-DP/GTP-rank state file.
    """
    if train_iterator is None or not dataloader_load_path:
        return
    # VPP yields a list of iterators; dataloader-state save/restore handles the single-iterator case.
    if isinstance(train_iterator, list):
        return
    iterable = getattr(train_iterator, "iterable", None)
    if iterable is None or not hasattr(iterable, "restore_state"):
        return

    if MultiStorageClientFeature.is_enabled():
        msc = MultiStorageClientFeature.import_package()
        is_dir = msc.os.path.isdir
        is_file = msc.os.path.isfile
    else:
        msc = None
        is_dir = os.path.isdir
        is_file = os.path.isfile

    if not is_dir(dataloader_load_path):
        # No dataloader state dir at all: the checkpoint predates this feature. Start from scratch.
        print_rank_0(f"no dataloader state under {dataloader_load_path}; dataloader starts from the beginning")
        return

    iter_dir = get_checkpoint_name(dataloader_load_path, iteration)
    if not is_dir(iter_dir):
        # This checkpoint generation predates dataloader-state saving. Start from scratch.
        print_rank_0(f"no dataloader state for iteration {iteration}; dataloader starts from the beginning")
        return

    state_file_pattern = join_paths(iter_dir, "train_dataloader_dprank*.pt")
    saved_dp_size = (
        len(msc.glob(state_file_pattern))
        if msc is not None
        else len(list(Path(iter_dir).glob("train_dataloader_dprank*.pt")))
    )
    data_parallel_group = (
        data_parallel_group if data_parallel_group is not None else _get_dataloader_process_group(pg_collection)
    )
    rank_independent = getattr(iterable, "is_save_state_rank_independent", False) is True
    current_dp_size = 1 if rank_independent else get_pg_size(data_parallel_group)
    if saved_dp_size != current_dp_size:
        raise RuntimeError(
            f"Dataloader state at {iter_dir} was saved for data-parallel size {saved_dp_size}, but the current "
            f"data-parallel size is {current_dp_size}. Resuming would silently change the training data order; "
            "refusing to continue."
        )

    dp_rank = 0 if rank_independent else get_pg_rank(data_parallel_group)
    data_state_load_path = join_paths(iter_dir, f"train_dataloader_dprank{dp_rank:03d}.pt")
    if not is_file(data_state_load_path):
        raise RuntimeError(
            f"Dataloader state directory {dataloader_load_path} exists but {data_state_load_path} is "
            f"missing. The data-parallel size likely changed since the checkpoint was saved (expected "
            f"a per-DP-rank file for dp_rank={dp_rank}). Resuming would silently change the training "
            f"data order; refusing to continue."
        )

    print_rank_0(f"restoring dataloader state at iteration {iteration} from {data_state_load_path}")
    if msc is not None:
        with msc.open(data_state_load_path, "rb") as state_file:
            loaded = energon_torch_load(state_file)
    else:
        loaded = energon_torch_load(data_state_load_path)
    iterable.restore_state(loaded["dataloader_state_dict"])


def _generate_model_state_dict(
    model: list[MegatronModule],
    model_sd_kwargs: Optional[dict[str, Any]] = None,
    ckpt_format: str = "torch_dist",
    *,
    pg_collection: ProcessGroupCollection | None = None,
) -> dict[str, ShardedStateDict]:
    """Generate the model subset of the state dictionary to be saved in a checkpoint.

    Can be added to the full checkpoint state dictionary with dict.update().

    Args:
        model: The model module(s).
        model_sd_kwargs: Metadata for model state dict generation.
        ckpt_format: The checkpoint format being used.

    Returns:
        A dictionary containing the model state to be saved.
    """
    state_dict = {}
    if ckpt_format == "torch_dist" and pg_collection is not None:
        model_sd_kwargs = dict(model_sd_kwargs or {})
        metadata = dict(model_sd_kwargs.get("metadata") or {})
        metadata["dp_cp_group"] = _checkpoint_dp_cp_group(pg_collection)
        model_sd_kwargs["metadata"] = metadata

    if len(model) == 1:
        if ckpt_format == "torch_dist":
            state_dict["model"] = model[0].sharded_state_dict(**(model_sd_kwargs or {}))
        else:  # fsdp_dtensor and other formats
            state_dict["model"] = model[0].state_dict_for_save_checkpoint()
    else:
        for i in range(len(model)):
            if ckpt_format == "torch_dist":
                state_dict["model%d" % i] = model[i].sharded_state_dict(**(model_sd_kwargs or {}))
            else:  # fsdp_dtensor and other formats
                state_dict["model%d" % i] = model[i].state_dict_for_save_checkpoint()

    return state_dict


def generate_state_dict(
    ckpt_cfg: CheckpointConfig,
    model: list[MegatronModule],
    optimizer: Optional[MegatronOptimizer],
    opt_param_scheduler: Optional[Any],
    rng_state: Optional[ShardedObject],
    iteration: Optional[int] = None,
    optim_sd_kwargs: Optional[dict[str, Any]] = None,
    model_sd_kwargs: Optional[dict[str, Any]] = None,
    rerun_state: Optional[dict[str, Any]] = None,
    *,
    pg_collection: ProcessGroupCollection | None = None,
) -> dict[str, Any]:
    """Generate the state dictionary to be saved in a checkpoint.

    Args:
        cfg: The configuration container.
        model: The model module(s).
        optimizer: The optimizer instance.
        opt_param_scheduler: The optimizer parameter scheduler instance.
        rng_state: Collected RNG states as a ShardedObject.
        iteration: The current training iteration.
        optim_sd_kwargs: Additional keyword arguments for optimizer state dict generation.
        model_sd_kwargs: Metadata for model state dict generation.
        rerun_state: State dictionary from the rerun state machine.

    Returns:
        A dictionary containing the complete state to be saved.
    """
    # Arguments, iteration, and model.
    state_dict = {}
    state_dict["checkpoint_version"] = _CHECKPOINT_FORMAT_VERSION
    if iteration is not None:
        state_dict["iteration"] = iteration

    state_dict.update(
        _generate_model_state_dict(model, model_sd_kwargs, ckpt_cfg.ckpt_format, pg_collection=pg_collection)
    )

    # Optimizer stuff. During load, optimizer sharded-state scaffolding is
    # required even if the next checkpoint should not save optimizer state.
    is_loading = bool((optim_sd_kwargs or {}).get("is_loading"))
    include_optimizer_state = ckpt_cfg.save_optim or is_loading
    if include_optimizer_state:
        if optimizer is not None and not getattr(optimizer, "is_stub_optimizer", False):
            with memory_efficient_precision_aware_optimizer_state_checkpointing(
                optimizer,
                enabled=ckpt_cfg.stage_precision_aware_optimizer_state_on_cpu,
            ):
                if ckpt_cfg.ckpt_format == "torch_dist":
                    state_dict["optimizer"] = optimizer.sharded_state_dict(state_dict, **(optim_sd_kwargs or {}))
                elif ckpt_cfg.ckpt_format == "fsdp_dtensor":
                    if optim_sd_kwargs is None:
                        optim_sd_kwargs = {}
                    if "metadata" not in optim_sd_kwargs:
                        optim_sd_kwargs["metadata"] = {}
                    # Use the metadata that was passed in (should include FSDP-specific metadata)
                    state_dict["optimizer"] = optimizer.sharded_state_dict(state_dict, **optim_sd_kwargs)
                else:
                    state_dict["optimizer"] = optimizer.state_dict()
        if opt_param_scheduler is not None:
            state_dict["opt_param_scheduler"] = opt_param_scheduler.state_dict()

    # Rerun state
    if rerun_state is not None:
        state_dict["rerun_state_machine"] = rerun_state

    # RNG states.
    if ckpt_cfg.save_rng or (is_loading and rng_state is not None):
        state_dict["rng_state"] = rng_state

    return state_dict


def preprocess_fsdp_dtensor_state_dict(cfg, raw_state_dict: dict[str, Any], model: MegatronModule) -> dict[str, Any]:
    """Preprocess FSDP DTensor state dict before saving.

    Handles:
    - FP8 extra state
    - SWiGLU weight splitting
    - GDN (Gated DeltaNet) fused projection splitting (in_proj / conv1d)
    - Fused MLA q/kv down-projection splitting (mla_down_proj_fusion)
    - MTP inner-layer renaming (mtp_model_layer -> transformer_layer)
    - Expert parameter reindexing for Expert Parallel
    - Uneven DTensor preprocessing

    Args:
        cfg: Configuration object
        raw_state_dict: The state dict to preprocess
        model: The model instance

    Returns:
        Preprocessed state dict ready for FSDP DTensor checkpoint save
    """
    from megatron.core.utils import get_model_config

    state_dict = raw_state_dict.copy()
    handle_fp8_extra_state_case(state_dict["model"])

    model_config = get_model_config(model)
    # SWiGLU is enabled when activation is SiLU and GLU gating is on
    is_swiglu = (
        getattr(model_config, "gated_linear_unit", False) and getattr(model_config, "activation_func", None) is F.silu
    )

    def apply(handler):
        """Run a state dict handler over the model and, when present, the optimizer state."""
        model_state_dict, optimizer_state_dict = handler(model, state_dict["model"], state_dict.get("optimizer"))
        state_dict["model"] = model_state_dict
        if "optimizer" in state_dict:
            state_dict["optimizer"] = optimizer_state_dict

    if is_swiglu:
        apply(handle_swiglu_in_state_dict)

    # Handle GDN (Gated DeltaNet) fused projections — split in_proj / conv1d
    # into per-component sub-tensors for TP-correct checkpoint resharding.
    # No-op when handle_gdn_in_state_dict is unavailable (older megatron-core)
    # or when the model contains no GDN layers.
    if handle_gdn_in_state_dict is not None:
        apply(handle_gdn_in_state_dict)

    # Split a fused MLA q/kv down-projection (mla_down_proj_fusion) back into the unfused
    # layout used on disk, and un-fold the layernorm it absorbed, so fused and unfused
    # models share one on-disk format. No-op for unfused models.
    if handle_mla_down_proj_in_state_dict is not None:
        apply(handle_mla_down_proj_in_state_dict)

    # Handle expert parameters for Expert Parallel (DeepSeek-v3 style MoE)
    num_experts = getattr(model_config, "num_moe_experts", None)
    if num_experts:
        state_dict["model"] = handle_experts_in_state_dict(state_dict["model"], num_experts)

    # Rename the MTP inner layer to the name used on disk. Runs after the handlers above
    # because they resolve keys against live module paths, which still use the new name.
    if handle_mtp_in_state_dict is not None:
        apply(handle_mtp_in_state_dict)

    preprocess_state_dict_for_uneven_dtensor(state_dict)

    return state_dict


def save_fsdp_dtensor_checkpoint(
    checkpoint_path: str | Path,
    state_dict: dict[str, Any],
    *,
    cfg: Any,
    model: MegatronModule,
    storage_writer: Any | None = None,
    barrier: bool = True,
) -> Any:
    """Preprocess and save an FSDP DTensor checkpoint with PyTorch DCP.

    This exposes the Bridge preprocessing used by the trainer save path for
    external trainers that already own the training loop.

    Args:
        checkpoint_path: Directory to write when ``storage_writer`` is not provided.
        state_dict: Raw FSDP DTensor state dict to save.
        cfg: Configuration object passed through to FSDP DTensor preprocessing.
        model: Model chunk used to infer FSDP DTensor preprocessing rules.
        storage_writer: Optional PyTorch Distributed Checkpoint storage writer.
        barrier: Whether to run a distributed barrier after the save.

    Returns:
        The value returned by ``torch.distributed.checkpoint.save``.
    """
    if not HAVE_MEGATRON_FSDP:
        raise RuntimeError("Megatron FSDP is required but not available for saving FSDP DTensor checkpoints.")

    preprocessed_state_dict = preprocess_fsdp_dtensor_state_dict(cfg, state_dict, model)
    fs_storage_writer = storage_writer
    if fs_storage_writer is None:
        fs_storage_writer = _create_fsdp_dtensor_storage_writer(str(checkpoint_path))

    result = torch.distributed.checkpoint.save(
        state_dict=preprocessed_state_dict,
        storage_writer=fs_storage_writer,
    )
    if barrier and torch.distributed.is_initialized():
        torch.distributed.barrier()
    return result


def _create_fsdp_dtensor_storage_writer(checkpoint_path: str) -> Any:
    if MultiStorageClientFeature.is_enabled():
        from multistorageclient.contrib.torch.filesystem import MultiStorageFileSystemWriter

        return MultiStorageFileSystemWriter(checkpoint_path)
    return torch.distributed.checkpoint.FileSystemWriter(checkpoint_path)


def _load_model_weights_from_checkpoint(
    checkpoint_path: str,
    model: list[MegatronModule],
    fully_parallel_load: bool = False,
    return_state_dict: bool = False,
    dist_ckpt_strictness: Literal[
        "assume_ok_unexpected",
        "log_unexpected",
        "log_all",
        "raise_unexpected",
        "raise_all",
        "return_unexpected",
        "return_all",
        "ignore_all",
    ] = "assume_ok_unexpected",
    strict: bool = True,
) -> Optional[Union[StateDict, tuple[StateDict, set[str], set[str]]]]:
    """Load model weights from a checkpoint.

    MCore distributed checkpoints from both Megatron Bridge and MegatronLM are supported.
    This function duplicates some logic from load_checkpoint() to simplify model
    loading for inference.

    Args:
        checkpoint_path: path to a distributed checkpoint.
        model: The model module(s) to load weights into.
        fully_parallel_load: Apply full load parallelization across DP.
        return_state_dict: Skips loading state dict into model and returns model state dict
            itself. Default False.
        dist_ckpt_strictness: Determine handling of key mismatch during checkpoint load.
        strict: Whether to enforce strict loading (see torch.nn.Module.load_state_dict).
    """

    state_dict = dist_checkpointing.load_common_state_dict(checkpoint_path)
    assert state_dict is not None

    # Also protect callers that construct their own model configuration through
    # build_and_load_model(), bypassing load_megatron_model's early validation.
    run_config_filename = get_checkpoint_run_config_filename(checkpoint_path)
    if file_exists(run_config_filename):
        saved_model_config = read_run_config(run_config_filename)["model"]
    elif "args" in state_dict:
        saved_model_config = _extract_megatron_lm_args_from_state_dict(state_dict)["model"]
    else:
        saved_model_config = None
    requested_topology = _get_checkpoint_weight_topology(get_model_config(model[0]))
    if saved_model_config is not None:
        _validate_checkpoint_weight_topology(
            saved=_get_checkpoint_weight_topology(saved_model_config), requested=requested_topology
        )
    elif requested_topology[1] > 1 or requested_topology[3] > 1:
        raise ValueError(
            "Loading native weights into GTP requires saved model configuration to verify weight topology."
        )

    sharded_sd_metadata = dist_checkpointing.load_content_metadata(preloaded_state_dict=state_dict)
    print_rank_0(f"sharded_state_dict metadata loaded from the checkpoint: {sharded_sd_metadata}")

    # [ModelOpt]: Restore state
    restore_modelopt_state(model, state_dict)

    model = unwrap_model(model)
    pg_collection = get_pg_collection(model)
    checkpoint_data_group = _checkpoint_dp_cp_group(pg_collection)
    sharded_sd_metadata = dict(sharded_sd_metadata or {})
    sharded_sd_metadata["dp_cp_group"] = checkpoint_data_group
    model_sd_kwargs = dict(metadata=sharded_sd_metadata)
    sharded_state_dict = _generate_model_state_dict(model, model_sd_kwargs, pg_collection=pg_collection)

    load_strategy = TorchDistLoadShardedStrategy()
    if fully_parallel_load:
        load_strategy = FullyParallelLoadStrategyWrapper(load_strategy, checkpoint_data_group)
    load_result = dist_checkpointing.load(
        sharded_state_dict, checkpoint_path, load_strategy, strict=dist_ckpt_strictness
    )
    # MCore's return_* strictness modes append missing and unexpected key sets.
    state_dict = load_result[0] if isinstance(load_result, tuple) else load_result
    # we keep weights only for bridge use, remove extra state
    # because they are not needed and could cause unexpected issues.
    delete_extra_state(state_dict)
    if return_state_dict:
        return load_result

    if len(model) == 1:
        _load_model_state_dict(model[0], state_dict["model"], strict)
    else:
        for i in range(len(model)):
            # If there is no corresponding model in the state_dict, it will be ignored.
            # It means that this is an empty stage.
            model_key = "model%d" % i
            if model_key not in state_dict:
                continue
            _load_model_state_dict(model[i], state_dict[model_key], strict)

    # The loaded state dict can own checkpoint staging tensors distinct from
    # the model parameters. Release both state-dict structures before the
    # synchronization below so cached allocations cannot starve NCCL or the
    # conversion collectives that follow.
    del state_dict
    del load_result
    del sharded_state_dict
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def load_checkpoint(
    state: GlobalState,
    model: list[MegatronModule],
    optimizer: Optional[MegatronOptimizer],
    opt_param_scheduler: Optional[Any],
    strict: bool = True,
    checkpointing_context: Optional[dict[str, Any]] = None,
    skip_load_to_model_and_opt: bool = False,
    pg_collection: Optional[ProcessGroupCollection] = None,
    module_name: str | None = None,
) -> tuple[int, int]:
    """Load a model checkpoint.

    Handles loading model state, optimizer state, scheduler state, RNG state,
    and other metadata based on the configuration and checkpoint type.
    Supports loading global distributed and local non-persistent checkpoints.

    Args:
        state: The GlobalState object.
        model: The model module(s) to load state into.
        optimizer: The optimizer instance to load state into.
        opt_param_scheduler: The scheduler instance to load state into.
        strict: Whether to enforce strict loading (see torch.nn.Module.load_state_dict).
        checkpointing_context: Dictionary to store context across loads (e.g., strategies).
        skip_load_to_model_and_opt: If True, only loads metadata (iteration, rng) but
                                      skips loading state into model and optimizer modules.
        pg_collection: Optional ProcessGroupCollection. When provided, uses this instead of
                      extracting from model via get_pg_collection(). Required for MegatronMIMO where
                      model-level PG extraction may not reflect rank-local topology.
        module_name: Optional MegatronMIMO module name for per-module RNG state namespacing.

    Returns:
        A tuple containing:
        - iteration: The training iteration number.
        - num_floating_point_operations_so_far: The total FLOPs computed so far.
    """
    cfg = state.cfg
    load_dir = cfg.checkpoint.load

    # Finetuning directories
    pretrained_dir = cfg.checkpoint.pretrained_checkpoint
    has_resume_checkpoint = (
        checkpoint_exists(load_dir)
        or is_hf_checkpoint_dir(load_dir)
        or _has_global_non_persistent_checkpoint(load_dir, cfg.checkpoint)
    )
    if pretrained_dir is not None and not has_resume_checkpoint:
        print_rank_0(
            f"Checkpoint file not found in load directory {load_dir}. "
            f"Attempting to finetune with checkpoint in {pretrained_dir}"
        )
        load_dir = pretrained_dir
        if not (checkpoint_exists(load_dir) or is_hf_checkpoint_dir(load_dir)):
            raise FileNotFoundError("No checkpoint found in load directory or pretrained directory")
        cfg.checkpoint.finetune = True

    return _load_checkpoint_from_path(
        load_dir,
        state,
        model,
        optimizer,
        opt_param_scheduler,
        strict,
        checkpointing_context,
        skip_load_to_model_and_opt=skip_load_to_model_and_opt,
        pg_collection=pg_collection,
        module_name=module_name,
    )


def _is_swiglu_fc1_checkpoint_key(
    key: str,
    *,
    include_routed_experts: bool = True,
    include_shared_experts: bool = False,
    include_dense: bool = True,
) -> bool:
    """True for selected SwiGLU linear_fc1 weights/biases.

    Dense ``mlp.linear_fc1`` is included only when ``USE_ACT_FUSION_FOR_DENSE=1``.
    Shared experts are enabled separately by ``moe_shared_expert_glu_interleave_size``
    before this helper is called.
    """
    fc1_kind = classify_glu_fc1(key)
    return (
        (fc1_kind == "dense" and include_dense)
        or (fc1_kind == "shared_expert" and include_shared_experts)
        or (fc1_kind == "routed_expert" and include_routed_experts)
    )


def _apply_glu_interleave_to_tensor_data(tensor: torch.Tensor, interleave_size: int, interleave: bool) -> torch.Tensor:
    """Run interleave or de-interleave on fc1 weight or bias (identical dim-0 layout)."""
    if HAVE_TE_FP8_TENSOR_CLASS and isinstance(tensor, FP8_TENSOR_CLASS):
        tensor = tensor.dequantize(dtype=tensor.dtype)
    return (
        _interleave_glu_tensor(tensor, interleave_size)
        if interleave
        else _deinterleave_glu_tensor(tensor, interleave_size)
    )


def _process_state_dict_for_glu_interleaving(
    model_state_dict: dict[str, Any],
    interleave_size: int,
    interleave: bool = True,
    use_megatron_fsdp: bool = False,
    include_routed_experts: bool = True,
    include_shared_experts: bool = False,
    include_dense: bool = True,
) -> dict[str, Any]:
    """Process GLU weights and biases in state dict for interleaving or de-interleaving.

    Args:
        model_state_dict: The state dict to process
        interleave_size: The interleave size to use
        interleave: If True, interleave from contiguous to interleaved (for loading).
                   If False, de-interleave from interleaved to contiguous (for saving).
    """
    if not isinstance(model_state_dict, dict):
        return model_state_dict

    if use_megatron_fsdp:
        # Get global offset information for un-even re-sharding with Megatron-FSDP.
        model_state_dict = preprocess_state_dict_for_uneven_dtensor(model_state_dict)

    processed_state_dict: dict[str, Any] = {}
    num_keys_processed = 0
    operation = "interleaved" if interleave else "de-interleaved"

    # Interleave relevant states. Sort keys for Megatron-FSDP collectives.
    sorted_keys = sorted(model_state_dict.keys())
    for key in sorted_keys:
        # Get model state.
        value = model_state_dict[key]
        if not _is_swiglu_fc1_checkpoint_key(
            key,
            include_routed_experts=include_routed_experts,
            include_shared_experts=include_shared_experts,
            include_dense=include_dense,
        ):
            processed_state_dict[key] = value
            continue

        if use_megatron_fsdp:
            # Un-shard [W,V] and interleave on dim=0.
            unsharded_value = gather_uneven_dtensor_to_full_tensor(value)._local_tensor
            interleaved_value = _apply_glu_interleave_to_tensor_data(
                unsharded_value,
                interleave_size,
                interleave,
            )

            # Re-shard the Megatron-FSDP DTensor.
            value_metadata = value._local_tensor.__create_chunk_list__()[0]
            slices = tuple(slice(o, o + s) for o, s in zip(value_metadata.offsets, value_metadata.sizes))
            resharded_value = DTensor.from_local(
                interleaved_value[slices],
                device_mesh=value.device_mesh,
                placements=value.placements,
                shape=value.shape,
                stride=value.stride(),
            )

            # Install interleaved + resharded weight into the state dictionary.
            processed_state_dict[key] = resharded_value
            num_keys_processed += 1
            continue

        if isinstance(value, ShardedTensorFactory):
            if value.data is None:
                processed_state_dict[key] = value
                continue
            if value.flattened_range is not None:
                raise ValueError(
                    f"{key}: GLU interleaving requires a complete FC1 tensor, not a flattened factory shard"
                )
            # Gated MCore FC1 weights/biases use factories whose build function
            # splits canonical gate/up rows. Convert before the factory runs,
            # preserving its callbacks and the live model parameter.
            new_data = _apply_glu_interleave_to_tensor_data(value.data, interleave_size, interleave)
            processed_state_dict[key] = replace(value, data=new_data)
            num_keys_processed += 1
            continue

        if isinstance(value, ShardedTensor):
            if value.data is None:
                processed_state_dict[key] = value
                continue
            new_data = _apply_glu_interleave_to_tensor_data(value.data, interleave_size, interleave)
            # Interleaving permutes elements; local shape unchanged. Preserve global sharding metadata.
            processed_state_dict[key] = replace(value, data=new_data, local_shape=new_data.shape)
            num_keys_processed += 1
            continue

        if isinstance(value, list) and value and all(isinstance(shard, ShardedTensor) for shard in value):
            if any(shard.data is None for shard in value):
                processed_state_dict[key] = value
                continue
            shard_sizes = [shard.data.shape[0] for shard in value]
            data = torch.cat([shard.data for shard in value], dim=0)
            new_data = _apply_glu_interleave_to_tensor_data(data, interleave_size, interleave)
            processed_state_dict[key] = [
                replace(shard, data=shard_data, local_shape=shard_data.shape)
                for shard, shard_data in zip(value, new_data.split(shard_sizes, dim=0))
            ]
            num_keys_processed += 1
            continue

        if isinstance(value, ShardedObject):
            if not isinstance(value.data, torch.Tensor):
                processed_state_dict[key] = value
                continue
            new_data = _apply_glu_interleave_to_tensor_data(value.data, interleave_size, interleave)
            processed_state_dict[key] = replace(value, data=new_data)
            num_keys_processed += 1
            continue

        if isinstance(value, torch.Tensor):
            processed_state_dict[key] = _apply_glu_interleave_to_tensor_data(value, interleave_size, interleave)
            num_keys_processed += 1
            continue

        processed_state_dict[key] = value

    if num_keys_processed > 0:
        print_rank_0(
            f"[GLU Interleaving] Processed {num_keys_processed} SwiGLU fc1 keys "
            f"(weights and biases): {operation} with interleave_size={interleave_size}"
        )

    return processed_state_dict


def _get_model_glu_config(model: list[MegatronModule], cfg: ConfigContainer) -> Any:
    """Return the configuration that decides this model's runtime GLU FC1 layout."""
    from megatron.core.utils import get_model_config

    model_config = getattr(cfg, "model", None)
    try:
        if len(model) > 0:
            model_config = get_model_config(model[0])
    except Exception:
        pass
    return model_config


def _get_model_glu_interleave_sizes(
    model: list[MegatronModule], cfg: ConfigContainer
) -> tuple[Optional[int], Optional[int]]:
    """Return routed/dense and shared-expert GLU interleave sizes for this model."""
    model_config = _get_model_glu_config(model, cfg)
    routed_interleave_size = get_glu_interleave_size(model_config, "mlp.experts.linear_fc1.weight")
    shared_interleave_size = get_glu_interleave_size(model_config, "mlp.shared_experts.linear_fc1.weight")
    return routed_interleave_size, shared_interleave_size


def _get_glu_optimizer_layout(model_config: Any) -> dict[str, tuple[int | None, int]]:
    """Return the runtime row layout of each GLU FC1 kind as (interleave size, row partitioning).

    Checkpoints store model FC1 weights contiguously, but distributed optimizer state
    (FP32 main weights and moments) keeps the rows in the runtime layout of the run that
    saved it. Routed expert rows are partitioned by expert TP; shared and dense rows by TP.
    """
    model_config = get_transformer_config(model_config)
    tp = getattr(model_config, "tensor_model_parallel_size", None) or 1
    etp = getattr(model_config, "expert_tensor_parallel_size", None) or tp
    # Only grouped experts interleave FC1 rows; SequentialMLP stays contiguous even with the interleave
    # setting present. MCore defaults moe_grouped_gemm to True, so a run config without it used grouped experts.
    routed_size = (
        get_glu_interleave_size(model_config, "mlp.experts.linear_fc1.weight")
        if getattr(model_config, "moe_grouped_gemm", True)
        else None
    )
    return {
        "routed expert": (routed_size, etp),
        "shared expert": (get_glu_interleave_size(model_config, "mlp.shared_experts.linear_fc1.weight"), tp),
        "dense": (get_glu_interleave_size(model_config, "mlp.linear_fc1.weight"), tp),
    }


def _restores_optimizer_state(optimizer: MegatronOptimizer | None, skip_load_to_model_and_opt: bool) -> bool:
    """Return whether the final optimizer load will apply checkpoint state to ``optimizer``."""
    return (
        not skip_load_to_model_and_opt and optimizer is not None and not getattr(optimizer, "is_stub_optimizer", False)
    )


def _validate_glu_optimizer_layout(
    saved_model_config: Mapping[str, Any], model: list[MegatronModule], cfg: ConfigContainer
) -> None:
    """Reject restoring optimizer state whose GLU FC1 rows use a different runtime layout.

    Loading converts model FC1 weights to the current layout, but not the optimizer's FP32
    main weights and moments. Restoring them across a layout change would put them in the
    wrong row order; the next optimizer step would then overwrite the converted weights.

    Args:
        saved_model_config: The ``model`` section of the checkpoint's run config.
        model: The model being loaded.
        cfg: The current run configuration.

    Raises:
        ValueError: If a GLU interleave size differs, or an interleaved layout's TP or expert
            TP partitioning differs, between the checkpoint and the current run.
    """
    transformer_config = saved_model_config.get("transformer")
    saved = transformer_config if isinstance(transformer_config, Mapping) else saved_model_config
    # Minimal run configs (local checkpoints, legacy Megatron-LM args) do not record the GLU layout.
    if "gated_linear_unit" not in saved:
        return
    saved_layout = _get_glu_optimizer_layout(SimpleNamespace(**saved))
    current_layout = _get_glu_optimizer_layout(_get_model_glu_config(model, cfg))
    for kind, (saved_size, saved_partitions) in saved_layout.items():
        current_size, current_partitions = current_layout[kind]
        if saved_size != current_size or (saved_size is not None and saved_partitions != current_partitions):
            raise ValueError(
                f"Cannot restore {kind} GLU optimizer state: the checkpoint was saved with interleave size "
                f"{saved_size} and {saved_partitions}-way row partitioning, but this run uses interleave size "
                f"{current_size} and {current_partitions}-way partitioning. Model weights are converted on load, "
                "but FP32 main weights and optimizer moments keep the saved layout. Keep the saved configuration, "
                "or set checkpoint.finetune=True or checkpoint.load_optim=False to start a fresh optimizer."
            )


def _process_state_dict_for_model_glu_interleaving(
    model_state_dict: dict[str, Any],
    routed_interleave_size: Optional[int],
    shared_interleave_size: Optional[int],
    interleave: bool = True,
    use_megatron_fsdp: bool = False,
) -> dict[str, Any]:
    """Apply GLU interleaving transforms for each model component that needs them."""
    if (
        routed_interleave_size is not None
        and shared_interleave_size is not None
        and routed_interleave_size == shared_interleave_size
    ):
        return _process_state_dict_for_glu_interleaving(
            model_state_dict,
            routed_interleave_size,
            interleave=interleave,
            use_megatron_fsdp=use_megatron_fsdp,
            include_routed_experts=True,
            include_shared_experts=True,
            include_dense=True,
        )

    if routed_interleave_size is not None:
        model_state_dict = _process_state_dict_for_glu_interleaving(
            model_state_dict,
            routed_interleave_size,
            interleave=interleave,
            use_megatron_fsdp=use_megatron_fsdp,
            include_routed_experts=True,
            include_shared_experts=False,
            include_dense=True,
        )
    if shared_interleave_size is not None:
        model_state_dict = _process_state_dict_for_glu_interleaving(
            model_state_dict,
            shared_interleave_size,
            interleave=interleave,
            use_megatron_fsdp=use_megatron_fsdp,
            include_routed_experts=False,
            include_shared_experts=True,
            include_dense=False,
        )
    return model_state_dict


def _load_model_state_dict(module: torch.nn.Module, state_dict: dict[str, Any], strict: bool):
    """Helper function to load state dict with fallback for missing extra states."""
    # These delegating wrappers discard the incompatible-key return value.
    # Keep FSDP adapters wrapped: they own load-time prefixing and weight refresh.
    module = unwrap_model(module, module_instances=(DistributedDataParallel, Float16Module))

    if HAVE_MEGATRON_FSDP and isinstance(module, MegatronFSDP):
        # Because the state dictionary was generated from the nested module of Megatron-FSDP,
        # but MegatronFSDP.load_state_dict() is called at MegatronFSDP(torch.nn.Module).
        # In Megatron-LM, handled via adapter: FullyShardedDataParallel.load_state_dict().
        for key in list(state_dict.keys()):
            state_dict[f"module.{key}"] = state_dict.pop(key)

    from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

    load_context = contextlib.nullcontext
    if HAVE_GTP:
        from megatron.core.tensor_parallel.gtp_api import gtp_native_fp8_load_context

        load_context = partial(gtp_native_fp8_load_context, module)

    try:
        with load_context():
            module.load_state_dict(state_dict, strict=strict)
    except Exception as e:
        if strict:
            # Fallback support for backward compatibility breaking changes in TransformerEngine
            with load_context():
                load_return = module.load_state_dict(state_dict, strict=False)
            missing = load_return.missing_keys
            unexpected = load_return.unexpected_keys
            non_extra = [k for k in missing + unexpected if not k.endswith("._extra_state")]
            if non_extra:
                print_rank_0(f"Warning: Exception during strict loading: {e}")
                print_rank_0(f"Non-extra-state mismatched keys: {non_extra}")
        else:
            # Re-raise if we were already in non-strict mode
            raise


def _load_hf_pretrained_checkpoint(
    hf_dir: str,
    state: GlobalState,
    model: list[MegatronModule],
    optimizer: Optional[MegatronOptimizer],
    *,
    skip_load_to_model_and_opt: bool,
) -> tuple[int, int]:
    """Load HuggingFace full-model weights for initialization."""
    cfg = state.cfg

    if not skip_load_to_model_and_opt:
        bridge = _build_auto_bridge_for_save(cfg, hf_source=hf_dir)
        bridge.load_hf_weights(model, hf_path=hf_dir)

    state.train_state.step = 0

    # HF checkpoints only initialize model weights. Full training resume should
    # load the complete Megatron checkpoint through ``checkpoint.load``.
    if (cfg.model.fp16 or cfg.model.bf16) and optimizer is not None and not cfg.ddp.use_megatron_fsdp:
        optimizer.reload_model_params()

    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    return 0, 0


def _load_checkpoint_from_path(
    load_dir: str,
    state: GlobalState,
    model: list[MegatronModule],
    optimizer: Optional[MegatronOptimizer],
    opt_param_scheduler: Optional[Any],
    strict: bool = True,
    checkpointing_context: Optional[dict[str, Any]] = None,
    skip_load_to_model_and_opt: bool = False,
    ignore_ckpt_step: bool = False,
    pg_collection: Optional[ProcessGroupCollection] = None,
    module_name: str | None = None,
) -> tuple[int, int]:
    """Load a checkpoint from a given path.

    Args:
        load_dir: The directory containing the checkpoint.
        state: The GlobalState object.
        model: The model module(s) to load state into.
        optimizer: The optimizer instance to load state into.
        opt_param_scheduler: The scheduler instance to load state into.
        strict: Whether to enforce strict loading (see torch.nn.Module.load_state_dict).
        checkpointing_context: Dictionary to store context across loads (e.g., strategies).
        skip_load_to_model_and_opt: If True, only loads metadata (iteration, rng) but
                                      skips loading state into model and optimizer modules.
        ignore_ckpt_step: If True, ignores the ckpt_step config and loads latest checkpoint.
                          Used when loading pretrained checkpoints in PEFT scenarios.
        pg_collection: Optional ProcessGroupCollection. When provided, uses this instead of
                      extracting from model via get_pg_collection(). Required for MegatronMIMO where
                      model-level PG extraction may not reflect rank-local topology.

    Returns:
        A tuple containing:
        - iteration: The training iteration number.
        - num_floating_point_operations_so_far: The total FLOPs computed so far.
    """
    cfg = state.cfg
    wrapped_model = model
    model = unwrap_model(model)
    pg_collection = pg_collection or get_pg_collection(model)
    ckpt_format = cfg.checkpoint.ckpt_format
    use_distributed_optimizer = _uses_distributed_optimizer(cfg.optimizer, optimizer)

    # HuggingFace-format directories are only honored for pretrained model
    # initialization.  Resume training via ``checkpoint.load`` should use a
    # complete native Megatron checkpoint.
    if is_hf_checkpoint_dir(load_dir):
        if load_dir == cfg.checkpoint.load:
            raise ValueError(
                "checkpoint.load does not support HuggingFace-format directories. "
                "Use checkpoint.load with a native Megatron checkpoint for resume training, "
                "or use checkpoint.pretrained_checkpoint for full-model HuggingFace initialization."
            )
        print_rank_0(f" loading HuggingFace-format checkpoint from {load_dir}")
        return _load_hf_pretrained_checkpoint(
            load_dir,
            state,
            model,
            optimizer,
            skip_load_to_model_and_opt=skip_load_to_model_and_opt,
        )

    # Step 1: Resolve the checkpoint source and load common metadata when available.
    if ckpt_format in ("torch_dist", "fsdp_dtensor"):
        state_dict, checkpoint_name, release, ckpt_type = _load_base_checkpoint(
            load_dir,
            cfg.checkpoint,
            rank0=True,
            checkpointing_context=checkpointing_context,
            ignore_ckpt_step=ignore_ckpt_step,
            cfg=cfg,
            is_megatron_mimo=False,
            pg_collection=pg_collection,
        )

    # Step 2: Initialize scaffolding
    load_kwargs = {}
    ignore_rng_state = False
    ignore_optimizer_state = False
    ignore_rerun_state = True
    load_dp_rng_states = False
    run_config = None  # Initialize for later use

    # Step 3: Format-specific preparation
    if ckpt_format == "torch_dist":
        if state_dict is None:
            return 0, 0

        if ckpt_type == CheckpointType.LOCAL:
            # The initial metadata-only pass cannot reveal the saved optimizer schema.
            # Load once and retain the tensor-aware object for the reconstruction pass.
            checkpointing_context = dict(checkpointing_context or {})
            local_checkpoint = checkpointing_context["local_checkpoint_manager"].load()
            checkpointing_context["_preloaded_local_checkpoint"] = local_checkpoint
            state_dict = dict(local_checkpoint[0].common_state_dict)
            # Local checkpoints don't contain run_config.yaml and checkpoint_name
            # is a CkptID tuple, not a string path.  Use current config — local
            # checkpoints always resume with the same parallelism.
            run_config = {
                "model": {
                    "tensor_model_parallel_size": cfg.model.tensor_model_parallel_size,
                    "pipeline_model_parallel_size": cfg.model.pipeline_model_parallel_size,
                    "encoder_tensor_model_parallel_size": getattr(cfg.model, "encoder_tensor_model_parallel_size", 0),
                    "encoder_pipeline_model_parallel_size": getattr(
                        cfg.model, "encoder_pipeline_model_parallel_size", 0
                    ),
                },
                "checkpoint": {
                    "save_optim": cfg.checkpoint.save_optim,
                    "save_rng": cfg.checkpoint.save_rng,
                    "save_rng_state_per_dp_rank": cfg.checkpoint.save_rng_state_per_dp_rank,
                    "fully_parallel_save": cfg.checkpoint.fully_parallel_save,
                },
            }
        else:
            # Read run_config for TP/PP compatibility checks
            run_config_filename = get_checkpoint_run_config_filename(checkpoint_name)
            if file_exists(run_config_filename):
                run_config = read_run_config(run_config_filename)
            else:
                print_rank_0("run_config.yaml not found, extracting config from legacy Megatron-LM checkpoint")
                run_config = _extract_megatron_lm_args_from_state_dict(state_dict)

        load_dp_rng_states = _checkpoint_has_per_dp_rng_states(run_config)

        # MegatronMIMO manages per-module parallelism via MegatronMIMOParallelismConfig,
        # so there is no single global (TP, PP) to compare.  Skip the
        # compatibility check entirely for MegatronMIMO configs.
        _is_megatron_mimo = "megatron_mimo_parallelism_config" in run_config.get("model", {}) or hasattr(
            cfg.model, "megatron_mimo_parallelism_config"
        )
        if _is_megatron_mimo:
            tp_pp_match = True
            mismatch_msg = ""
        else:
            if ckpt_type != CheckpointType.LOCAL:
                _validate_checkpoint_weight_topology(
                    saved=_get_checkpoint_weight_topology(run_config["model"]),
                    requested=_get_checkpoint_weight_topology(cfg.model),
                )
            ckpt_tp_pp = _get_run_config_tp_pp(run_config["model"])
            run_tp_pp = (
                cfg.model.tensor_model_parallel_size,
                cfg.model.pipeline_model_parallel_size,
            )
            tp_pp_match = ckpt_tp_pp == run_tp_pp
            mismatch_msg = "(TP, PP) mismatch after resume ({} vs {} from checkpoint)".format(run_tp_pp, ckpt_tp_pp)

        # Determine if RNG state will be loaded
        if (
            tp_pp_match
            and not release
            and not cfg.checkpoint.finetune
            and cfg.checkpoint.load_rng
            and run_config["checkpoint"]["save_rng"]
        ):
            gen_sd_rng_state = get_rng_state(
                load_dp_rng_states,
                ckpt_format,
                pg_collection=pg_collection,
                module_name=module_name,
            )
            if ckpt_type != CheckpointType.LOCAL:
                gen_sd_rng_state = _align_rng_state_sharded_metadata(gen_sd_rng_state, checkpoint_name)
                if gen_sd_rng_state is None:
                    ignore_rng_state = True
                    print_rank_0(
                        "RNG state cannot be restored for this DP/CP layout; using freshly initialized RNG state"
                    )
        else:
            ignore_rng_state = True
            gen_sd_rng_state = None
            if not tp_pp_match:
                print_rank_0("{}: RNG state will be ignored".format(mismatch_msg))

        if ckpt_type == CheckpointType.LOCAL:
            # Local checkpoints don't store content metadata in common.pt.
            sharded_sd_metadata = _build_sharded_state_dict_metadata(use_distributed_optimizer, cfg.checkpoint)
        else:
            sharded_sd_metadata = dist_checkpointing.load_content_metadata(preloaded_state_dict=state_dict)
        print_rank_0(f"sharded_state_dict metadata loaded from the checkpoint: {sharded_sd_metadata}")

        # Determine if optimizer state will be loaded
        if (
            not release
            and not cfg.checkpoint.finetune
            and cfg.checkpoint.load_optim
            and run_config["checkpoint"]["save_optim"]
        ):
            if _restores_optimizer_state(optimizer, skip_load_to_model_and_opt):
                _validate_glu_optimizer_layout(run_config["model"], model, cfg)
            gen_sd_optim = optimizer
            gen_sd_opt_param_scheduler = opt_param_scheduler

            if use_distributed_optimizer:
                if sharded_sd_metadata is None:
                    sharded_sd_metadata = {
                        "distrib_optim_sharding_type": (
                            "fully_sharded_model_space"
                            if not cfg.optimizer.use_distributed_optimizer
                            or run_config["checkpoint"]["fully_parallel_save"]
                            else "dp_zero_gather_scatter"
                        ),
                    }
                # Older mixed-optimizer checkpoints omitted this key and used
                # DistributedOptimizer's model-space default.
                sharding_type = sharded_sd_metadata.get("distrib_optim_sharding_type", "fully_sharded_model_space")
                # Compact LayerWise state is stored in model space even when the
                # shared metadata says dp_reshardable. Apply tensor-sharded
                # restrictions only if either side actually uses DistOpt state.
                has_tensor_sharded_state = (
                    cfg.optimizer.use_distributed_optimizer
                    or _has_distributed_optimizer(optimizer)
                    or _has_distributed_optimizer_state(state_dict.get("optimizer", {}))
                    or run_config.get("optimizer", {}).get("use_distributed_optimizer", False)
                )
                if (
                    not tp_pp_match
                    and has_tensor_sharded_state
                    and sharding_type not in DistributedOptimizer.checkpoint_fully_reshardable_formats
                ):
                    raise RuntimeError(
                        f"{mismatch_msg}: not supported for DistributedOptimizer with sharding type"
                        f" {sharding_type}."
                        f" Please use `checkpoint_config.fully_parallel_save=True` for checkpoint saving."
                    )
        else:
            gen_sd_optim = None
            gen_sd_opt_param_scheduler = None
            if not release and not cfg.checkpoint.finetune and cfg.checkpoint.load_optim:
                ignore_optimizer_state = True
                print_rank_0("Optimizer state was not saved in the torch-dist checkpoint; using a fresh optimizer")

        # Determine if rerun state will be loaded
        if tp_pp_match and not release and not cfg.checkpoint.finetune and "rerun_state_machine" in state_dict:
            rerun_state_machine = get_rerun_state_machine()
            gen_sd_rerun_state = rerun_state_machine.state_dict(
                data_iterator=None, ckpt_format=ckpt_format, force=True
            )
            # Request idle shards for strict loading, but preserve the current run's mode.
            ignore_rerun_state = not rerun_state_machine.validate_state_dict(state_dict["rerun_state_machine"])
        else:
            gen_sd_rerun_state = None
            if not tp_pp_match:
                print_rank_0("{}: Rerun state will be ignored".format(mismatch_msg))

        if sharded_sd_metadata is None:
            sharded_sd_metadata = {}
        sharded_sd_metadata["dp_cp_group"] = _checkpoint_dp_cp_group(pg_collection)
        sharded_sd_metadata["checkpoint_version"] = state_dict.get("checkpoint_version") or 0
        if (
            _get_legacy_grad_dtypes is not None
            and gen_sd_optim is not None
            and sharded_sd_metadata["checkpoint_version"] < 3.1
            and sharded_sd_metadata.get("distrib_optim_sharding_type") == "dp_reshardable"
        ):
            # Legacy FQNs include the saving run's gradient dtype, which can differ on resume.
            if ckpt_type == CheckpointType.LOCAL:
                assert checkpointing_context is not None
                saved_shards = checkpointing_context["_preloaded_local_checkpoint"][0].sharded_state_dict
                saved_keys = [value.key for value in nested_values(saved_shards) if isinstance(value, ShardedTensor)]
            else:
                saved_keys = dist_checkpointing.load_tensors_metadata(checkpoint_name).keys()
            sharded_sd_metadata["legacy_grad_dtypes"] = _get_legacy_grad_dtypes(saved_keys)
        optim_sd_kwargs = dict(metadata=sharded_sd_metadata, is_loading=True)
        model_sd_kwargs = dict(metadata=sharded_sd_metadata)

        # Build sharded state dict for loading
        with contextlib.ExitStack() as stack:
            if cfg.checkpoint.finetune and hasattr(model[0], "hide_loss_modules"):
                for m in model:
                    stack.enter_context(m.hide_loss_modules())
            load_kwargs["sharded_state_dict"] = generate_state_dict(
                cfg.checkpoint,
                model,
                gen_sd_optim,
                gen_sd_opt_param_scheduler,
                gen_sd_rng_state,
                optim_sd_kwargs=optim_sd_kwargs,
                model_sd_kwargs=model_sd_kwargs,
                rerun_state=gen_sd_rerun_state,
                pg_collection=pg_collection,
            )

    elif ckpt_format == "fsdp_dtensor":
        # Handle fsdp_dtensor format
        if state_dict is None:
            return 0, 0

        tp_pp_match = True
        # Older FSDP checkpoints do not have run_config.yaml. Preserve their historical restore
        # behavior by falling back to the active run's RNG layout policy. New checkpoints use the
        # saved metadata below, so restore does not depend on the current configuration.
        load_dp_rng_states = cfg.checkpoint.save_rng_state_per_dp_rank or cfg.rng.data_parallel_random_init
        if ckpt_type == CheckpointType.LOCAL:
            state_dict_metadata = {}
        else:
            run_config_filename = get_checkpoint_run_config_filename(checkpoint_name)
            if file_exists(run_config_filename):
                run_config = read_run_config(run_config_filename)
                ckpt_tp_pp = _get_run_config_tp_pp(run_config["model"])
                run_tp_pp = (
                    cfg.model.tensor_model_parallel_size,
                    cfg.model.pipeline_model_parallel_size,
                )
                tp_pp_match = ckpt_tp_pp == run_tp_pp

                load_dp_rng_states = _checkpoint_has_per_dp_rng_states(run_config)

            reader = _get_filesystem_reader(checkpoint_name)
            try:
                state_dict_metadata = reader.read_metadata().state_dict_metadata
            except FileNotFoundError:
                state_dict_metadata = {}

        # Decide what sections to load based on metadata and config
        gen_sd_rerun_state = {}
        gen_sd_opt_param_scheduler = None
        gen_sd_rng_state = None
        gen_sd_optim = None
        if not cfg.checkpoint.finetune:
            if "rerun_state_machine" in state_dict_metadata:
                gen_sd_rerun_state = get_rerun_state_machine().state_dict(
                    data_iterator=None, ckpt_format=ckpt_format, force=True
                )
            if cfg.checkpoint.load_rng and tp_pp_match:
                gen_sd_rng_state = get_rng_state(load_dp_rng_states, ckpt_format, pg_collection=pg_collection)
            elif cfg.checkpoint.load_rng:
                ignore_rng_state = True
                print_rank_0(
                    f"(TP, PP) mismatch after resume ({run_tp_pp} vs {ckpt_tp_pp} from checkpoint): "
                    "RNG state will be ignored"
                )
            checkpoint_saved_optimizer = run_config is None or run_config.get("checkpoint", {}).get("save_optim", True)
            if cfg.checkpoint.load_optim and checkpoint_saved_optimizer:
                # Release checkpoints never restore optimizer state (see the final optimizer load).
                if (
                    run_config is not None
                    and not release
                    and _restores_optimizer_state(optimizer, skip_load_to_model_and_opt)
                ):
                    _validate_glu_optimizer_layout(run_config["model"], model, cfg)
                gen_sd_optim = optimizer
                gen_sd_opt_param_scheduler = opt_param_scheduler
            elif cfg.checkpoint.load_optim:
                ignore_optimizer_state = True
                print_rank_0("Optimizer state was not saved in the FSDP checkpoint; using a fresh optimizer")

        optim_sd_kwargs = dict(
            metadata=_build_sharded_state_dict_metadata(use_distributed_optimizer, cfg.checkpoint),
            is_loading=True,
        )
        # DTensor optimizer state does not contain dtype-keyed FQNs.
        optim_sd_kwargs["metadata"]["checkpoint_version"] = state_dict.get("checkpoint_version") or 0

        state_dict = generate_state_dict(
            cfg.checkpoint,
            model=model,
            optimizer=gen_sd_optim,
            opt_param_scheduler=gen_sd_opt_param_scheduler,
            rng_state=gen_sd_rng_state,
            optim_sd_kwargs=optim_sd_kwargs,
            rerun_state=gen_sd_rerun_state,
            iteration=1,
            pg_collection=pg_collection,
        )
        # Store model reference for preprocessing during load
        state_dict["_model"] = model
        load_kwargs["sharded_state_dict"] = state_dict
    else:
        # Unsupported checkpoint format
        raise NotImplementedError(
            f"Checkpoint format '{ckpt_format}' is not supported. Supported formats are: 'torch_dist', 'fsdp_dtensor'"
        )

    # Apply PEFT resume filtering (common across all checkpoint formats)
    is_peft_resume = (
        cfg.peft is not None
        and cfg.checkpoint.load is not None
        and load_dir == cfg.checkpoint.load
        and load_dir != cfg.checkpoint.pretrained_checkpoint
        and not cfg.checkpoint.finetune
    )
    if is_peft_resume and "sharded_state_dict" in load_kwargs:
        load_kwargs["sharded_state_dict"] = apply_peft_adapter_filter_to_state_dict(
            load_kwargs["sharded_state_dict"], cfg.peft
        )

    # Load the checkpoint
    state_dict, checkpoint_name, release, ckpt_type = _load_base_checkpoint(
        load_dir,
        cfg.checkpoint,
        rank0=False,
        checkpointing_context=checkpointing_context,
        ignore_ckpt_step=ignore_ckpt_step,
        cfg=cfg,
        is_megatron_mimo=(_is_megatron_mimo if ckpt_format == "torch_dist" else False),
        pg_collection=pg_collection,
        **load_kwargs,
    )

    # Checkpoint not loaded
    if state_dict is None:
        return 0, 0

    # Common finalization
    set_checkpoint_version(state_dict.get("checkpoint_version", 0))

    # Handle train state
    if not cfg.checkpoint.finetune:
        if ckpt_type == CheckpointType.LOCAL:
            # Local checkpoints embed train_state_metadata in the state dict.
            if "train_state_metadata" in state_dict:
                print_rank_0("Restoring TrainState from local checkpoint (train_state_metadata)")
                state.train_state = TrainState()
                state.train_state.load_state_dict(state_dict["train_state_metadata"])
            else:
                print_rank_0("WARNING: train_state_metadata not found in local checkpoint, counters reset")
                state.train_state = TrainState(step=state_dict.get("iteration", 0))
        else:
            train_state_filename = get_checkpoint_train_state_filename(checkpoint_name)
            if file_exists(train_state_filename):
                state.train_state = read_train_state(train_state_filename)
            else:
                print_rank_0(f"{train_state_filename} not found, creating TrainState from checkpoint state dict")
                state.train_state = _get_train_state_from_state_dict(state_dict)

    if cfg.checkpoint.finetune or release:
        state.train_state.step = 0

    # For local checkpoints, checkpoint_name is a CkptID tuple.
    # Normalize to string for downstream logging / wandb / mlflow.
    if ckpt_type == CheckpointType.LOCAL and not isinstance(checkpoint_name, (str, bytes, os.PathLike)):
        checkpoint_name = str(checkpoint_name)

    if not cfg.checkpoint.finetune:
        update_num_microbatches(consumed_samples=state.train_state.consumed_train_samples, verbose=True)

    # Load model weights
    if not skip_load_to_model_and_opt:
        # Process state dict for GLU interleaving if needed.
        # Assumption: checkpoints are always in contiguous (non-interleaved) format.
        routed_interleave_size, shared_interleave_size = _get_model_glu_interleave_sizes(model, cfg)

        # Interleave if model expects interleaved weights.
        if routed_interleave_size is not None:
            print_rank_0(
                "[GLU Interleaving] Interleaving routed/dense GLU weights on load: "
                f"model expects interleaving (size={routed_interleave_size}), "
                "converting checkpoint from contiguous to interleaved format"
            )
        if shared_interleave_size is not None:
            print_rank_0(
                "[GLU Interleaving] Interleaving shared expert GLU weights on load: "
                f"model expects interleaving (size={shared_interleave_size}), "
                "converting checkpoint from contiguous to interleaved format"
            )
        if routed_interleave_size is not None or shared_interleave_size is not None:
            if len(model) == 1:
                state_dict["model"] = _process_state_dict_for_model_glu_interleaving(
                    state_dict["model"],
                    routed_interleave_size,
                    shared_interleave_size,
                    use_megatron_fsdp=cfg.ddp.use_megatron_fsdp,
                )
            else:
                for i in range(len(model)):
                    model_key = "model%d" % i
                    if model_key in state_dict:
                        state_dict[model_key] = _process_state_dict_for_model_glu_interleaving(
                            state_dict[model_key],
                            routed_interleave_size,
                            shared_interleave_size,
                            use_megatron_fsdp=cfg.ddp.use_megatron_fsdp,
                        )

        # Handle PEFT resume for strict loading
        load_strict = strict
        is_peft_resume = (
            cfg.peft is not None
            and cfg.checkpoint.load is not None
            and load_dir == cfg.checkpoint.load
            and load_dir != cfg.checkpoint.pretrained_checkpoint
            and not cfg.checkpoint.finetune
        )
        load_strict = False if is_peft_resume else strict

        if len(wrapped_model) == 1:
            # MFSDP V2's adapter also refreshes BF16 compute weights after loading main weights.
            _load_model_state_dict(wrapped_model[0], state_dict["model"], load_strict)
        else:
            for i, model_chunk in enumerate(wrapped_model):
                model_key = "model%d" % i
                if model_key not in state_dict:
                    continue
                _load_model_state_dict(model_chunk, state_dict[model_key], load_strict)

    checkpoint_version = get_checkpoint_version()
    print_rank_0(f" checkpoint version {checkpoint_version}")

    # Load optimizer and scheduler
    if not release and not cfg.checkpoint.finetune and cfg.checkpoint.load_optim and not ignore_optimizer_state:
        try:
            restore_lr_bounds = cfg.scheduler.override_opt_param_scheduler and not skip_load_to_model_and_opt
            # The optimizer's groups still hold the LR bounds built from the current config; the
            # checkpoint's groups replace them below.
            built_lr_bounds = _param_group_lr_bounds(optimizer) if restore_lr_bounds else None
            if (
                not skip_load_to_model_and_opt
                and optimizer is not None
                and not getattr(optimizer, "is_stub_optimizer", False)
            ):
                if isinstance(optimizer, LayerWiseDistributedOptimizer) and ckpt_type == CheckpointType.LOCAL:
                    # Local checkpoints save LayerWiseDistributedOptimizer state to a
                    # separate per-rank file at the base local checkpoint directory rather
                    # than embedding it in the sharded distributed checkpoint.
                    # Load it back from that file here.
                    dp_rank = get_data_distribution_group(pg_collection, cfg.model).rank()
                    local_ckpt_dir = checkpointing_context["local_checkpoint_manager"].local_ckpt_dir
                    optim_ckpt_path = os.path.join(local_ckpt_dir, f"layer_wise_optimizer_{dp_rank}.pt")
                    optimizer.load_state_dict_from_file(optim_ckpt_path)
                else:
                    # torch.no_grad() is needed for local checkpoints: the
                    # DistributedOptimizer copies loaded tensors into main
                    # params via .copy_(), which fails on leaf Variables that
                    # require grad without this context.
                    with (
                        torch.no_grad(),
                        hybrid_optimizer_state_loading(optimizer),
                        memory_efficient_precision_aware_optimizer_state_checkpointing(
                            optimizer,
                            enabled=cfg.checkpoint.stage_precision_aware_optimizer_state_on_cpu,
                        ),
                    ):
                        optimizer.load_state_dict(state_dict["optimizer"])
                    # Direct checkpoint callers also need HDO's loaded working
                    # copies and advancing CPU/GPU step counters synchronized.
                    sync_hybrid_device_optimizer_fp32_master_copies(optimizer)

            if opt_param_scheduler is not None:
                if "lr_scheduler" in state_dict:
                    opt_param_scheduler.load_state_dict(state_dict["lr_scheduler"])
                else:
                    opt_param_scheduler.load_state_dict(state_dict["opt_param_scheduler"])
            if restore_lr_bounds:
                _restore_scheduler_runtime_overrides(
                    cfg, state.train_state, optimizer, opt_param_scheduler, built_lr_bounds
                )
        except KeyError as e:
            print_rank_0(
                "Unable to load optimizer from checkpoint {}. "
                "Specify load_optim=False or finetune=True to prevent "
                "attempting to load the optimizer state.".format(checkpoint_name)
            )
            raise e
        if (
            not skip_load_to_model_and_opt
            and optimizer is not None
            and not getattr(optimizer, "is_stub_optimizer", False)
            and cfg.ddp is not None
            and (cfg.ddp.fp8_param_gather or cfg.ddp.fp4_param_gather)
        ):
            optimizer.quantize_and_sync_model_params_from_main_params()
    else:
        if (
            not skip_load_to_model_and_opt
            and cfg.ddp is not None
            and (cfg.ddp.fp8_param_gather or cfg.ddp.fp4_param_gather)
        ):
            print_rank_0(
                "WARNING: quantized parameters were loaded without optimizer main parameters; "
                "their block scales may differ from the saved training state."
            )
        if (cfg.model.fp16 or cfg.model.bf16) and optimizer is not None and not cfg.ddp.use_megatron_fsdp:
            if cfg.checkpoint.load_main_params_from_ckpt:
                optimizer.reload_model_params(state_dict=state_dict)
            else:
                optimizer.reload_model_params()

    # Load rerun state
    if not ignore_rerun_state:
        try:
            if "rerun_state_machine" in state_dict:
                get_rerun_state_machine().load_state_dict(state_dict["rerun_state_machine"])
        except Exception as e:
            print_rank_0(f"Unable to restore RerunMachine from checkpoint: {e}. Skipping.")
            sys.exit()

    # Load RNG states
    if not release and not cfg.checkpoint.finetune and cfg.checkpoint.load_rng and not ignore_rng_state:
        try:
            cuda_rng_tracker = tensor_parallel.get_cuda_rng_tracker()
            graph_safe_rng = tensor_parallel.is_graph_safe_cuda_rng_tracker(cuda_rng_tracker)
            if "rng_state" in state_dict:
                if ckpt_format == "fsdp_dtensor":
                    # FSDP DTensor format: {(pp_rank, tp_rank): rng_state_list}
                    tp_rank = pg_collection.tp.rank()
                    pp_rank = pg_collection.pp.rank()
                    key = f"({pp_rank}, {tp_rank})"
                    if key in state_dict["rng_state"]:
                        rng_state_list = state_dict["rng_state"][key]
                    else:
                        print_rank_0("WARNING: RNG state not found for current TP/PP rank")
                        rng_state_list = next(iter(state_dict["rng_state"].values()))
                    rng_state = _select_rng_state(rng_state_list, load_dp_rng_states, pg_collection)
                else:
                    # torch_dist format: ShardedObject
                    rng_state_list = state_dict["rng_state"]
                    rng_state = _select_rng_state(rng_state_list, load_dp_rng_states, pg_collection)

                random.setstate(rng_state["random_rng_state"])
                np.random.set_state(rng_state["np_rng_state"])
                torch.set_rng_state(rng_state["torch_rng_state"])
                torch.cuda.set_rng_state(rng_state["cuda_rng_state"])
                if not rng_state["rng_tracker_states"]:
                    raise KeyError
                rng_tracker_states = {
                    k: tensor_parallel.convert_cuda_rng_state(v, to_graphable=graph_safe_rng)
                    for k, v in rng_state["rng_tracker_states"].items()
                }
                cuda_rng_tracker.set_states(rng_tracker_states)
            else:  # backward compatibility
                random.setstate(state_dict["random_rng_state"])
                np.random.set_state(state_dict["np_rng_state"])
                torch.set_rng_state(state_dict["torch_rng_state"])
                torch.cuda.set_rng_state(state_dict["cuda_rng_state"])
                if not state_dict["rng_tracker_states"]:
                    raise KeyError
                rng_tracker_states = {
                    k: tensor_parallel.convert_cuda_rng_state(v, to_graphable=graph_safe_rng)
                    for k, v in state_dict["rng_tracker_states"].items()
                }
                cuda_rng_tracker.set_states(rng_tracker_states)
        except KeyError:
            print_rank_0(
                "Unable to load rng state from checkpoint {}. "
                "Specify load_rng=False or finetune=True to prevent "
                "attempting to load the rng state.".format(checkpoint_name)
            )
            sys.exit()

    # Final synchronization and logging
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    print_rank_0(
        f"  successfully loaded checkpoint from {load_dir} "
        f"[ t {pg_collection.tp.rank()}/{pg_collection.tp.size()}, "
        f"p {pg_collection.pp.rank()}/{pg_collection.pp.size()} ] "
        f"at iteration {state.train_state.step}"
    )

    if not torch.distributed.is_initialized() or is_last_rank():
        wandb_utils.on_load_checkpoint_success(checkpoint_name, load_dir, state.wandb_logger)
        mlflow_utils.on_load_checkpoint_success(checkpoint_name, load_dir, state.mlflow_logger)
        comet_utils.on_load_checkpoint_success(checkpoint_name, load_dir, state.comet_logger)

    # Drop the loaded tensors so empty_cache can return them to the device.
    del state_dict
    load_kwargs.clear()
    gc.collect()
    torch.cuda.empty_cache()

    if state.train_state.step > 0:
        is_local_chkpt = ckpt_type == CheckpointType.LOCAL
        fault_tolerance.on_checkpoint_loaded(is_local_chkpt=is_local_chkpt, global_state=state)

    return state.train_state.step, state.train_state.floating_point_operations_so_far


def init_checkpointing_context(checkpoint_config: CheckpointConfig) -> dict[str, Any]:
    """Initialize the checkpointing context, primarily for local checkpointing support.

    If `non_persistent_ckpt_type` is set to "local", this function sets up
    the `LocalCheckpointManager` and replication strategy based on the provided
    `checkpoint_config`.

    Args:
        checkpoint_config: The checkpoint configuration object.

    Returns:
        A dictionary containing the checkpointing context. This will include
        a `local_checkpoint_manager` if local checkpointing is enabled,
        otherwise it will be an empty dictionary.

    Raises:
        RuntimeError: If local checkpointing is configured but the
                      `nvidia_resiliency_ext` module is not found.
    """
    if checkpoint_config.non_persistent_ckpt_type != "local":
        return {}

    if not HAVE_RESIL:
        raise RuntimeError(
            "The 'nvidia_resiliency_ext' module is required for local "
            "checkpointing but was not found. Please ensure it is installed."
        )

    from nvidia_resiliency_ext.checkpointing.local.ckpt_managers.local_manager import LocalCheckpointManager
    from nvidia_resiliency_ext.checkpointing.local.replication.strategies import CliqueReplicationStrategy

    if checkpoint_config.replication:
        repl_strategy = CliqueReplicationStrategy.from_replication_params(
            checkpoint_config.replication_jump,
            checkpoint_config.replication_factor,
        )
    else:
        repl_strategy = None

    checkpointing_context = {
        "local_checkpoint_manager": LocalCheckpointManager(
            checkpoint_config.non_persistent_local_ckpt_dir,
            repl_strategy=repl_strategy,
        )
    }
    return checkpointing_context


def apply_peft_adapter_filter_to_state_dict(state_dict: dict[str, Any], peft_config: PEFT) -> dict[str, Any]:
    """Keep PEFT adapter parameters and persistent training buffers in model sections.

    This function takes a complete state dict (generated by generate_state_dict) and
    filters it to retain PEFT adapter parameters for checkpoint saving and loading.
    MoE router expert biases must also survive: MCore updates these buffers during
    gradient finalization even when every router parameter is frozen. Match their
    state-dict names so inference/merge paths work without a trainable-parameter
    list, and retain them independently of the PEFT method's adapter filter.
    Transformer Engine ``._extra_state`` entries are excluded even when they live
    under adapter modules because adapter checkpoint loading already tolerates
    missing extra-state keys and the objects can collide under expert-parallel
    shared-adapter layouts.
    Follows the same key logic pattern as generate_state_dict for consistency.

    Args:
        state_dict: Complete state dict from generate_state_dict()
        peft_config: PEFT configuration for filtering logic

    Returns:
        Filtered state dict containing adapter parameters and router expert biases,
        while preserving all non-model metadata (checkpoint_version, iteration, etc.)
    """
    return {
        checkpoint_section_key: (
            # Retain learned router state as well as adapter weights.
            {
                parameter_name: parameter_value
                for parameter_name, parameter_value in checkpoint_section_value.items()
                if (
                    peft_config.adapter_key_filter(parameter_name)
                    or parameter_name == "router.expert_bias"
                    or parameter_name.endswith(".router.expert_bias")
                )
                and "_extra_state" not in parameter_name
            }
            if _is_model_section(checkpoint_section_key)
            else checkpoint_section_value
        )
        for checkpoint_section_key, checkpoint_section_value in state_dict.items()
    }


def _is_model_section(section_key: str) -> bool:
    """Check if a checkpoint section contains model parameters.

    Model sections are named:
    - "model" (single model)
    - "model0", "model1", etc. (pipeline parallel models)

    Non-model sections include: "optimizer", "iteration", "checkpoint_version", etc.
    """
    is_single_model = section_key == "model"
    is_pipeline_model = (
        section_key.startswith("model")
        and section_key != "model"
        and section_key[5:].isdigit()  # to match virtual pipeline state dict handling
    )
    return is_single_model or is_pipeline_model


def _resolve_checkpoint_iteration(load_dir: str | None, ckpt_step_override: int | None) -> tuple[int, bool]:
    """Resolve which checkpoint iteration to load.

    This function determines the checkpoint iteration by:
    1. If ``load_dir`` is already a specific iteration directory (detected via
       ``is_checkpoint_iteration_directory``), return
       ``_DIRECT_ITERATION_DIR_SENTINEL`` so the caller uses ``load_dir``
       directly without sub-directory resolution.
    2. If ``ckpt_step_override`` is specified, validate the corresponding
       ``iter_*`` sub-directory exists and return that integer directly.
    3. Otherwise, read from the tracker file (``latest_train_state.pt`` or
       legacy ``latest_checkpointed_iteration.txt``).

    Args:
        load_dir: Base checkpoint directory, or a specific iteration directory.
        ckpt_step_override: User-specified iteration override (from ckpt_step config).

    Returns:
        Tuple of (iteration, release) where:
        - ``iteration = _DIRECT_ITERATION_DIR_SENTINEL`` means ``load_dir`` is
          an iteration directory and should be used as-is.
        - ``iteration = -1`` means no checkpoint was found.
        - Any other non-negative value is the resolved iteration number.
    """
    if is_checkpoint_iteration_directory(load_dir):
        print_rank_0(f"Loading checkpoint directly from iteration directory {load_dir}")
        return _DIRECT_ITERATION_DIR_SENTINEL, False

    # If user specified ckpt_step, validate the checkpoint directory exists
    if ckpt_step_override is not None:
        # Note: load_dir is guaranteed to be non-None by CheckpointConfig.finalize()
        checkpoint_dir = get_checkpoint_name(load_dir, ckpt_step_override, release=False)
        if not file_exists(checkpoint_dir):
            raise FileNotFoundError(
                f"ckpt_step={ckpt_step_override} specified but checkpoint directory does not exist: {checkpoint_dir}\n"
                f"Available checkpoints can be listed with: ls {load_dir}/iter_*"
            )

        print_rank_0(f"Loading checkpoint from iteration {ckpt_step_override} (specified via ckpt_step)")
        return ckpt_step_override, False

    # Otherwise, read from tracker file to find latest checkpoint
    iteration, release = -1, False

    if load_dir is None:
        return iteration, release

    # Try Bridge format first (latest_train_state.pt)
    tracker_filename = get_checkpoint_train_state_filename(load_dir, prefix=TRACKER_PREFIX)
    if file_exists(tracker_filename):
        train_state = read_train_state(tracker_filename)
        iteration = train_state.step
    else:
        # Fallback to legacy Megatron-LM format (latest_checkpointed_iteration.txt)
        legacy_tracker_filename = get_checkpoint_tracker_filename(load_dir)
        if file_exists(legacy_tracker_filename):
            print_rank_0(f"Loading from legacy Megatron-LM checkpoint format: {legacy_tracker_filename}")
            iteration, release = read_metadata(legacy_tracker_filename)

    return iteration, release


def _get_non_persistent_iteration(
    non_persistent_global_dir: str,
    non_persistent_ckpt_type: Optional[Literal["global", "local"]] = None,
    checkpointing_context: Optional[dict[str, Any]] = None,
) -> int:
    """Get iteration number from non-persistent checkpoint."""
    if non_persistent_ckpt_type is None:
        return -1
    elif non_persistent_ckpt_type == "global":
        train_state_filename = get_checkpoint_train_state_filename(non_persistent_global_dir, prefix=TRACKER_PREFIX)
        if file_exists(train_state_filename):
            train_state = read_train_state(train_state_filename)
            iteration = train_state.step
            # if train_state.release:
            #     raise RuntimeError("Non-persistent checkpoint can't be a release checkpoint")
        else:
            iteration = -1
            print_rank_0("WARNING: could not find the metadata file {}".format(train_state_filename))
            print_rank_0("    will not load any non-persistent checkpoint")
        return iteration
    elif non_persistent_ckpt_type == "local":
        return checkpointing_context["local_checkpoint_manager"].find_latest()
    else:
        raise ValueError(f"Please use local or global non-persistent checkpoints. Got: {non_persistent_ckpt_type})")


def _load_non_persistent_base_checkpoint(
    non_persistent_global_dir: str,
    ckpt_cfg: CheckpointConfig,
    rank0: bool,
    sharded_state_dict: Optional[dict[str, Any]],
    non_persistent_iteration: int,
    checkpointing_context: Optional[dict[str, Any]] = None,
    cfg: Optional[ConfigContainer] = None,
    *,
    pg_collection: ProcessGroupCollection,
) -> tuple[dict[str, Any], str, bool, CheckpointType]:
    """Load the base state_dict from a non-persistent distributed checkpoint."""
    assert ckpt_cfg.non_persistent_ckpt_type is not None
    if ckpt_cfg.non_persistent_ckpt_type == "global":
        if not rank0:
            print_rank_0(f"Loading from a non-persistent checkpoint (non-persistent iter {non_persistent_iteration})")
        if ckpt_cfg.ckpt_format == "fsdp_dtensor":
            return load_fsdp_dtensor_checkpoint(
                non_persistent_global_dir,
                ckpt_cfg,
                rank0,
                sharded_state_dict,
                non_persistent_iteration,
                checkpointing_context=checkpointing_context,
                cfg=cfg,
            )
        return _load_global_dist_base_checkpoint(
            non_persistent_global_dir,
            ckpt_cfg,
            rank0,
            sharded_state_dict,
            non_persistent_iteration,
            False,
            checkpointing_context=checkpointing_context,
            pg_collection=pg_collection,
            cfg=cfg,
        )
    elif ckpt_cfg.non_persistent_ckpt_type == "local":
        if rank0:
            # Source selection defers tensor loading. The caller preloads the saved
            # optimizer schema before building a template, then reuses it below.
            return {}, non_persistent_iteration, False, CheckpointType.LOCAL
        assert checkpointing_context is not None
        local_checkpoint = checkpointing_context.pop("_preloaded_local_checkpoint", None)
        if local_checkpoint is None:
            local_checkpoint = checkpointing_context["local_checkpoint_manager"].load()
        intermediate_state_dict, checkpoint_name = local_checkpoint
        if sharded_state_dict is None:
            raise RuntimeError("Local checkpoint loading requires a sharded state dictionary.")
        rng_state = sharded_state_dict.get("rng_state")
        if isinstance(rng_state, ShardedObject):
            stored_rng_metadata = {
                value.unique_key: replace(value, replica_id=0)
                for value in nested_values(intermediate_state_dict.sharded_state_dict)
                if isinstance(value, ShardedObject) and value.key == rng_state.key
            }
            aligned_rng = _match_rng_state_metadata(rng_state, stored_rng_metadata)
            if aligned_rng is None:
                raise RuntimeError("Local checkpoint has no RNG state for the current DP/CP rank.")
            sharded_state_dict["rng_state"] = aligned_rng
        state_dict = intermediate_state_dict.to_state_dict(
            sharded_state_dict,
            algo=ckpt_cfg.non_persistent_local_ckpt_algo,
            parallelization_group=_checkpoint_dp_cp_group(pg_collection),
        )
        return state_dict, checkpoint_name, False, CheckpointType.LOCAL
    else:
        raise ValueError(
            f"Please use local or global non-persistent checkpoints. Got: {ckpt_cfg.non_persistent_ckpt_type})"
        )


def _param_group_lr_bounds(optimizer: MegatronOptimizer | None) -> list[dict[str, Any]] | None:
    """Snapshot each param group's LR bounds and whether it follows the default LR schedule."""
    if optimizer is None or getattr(optimizer, "is_stub_optimizer", False):
        return None
    return [
        {
            "max_lr": group.get("max_lr"),
            "min_lr": group.get("min_lr"),
            "default_config": group.get("default_config", True),
        }
        for group in optimizer.param_groups
    ]


def _restore_scheduler_runtime_overrides(
    cfg: ConfigContainer,
    train_state: TrainState,
    optimizer: MegatronOptimizer | None,
    scheduler: Any | None,
    built_lr_bounds: list[dict[str, Any]] | None = None,
) -> None:
    """Restore runtime LR bounds after optimizer checkpoint groups replace them.

    Groups on the default LR schedule take ``cfg.optimizer.lr`` / ``min_lr`` and decoupled-LR groups take
    the decoupled bounds. Groups with their own LR override (``optimizer_config_override_provider``, e.g.
    LoRA+ or LSQ scale learning) get back the bounds they were built with, given ``built_lr_bounds``
    from :func:`_param_group_lr_bounds` taken before the optimizer state was loaded.
    """
    if optimizer is None or getattr(optimizer, "is_stub_optimizer", False) or scheduler is None:
        print_rank_0("WARNING: scheduler override requires an optimizer and scheduler; skipping runtime LR bounds.")
        return
    if built_lr_bounds is not None and [bounds["default_config"] for bounds in built_lr_bounds] != [
        group.get("default_config", True) for group in optimizer.param_groups
    ]:
        print_rank_0(
            "WARNING: optimizer param groups changed while loading the checkpoint; per-group LR overrides "
            "are reset to the base LR."
        )
        built_lr_bounds = None
    for i, group in enumerate(optimizer.param_groups):
        if group.get("is_decoupled_lr", False):
            max_lr, min_lr = cfg.optimizer.decoupled_lr, cfg.optimizer.decoupled_min_lr
        elif built_lr_bounds is not None and not built_lr_bounds[i]["default_config"]:
            max_lr, min_lr = built_lr_bounds[i]["max_lr"], built_lr_bounds[i]["min_lr"]
        else:
            max_lr, min_lr = cfg.optimizer.lr, cfg.optimizer.min_lr
        if max_lr is not None:
            group["max_lr"] = max_lr
        if min_lr is not None:
            group["min_lr"] = min_lr
    scheduler.num_steps = train_state.consumed_train_samples
    scheduler.step(increment=0)


def _load_global_dist_base_checkpoint(
    load_dir: str,
    ckpt_cfg: CheckpointConfig,
    rank0: bool,
    sharded_state_dict: Optional[dict[str, Any]],
    iteration: Optional[int],
    release: bool,
    checkpoint_path_override: Optional[str] = None,
    checkpointing_context: Optional[dict[str, Any]] = None,
    is_megatron_mimo: bool = False,
    *,
    pg_collection: ProcessGroupCollection,
    cfg: ConfigContainer | None = None,
) -> tuple[dict[str, Any], str, bool, CheckpointType]:
    """Load the base state_dict from the given directory containing the global distributed checkpoint.

    Args:
        checkpoint_path_override: If provided, use this path directly instead of
            constructing it from ``load_dir`` / ``iteration``.  Used when
            ``load_dir`` is already a specific iteration directory.
    """
    if rank0:
        if checkpoint_path_override is not None:
            checkpoint_name = checkpoint_path_override
        else:
            checkpoint_name = find_checkpoint_rank_0(load_dir, iteration, release)
        state_dict = dist_checkpointing.load_common_state_dict(checkpoint_name)
        return state_dict, checkpoint_name, release, CheckpointType.GLOBAL

    if sharded_state_dict is None:
        raise RuntimeError("Detected load from a distributed checkpoint, but sharded state dict is not provided.")

    checkpoint_name = (
        checkpoint_path_override
        if checkpoint_path_override is not None
        else get_checkpoint_name(load_dir, iteration, release)
    )
    load_strategy = TorchDistLoadShardedStrategy()
    if ckpt_cfg.fully_parallel_load:
        per_rank_objects = getattr(ckpt_cfg, "ckpt_fully_parallel_load_per_rank_objects", False)
        if per_rank_objects and not _FULLY_PARALLEL_LOAD_HAS_PER_RANK_OBJECTS:
            raise ValueError("Per-rank checkpoint object loading is not supported by the installed Megatron-Core.")
        object_load_kwargs = (
            {"per_rank_object_load": per_rank_objects} if _FULLY_PARALLEL_LOAD_HAS_PER_RANK_OBJECTS else {}
        )
        load_strategy = FullyParallelLoadStrategyWrapper(
            load_strategy,
            _checkpoint_dp_cp_group(pg_collection),
            **object_load_kwargs,
        )
    if checkpointing_context is not None:
        checkpointing_context["load_strategy"] = load_strategy
    validate_sharding_integrity = ckpt_cfg.ckpt_load_validate_sharding_integrity
    if is_megatron_mimo and ckpt_cfg.ckpt_format == "torch_dist" and not ckpt_cfg.fully_parallel_save:
        validate_sharding_integrity = False
    if cfg is not None:
        alignment = resolve_gtp_pad_for_alignment(
            fp4=bool(getattr(cfg.model, "fp4", None)),
            fp8_recipe=getattr(cfg.model, "fp8_recipe", None),
            fp8=bool(getattr(cfg.model, "fp8", None)),
        )
        grant_shape_mismatch_for_gtp_padding(sharded_state_dict, checkpoint_name, alignment)
    state_dict = dist_checkpointing.load(
        sharded_state_dict,
        checkpoint_name,
        load_strategy,
        strict=ckpt_cfg.dist_ckpt_strictness,
        validate_access_integrity=validate_sharding_integrity,
        verify_integrity=ckpt_cfg.verify_integrity,
    )
    # MCore's return_* strictness modes append missing and unexpected key sets.
    if isinstance(state_dict, tuple):
        state_dict = state_dict[0]
    return state_dict, checkpoint_name, release, CheckpointType.GLOBAL


def _load_base_checkpoint(
    load_dir: Optional[str],
    ckpt_cfg: CheckpointConfig,
    rank0: bool = False,
    sharded_state_dict: Optional[dict[str, Any]] = None,
    checkpointing_context: Optional[dict[str, Any]] = None,
    ignore_ckpt_step: bool = False,
    cfg: Optional[ConfigContainer] = None,
    is_megatron_mimo: bool = False,
    *,
    pg_collection: ProcessGroupCollection,
) -> tuple[Optional[dict[str, Any]], str, bool, Optional[CheckpointType]]:
    """Load the base state_dict from the given directory.

    Args:
        load_dir: Directory containing the checkpoint.
        ckpt_cfg: Checkpoint configuration.
        rank0: If True, only load rank 0 metadata.
        sharded_state_dict: State dict for distributed loading.
        checkpointing_context: Context for caching strategies.
        ignore_ckpt_step: If True, ignore ckpt_step and load latest. Used for pretrained checkpoints.
        cfg: Full configuration object (needed for FSDP DTensor preprocessing).

    Returns:
        Tuple of (state_dict, checkpoint_name, release, ckpt_type).
    """
    # save_checkpoint writes dataloader state to "{checkpoint.save}/energon/iter_N", a sibling of the
    # iter_N model dirs. Each branch passes the root of the checkpoint it selects to _record_dataloader_state_dir.
    _record_dataloader_state_dir(checkpointing_context, None)

    # Resolve which iteration to load
    iteration, release = _resolve_checkpoint_iteration(
        load_dir=load_dir,
        ckpt_step_override=None if ignore_ckpt_step else ckpt_cfg.ckpt_step,
    )

    # When load_dir is already a specific iteration directory, use it directly
    # and skip non-persistent checkpoint and tracker file logic.
    if iteration == _DIRECT_ITERATION_DIR_SENTINEL:
        checkpoint_path = load_dir
        # load_dir is the iter_N dir itself, so the checkpoint root (holding the energon/ sibling) is
        # one level up.
        checkpoint_root = os.path.dirname(load_dir.rstrip(os.sep))
        _record_dataloader_state_dir(checkpointing_context, checkpoint_root)
        ckpt_format = _get_checkpoint_format(checkpoint_path)
        if not rank0:
            print_rank_0(f" loading {ckpt_format} checkpoint directly from {checkpoint_path}")
        if ckpt_format == "torch_dist":
            return _load_global_dist_base_checkpoint(
                load_dir,
                ckpt_cfg,
                rank0,
                sharded_state_dict,
                iteration=None,
                release=False,
                checkpoint_path_override=checkpoint_path,
                checkpointing_context=checkpointing_context,
                pg_collection=pg_collection,
                cfg=cfg,
            )
        elif ckpt_format == "fsdp_dtensor":
            return load_fsdp_dtensor_checkpoint(
                load_dir,
                ckpt_cfg,
                rank0=rank0,
                sharded_state_dict=sharded_state_dict,
                iteration=None,
                release=False,
                checkpoint_path_override=checkpoint_path,
                checkpointing_context=checkpointing_context,
                cfg=cfg,
            )
        else:
            raise NotImplementedError(f"Checkpoint format {ckpt_format} not supported")

    # Try to load non-persistent checkpoint first
    non_persistent_global_dir = ""
    non_persistent_iteration = -1
    if ignore_ckpt_step or ckpt_cfg.ckpt_step is None:
        if ckpt_cfg.non_persistent_ckpt_type == "global":
            for candidate_dir in _get_global_non_persistent_checkpoint_dirs(load_dir, ckpt_cfg):
                candidate_iteration = _get_non_persistent_iteration(candidate_dir, "global", checkpointing_context)
                if candidate_iteration > non_persistent_iteration:
                    non_persistent_global_dir = candidate_dir
                    non_persistent_iteration = candidate_iteration
        else:
            non_persistent_iteration = _get_non_persistent_iteration(
                non_persistent_global_dir, ckpt_cfg.non_persistent_ckpt_type, checkpointing_context
            )

    tracker_filename = "because load directory is not defined"
    if load_dir is not None:
        tracker_filename = get_checkpoint_train_state_filename(load_dir, prefix=TRACKER_PREFIX)
        if not file_exists(tracker_filename):
            tracker_filename = get_checkpoint_tracker_filename(load_dir)

    if non_persistent_iteration != -1:  # there is a non-persistent checkpoint
        if non_persistent_iteration >= iteration:
            dataloader_checkpoint_root = ckpt_cfg.save
            if (
                ckpt_cfg.non_persistent_ckpt_type == "global"
                and not ckpt_cfg.non_persistent_global_ckpt_dir
                and load_dir is not None
                and non_persistent_global_dir == os.path.join(load_dir, _NON_PERSISTENT_CKPT_SUBDIR)
            ):
                dataloader_checkpoint_root = load_dir
            _record_dataloader_state_dir(checkpointing_context, dataloader_checkpoint_root)
            return _load_non_persistent_base_checkpoint(
                non_persistent_global_dir,
                ckpt_cfg,
                rank0,
                sharded_state_dict,
                non_persistent_iteration,
                checkpointing_context,
                cfg=cfg,
                pg_collection=pg_collection,
            )
        else:
            print_rank_0("WARNING: non-persistent checkpoints are older than persistent checkpoint")

    # Otherwise we are dealing with global checkpoints
    # If no tracker file, return nothing
    if iteration == -1:
        if not rank0:
            print_rank_0("WARNING: could not find the metadata file {}".format(tracker_filename))
            print_rank_0("    will not load any checkpoints and will start from random")
        # Conditionally exit if checkpoint not found.
        if ckpt_cfg.exit_on_missing_checkpoint:
            print_rank_0(">> '--exit-on-missing-checkpoint' set ... exiting. <<")
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            sys.exit(1)

        return None, "", False, None

    # load_dir is already the root dir of a persistent checkpoint
    _record_dataloader_state_dir(checkpointing_context, load_dir)

    # Determine the checkpoint format from config, assert it matches auto-detected.
    checkpoint_path = get_checkpoint_name(load_dir, iteration, release)
    inferred_ckpt_format = _get_checkpoint_format(checkpoint_path)
    ckpt_format = ckpt_cfg.ckpt_format
    assert ckpt_format == inferred_ckpt_format, (
        f"Checkpoint format '{ckpt_format}' from config differs from inferred format "
        f"'{inferred_ckpt_format}' for {checkpoint_path}."
    )

    if not rank0:
        dist_infix = "distributed " if ckpt_format == "torch_dist" else ""
        if release:
            print_rank_0(f" loading release {dist_infix}checkpoint from {load_dir}")
        else:
            print_rank_0(f" loading {dist_infix}checkpoint from {load_dir} at iteration {iteration}")

    # Handle different checkpoint formats
    if ckpt_format == "torch_dist":
        return _load_global_dist_base_checkpoint(
            load_dir,
            ckpt_cfg,
            rank0,
            sharded_state_dict,
            iteration,
            release,
            checkpointing_context=checkpointing_context,
            is_megatron_mimo=is_megatron_mimo,
            pg_collection=pg_collection,
            cfg=cfg,
        )
    elif ckpt_format == "fsdp_dtensor":
        return load_fsdp_dtensor_checkpoint(
            load_dir,
            ckpt_cfg,
            rank0=rank0,
            sharded_state_dict=sharded_state_dict,
            iteration=iteration,
            release=release,
            checkpointing_context=checkpointing_context,
            cfg=cfg,
        )
    else:
        raise NotImplementedError(f"Checkpoint format {ckpt_format} not supported")


def load_fsdp_dtensor_checkpoint(
    load_dir: str,
    ckpt_cfg: CheckpointConfig,
    rank0: bool,
    sharded_state_dict: Optional[dict[str, Any]],
    iteration: Optional[int],
    release: bool = False,
    checkpoint_path_override: Optional[str] = None,
    checkpointing_context: Optional[dict[str, Any]] = None,
    cfg: Any | None = None,
) -> tuple[dict[str, Any], str, bool, CheckpointType]:
    """Load the base state dict from an FSDP DTensor checkpoint.

    This function preprocesses the state dict (handling expert parameters, SWiGLU, FP8)
    before loading from checkpoint, matching the preprocessing applied during save.

    Args:
        load_dir: Directory containing the checkpoint.
        ckpt_cfg: Checkpoint configuration.
        rank0: If True, only load rank 0 metadata.
        sharded_state_dict: State dict for distributed loading.
        iteration: The checkpoint iteration to load.
        release: Whether this is a release checkpoint.
        checkpoint_path_override: If provided, use this path directly instead of
            constructing it from ``load_dir`` / ``iteration``.
        checkpointing_context: Context for caching strategies.
        cfg: Full configuration object (needed for preprocessing).

    Returns:
        Tuple of (state_dict, checkpoint_name, release, ckpt_type).
    """
    if rank0:
        # For rank 0, return empty state dict (no common metadata for fsdp_dtensor)
        checkpoint_name = (
            checkpoint_path_override
            if checkpoint_path_override is not None
            else get_checkpoint_name(load_dir, iteration, release)
        )
        return {}, checkpoint_name, release, CheckpointType.FSDP_DTENSOR

    if not HAVE_MEGATRON_FSDP:
        raise RuntimeError("Megatron FSDP is required but not available for loading FSDP DTensor checkpoints.")

    if sharded_state_dict is None:
        raise RuntimeError("sharded_state_dict is required for FSDP DTensor checkpoint loading.")

    # Save raw copies of model and optimizer state dicts before preprocessing
    # These will be restored after loading to preserve the original structure
    state_dict = sharded_state_dict
    raw_optimizer_state_dict = state_dict["optimizer"].copy() if "optimizer" in state_dict else None
    raw_model_state_dict = state_dict["model"].copy() if "model" in state_dict else None

    # Extract model reference and preprocess state dict for loading
    # This applies the same transformations (expert parameter reindexing, SWiGLU, FP8)
    # that were applied during save, ensuring keys match
    model = state_dict.pop("_model")
    state_dict = preprocess_fsdp_dtensor_state_dict(cfg, state_dict, model[0])

    checkpoint_name = (
        checkpoint_path_override
        if checkpoint_path_override is not None
        else get_checkpoint_name(load_dir, iteration, release)
    )

    fs_storage_reader = _get_filesystem_reader(checkpoint_name)

    # Configure partial loading based on strict_fsdp_dtensor_load setting
    allow_partial_load = not getattr(ckpt_cfg, "strict_fsdp_dtensor_load", False)
    if allow_partial_load:
        state_dict_metadata = fs_storage_reader.read_metadata().state_dict_metadata
        rank = torch.distributed.get_rank()
        import time as _time

        _time.sleep(rank * 0.001)  # Prevent log overlap across ranks
        print_diff_in_state_dicts(state_dict_metadata, state_dict)
        # A partial load silently skips model weights the checkpoint does not have, leaving
        # them at their initialized values. Report that, unless this is a finetune where
        # loading only part of the model is the intent.
        if validate_fsdp_dtensor_model_load is not None and not getattr(ckpt_cfg, "finetune", False):
            validate_fsdp_dtensor_model_load(
                state_dict_metadata,
                state_dict,
                checkpoint_name,
                strict=ckpt_cfg.dist_ckpt_strictness,
            )

    planner = torch.distributed.checkpoint.default_planner.DefaultLoadPlanner(allow_partial_load=allow_partial_load)
    torch.distributed.checkpoint.load_state_dict(
        state_dict=state_dict,
        storage_reader=fs_storage_reader,
        planner=planner,
    )

    # Restore raw state dicts to maintain original structure for the rest of the load process
    if raw_optimizer_state_dict is not None:
        state_dict["optimizer"] = raw_optimizer_state_dict

    if raw_model_state_dict is not None:
        state_dict["model"] = raw_model_state_dict

    return state_dict, checkpoint_name, release, CheckpointType.FSDP_DTENSOR


def _has_distributed_optimizer(optimizer: MegatronOptimizer | None) -> bool:
    """Find tensor-sharded DistributedOptimizer leaves inside optimizer wrappers."""
    if isinstance(optimizer, DistributedOptimizer):
        return True
    if not isinstance(optimizer, MegatronOptimizer):
        return False
    return any(_has_distributed_optimizer(child) for child in getattr(optimizer, "chained_optimizers", ()))


def _uses_distributed_optimizer(config: Any, optimizer: MegatronOptimizer | None) -> bool:
    """Combine declared LayerWise mode with the constructed optimizer tree."""
    return uses_distributed_optimizer(config) or _has_distributed_optimizer(optimizer)


def _has_distributed_optimizer_state(state: object) -> bool:
    """Detect saved tensor-sharded state, including nested optimizer chains."""
    if isinstance(state, dict):
        # DistOpt keeps this discriminator in common state, outside sharded tensors.
        return "param_state_sharding_type" in state or any(
            _has_distributed_optimizer_state(value) for value in state.values()
        )
    if isinstance(state, (list, tuple)):
        return any(_has_distributed_optimizer_state(value) for value in state)
    return False


def _build_sharded_state_dict_metadata(use_distributed_optimizer: bool, cfg: CheckpointConfig) -> dict:
    """Builds metadata used for sharded_state_dict versioning.

    The whole content metadata is passed to ``shared_state_dict`` model and optimizer methods
    and therefore affects only the logic behind sharded_state_dict creation.
    The content metadata should be minimalistic, ideally flat (or with a single nesting level)
    and with semantically meaningful flag names (e.g. `distrib_optim_sharding_type`).
    In particular, a simple integer (or SemVer) versioning flag (e.g. `metadata['version'] = 3.4`)
    is discouraged, because the metadata serves for all models and optimizers and it's practically
    impossible to enforce a linearly increasing versioning for this whole space.

    Args:
        use_distributed_optimizer: Whether to use distributed optimizer.
        cfg: CheckpointConfig.
    """
    metadata = {}
    if use_distributed_optimizer and cfg.ckpt_format == "fsdp_dtensor":
        metadata["distrib_optim_sharding_type"] = "fsdp_dtensor"

    if use_distributed_optimizer and cfg.ckpt_format != "fsdp_dtensor":
        if cfg.dist_ckpt_optim_fully_reshardable:
            metadata["distrib_optim_sharding_type"] = "fully_reshardable"
            metadata["distrib_optim_fully_reshardable_mem_efficient"] = (
                cfg.distrib_optim_fully_reshardable_mem_efficient
            )
        else:
            metadata["distrib_optim_sharding_type"] = "dp_reshardable"

    metadata["singleton_local_shards"] = False
    metadata["chained_optim_avoid_prefix"] = True
    return metadata


def _checkpoint_dp_cp_group(pg_collection: ProcessGroupCollection) -> torch.distributed.ProcessGroup:
    """Return the DP x CP group that sharded-checkpoint ``replica_id`` must be derived from.

    ``pg_collection.dp_cp`` deliberately EXCLUDES the GTP weight-rematerialization axis -- it is
    the *replicate* group, used for gradient all-reduce and optimizer-state sharding. Checkpoint
    ``replica_id`` needs the opposite: the gtp_remat-INCLUSIVE ``dp_cp_gtp_remat`` group. A tensor
    that is not GTP-sharded (a norm weight, a bias, an ``_extra_state`` blob) is held identically
    by every gtp_remat peer, and with the excluded group those peers all report the same DP rank,
    so each of them claims to be the main replica of the same shard. Distributed checkpointing then
    rejects the save/load with::

        CheckpointingException: Invalid sharding pattern validation. Errors: Invalid access
          pattern for ShardedTensor(key='decoder.final_layernorm.weight', ...)

    Megatron-LM's own training loop applies exactly this override before building the sharded
    state dict (see ``megatron/training/training.py``); Megatron-Bridge has its own checkpoint
    entrypoints and needs it too.

    ``dp_cp_gtp_remat`` is absent on older Megatron-Core revisions and is the same group as
    ``dp_cp`` whenever GTP is inactive, so the fallback is a no-op in both cases.
    """
    return getattr(pg_collection, "dp_cp_gtp_remat", None) or pg_collection.dp_cp


def _get_train_state_from_state_dict(state_dict: dict[str, Any]) -> TrainState:
    """Create a TrainState from the state dict from a Megatron-LM checkpoint."""
    legacy_train_state = TrainState()
    legacy_train_state.step = state_dict.get("iteration", 0)

    # Extract training progress from checkpoint args (like Megatron-LM does)
    checkpoint_args = state_dict.get("args", None)
    if checkpoint_args is not None:
        legacy_train_state.consumed_train_samples = getattr(checkpoint_args, "consumed_train_samples", 0)
        legacy_train_state.skipped_train_samples = getattr(checkpoint_args, "skipped_train_samples", 0)
        legacy_train_state.consumed_valid_samples = getattr(checkpoint_args, "consumed_valid_samples", 0)
    else:
        # Fallback if args not found
        legacy_train_state.consumed_train_samples = 0
        legacy_train_state.skipped_train_samples = 0
        legacy_train_state.consumed_valid_samples = 0

    # Extract floating point operations count from state_dict (like Megatron-LM does)
    legacy_train_state.floating_point_operations_so_far = state_dict.get("num_floating_point_operations_so_far", 0)
    legacy_train_state.do_train = False
    legacy_train_state.do_valid = False
    legacy_train_state.do_test = False
    return legacy_train_state
