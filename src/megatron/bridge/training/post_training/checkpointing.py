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

"""Input/output checkpointing for ModelOpt."""

import copy
import logging
import os
from pathlib import Path

import torch


try:
    import modelopt
    import modelopt.torch.opt as mto
    import modelopt.torch.utils.distributed as mdist
    from modelopt.torch.opt.plugins.mcore_dist_checkpointing import _load_extra_state_from_sharded_checkpoint
except ImportError as e:
    raise ImportError('Required `"nvidia-modelopt[torch]"` is not installed!') from e

from megatron.core import dist_checkpointing, mpu
from megatron.core.transformer.module import MegatronModule
from megatron.core.utils import unwrap_model

from megatron.bridge.training.post_training.lsq import propagate_expert_allreduce_to_lsq_params


logger = logging.getLogger(__name__)


def _modelopt_hooks():
    """ModelOpt's Megatron checkpoint hooks, or None for a ModelOpt version without them."""
    try:
        from modelopt.torch.opt.plugins import megatron_hooks
    except ImportError:
        return None
    return megatron_hooks


def forget_modelopt_checkpoint_layout(model: list[MegatronModule]) -> None:
    """Have ``model`` save in its own layout again; call on every rank after the weight load."""
    hooks = _modelopt_hooks()
    if hooks is not None:
        hooks.forget_checkpoint_layout([chunk for chunk in model if isinstance(chunk, torch.nn.Module)])


def save_sharded_modelopt_state(
    model: list[MegatronModule], checkpoint_name: str | Path, sharded_strategy: tuple[str, int] | None = None
) -> None:
    """Save modelopt_state under ``<checkpoint_name>/modelopt_state`` in the sharded format."""
    hooks = _modelopt_hooks()
    if hooks is None:
        from modelopt.torch.opt.plugins import save_sharded_modelopt_state as save_legacy

        save_legacy(model, checkpoint_name, sharded_strategy)
        return
    if not mto.ModeloptStateManager.is_converted(model[0]):
        return
    if len(model) > 1:
        raise ValueError("sharded_modelopt_state does not support virtual pipeline parallel!")
    modelopt_checkpoint_name = f"{checkpoint_name}/modelopt_state"
    if mdist.is_master():
        os.makedirs(modelopt_checkpoint_name, exist_ok=True)
    modelopt_state = copy.deepcopy(mto.modelopt_state(model[0]))
    hooks.strip_per_module_state(modelopt_state)
    dist_checkpointing.save(modelopt_state, modelopt_checkpoint_name, sharded_strategy)


def restore_modelopt_state(model: list[MegatronModule], state_dict: dict) -> None:
    """Restore modelopt_state that MCore's ``save_modelopt_state`` put in a non-sharded state_dict."""
    for i in range(len(model)):
        key = "modelopt_state" if len(model) == 1 else f"modelopt_state_{i}"
        if key in state_dict and not mto.ModeloptStateManager.is_converted(model[i]):
            if len(model) > 1:
                mpu.set_virtual_pipeline_model_parallel_rank(i)
            model[i] = mto.restore_from_modelopt_state(model[i], state_dict[key])


def restore_sharded_modelopt_state(model: list[MegatronModule], checkpoint_path: str) -> None:
    """Restore ModelOpt state saved in legacy or current MCore checkpoint layouts.

    Args:
        model: Unwrapped model chunks to restore.
        checkpoint_path: Iteration checkpoint directory containing ``modelopt_state``.

    Raises:
        ValueError: If virtual pipeline parallelism produced multiple model chunks.
    """
    if len(model) > 1:
        raise ValueError("sharded_modelopt_state does not support virtual pipeline parallel")

    hooks = _modelopt_hooks()
    if hooks is not None:
        # Collective; call forget_modelopt_checkpoint_layout after the weight load.
        hooks.restore_sharded(model, str(checkpoint_path))
        propagate_expert_allreduce_to_lsq_params(model[0])
        return

    modelopt_state_path = os.path.join(checkpoint_path, "modelopt_state")
    if not os.path.isdir(modelopt_state_path) or mto.ModeloptStateManager.is_converted(model[0]):
        return

    modelopt_state = dist_checkpointing.load_common_state_dict(modelopt_state_path)
    logger.info(
        "Restoring NVIDIA ModelOpt checkpoint version %s with installed version %s",
        modelopt_state["modelopt_version"],
        modelopt.__version__,
    )
    model[0] = mto.restore_from_modelopt_state(model[0], modelopt_state)
    _load_extra_state_from_sharded_checkpoint(model[0], checkpoint_path, prefix="")
    # The extra-state load (re)creates LSQ scales; set their reduction group before DDP wrapping.
    propagate_expert_allreduce_to_lsq_params(model[0])


def _validate_modelopt_checkpointing(non_persistent_ckpt_type: str | None) -> None:
    """Reject checkpoint sources whose ModelOpt state cannot be selected consistently."""
    if non_persistent_ckpt_type is not None:
        raise ValueError(
            "ModelOpt checkpoint restoration is not supported with non-persistent checkpoint loading. "
            "Set checkpoint.non_persistent_ckpt_type=None."
        )


def _get_modelopt_checkpoint_path(checkpoint_path: str, ckpt_step: int | None = None) -> str:
    """Get the checkpoint iteration path to use for ModelOpt operations."""
    if not checkpoint_path or not os.path.isdir(checkpoint_path):
        return checkpoint_path

    from megatron.bridge.training.checkpointing import (
        _DIRECT_ITERATION_DIR_SENTINEL,
        _resolve_checkpoint_iteration,
    )
    from megatron.bridge.training.utils.checkpoint_utils import get_checkpoint_name

    iteration, release = _resolve_checkpoint_iteration(checkpoint_path, ckpt_step)
    if iteration == _DIRECT_ITERATION_DIR_SENTINEL:
        return checkpoint_path
    if iteration >= 0 or release:
        return get_checkpoint_name(checkpoint_path, iteration, release)

    # Check for iter_* folders
    try:
        iter_folders = [
            f
            for f in os.listdir(checkpoint_path)
            if os.path.isdir(os.path.join(checkpoint_path, f)) and f.startswith("iter_")
        ]
    except (OSError, FileNotFoundError):
        # Directory doesn't exist or can't be accessed
        return checkpoint_path

    if iter_folders:
        # Find the folder with the largest iteration number from state dict
        latest_iter_num = -1
        latest_iter_folder = None

        for folder in iter_folders:
            folder_path = os.path.join(checkpoint_path, folder)
            try:
                state_dict = dist_checkpointing.load_common_state_dict(folder_path)
                if state_dict is not None:
                    iter_num = state_dict.get("iteration", 0)
                    if iter_num > latest_iter_num:
                        latest_iter_num = iter_num
                        latest_iter_folder = folder
            except Exception:
                # Skip checkpoints that fail to load
                continue

        if latest_iter_folder is not None:
            return os.path.join(checkpoint_path, latest_iter_folder)

    return checkpoint_path  # No iteration dirs, use root


def has_modelopt_state(checkpoint_path: str, ckpt_step: int | None = None) -> bool:
    """Check if ModelOpt state exists inside the checkpoint path.

    Checks for modelopt_state in iteration directories (iter_*) or root directory.
    NOTE: Ignores distillation state which is deprecated and unused.

    Args:
        checkpoint_path: Path to the checkpoint directory.
        ckpt_step: Specific checkpoint iteration selected for native loading.

    Returns:
        True if modelopt_state folder exists and contains nontrivial state, else False.
    """
    modelopt_checkpoint_path = _get_modelopt_checkpoint_path(checkpoint_path, ckpt_step)
    modelopt_state_path = os.path.join(modelopt_checkpoint_path, "modelopt_state")
    if not os.path.isdir(modelopt_state_path):
        return False

    modelopt_state = dist_checkpointing.load_common_state_dict(modelopt_state_path)
    modes = modelopt_state["modelopt_state_dict"]
    return any(mode[0] != "kd_loss" for mode in modes)


def load_modelopt_state(
    model: list[MegatronModule],
    checkpoint_path: str,
    ckpt_step: int | None = None,
) -> None:
    """Load modelopt_state from a checkpoint.
    Args:
        model: The model to load the modelopt_state into
        checkpoint_path: Path to the checkpoint directory.
        ckpt_step: Specific checkpoint iteration selected for native loading.
    """
    modelopt_checkpoint_path = _get_modelopt_checkpoint_path(checkpoint_path, ckpt_step)
    unwrapped_model = unwrap_model(model)
    restore_sharded_modelopt_state(unwrapped_model, modelopt_checkpoint_path)
