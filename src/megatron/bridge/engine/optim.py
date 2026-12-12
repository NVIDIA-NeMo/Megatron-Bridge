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
"""Optimizer-step helpers: caller-supplied AdamParams, gradient scaling, single finalization, MCore step."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from megatron.core.distributed.finalize_model_grads import reset_model_temporary_tensors
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.transformer import MegatronModule
from megatron.core.utils import get_model_config

from megatron.bridge.engine.datum import AdamParams


def apply_adam_params(optimizer: Any, params: AdamParams) -> None:
    """Write lr, weight decay, betas and eps into every param group.

    Mirrors ``OptimizerParamScheduler.step``: the recipe's per-group ``lr_mult`` / ``wd_mult`` multipliers
    (for example no weight decay on biases and norms) are preserved; the schedule itself is the caller's.
    """
    for group in optimizer.param_groups:
        lr = params.learning_rate * group.get("lr_mult", 1.0)
        if isinstance(group.get("lr"), torch.Tensor):
            group["lr"].fill_(lr)
        else:
            group["lr"] = lr
        group["weight_decay"] = params.weight_decay * group.get("wd_mult", 1.0)
        if "betas" in group:
            group["betas"] = (params.beta1, params.beta2)
        if "eps" in group:
            group["eps"] = params.eps


def scale_gradients(model: list[MegatronModule], factor: float) -> None:
    """Scale every DDP gradient buffer (dense and expert) in place.

    Megatron Core takes the factor as a tensor (its gradient buffers read ``is_cuda`` and ``ndim`` from
    it); a 0-dim FP32 tensor on the gradients' device keeps the factor's precision in the multiply.
    """
    for chunk in model:
        device = next(chunk.parameters()).device
        chunk.scale_gradients(torch.tensor(factor, dtype=torch.float32, device=device))


def scale_gradient_group(model: list[MegatronModule], group: str, factor: float) -> None:
    """Scale in place the accumulated gradients of the parameters Megatron tagged ``grad_norm_group == group``.

    Megatron tags the parameters of a detached MTP head this way. ``main_grad`` is the parameter's view
    into the DDP gradient buffer, so this composes with ``scale_gradients`` in either order.
    """
    if factor == 1.0:
        return
    for chunk in model:
        for param in chunk.parameters():
            if getattr(param, "grad_norm_group", None) == group and getattr(param, "main_grad", None) is not None:
                param.main_grad.mul_(factor)


def finalize_and_step(
    model: list[MegatronModule],
    optimizer: Any,
    *,
    finalize_model_grads_func: Callable[..., None],
    scale: float | None,
    adam_params: AdamParams,
) -> tuple[bool, float | None, int | None]:
    """Normalize, finalize once, write AdamParams, and step the MCore optimizer (clipping inside).

    Args:
        model: DDP-wrapped model chunks holding the accumulated FP32 gradients.
        optimizer: The MegatronOptimizer built for the model.
        finalize_model_grads_func: Bridge's installed finalizer, called once with ``num_tokens=None`` so it
            does not divide by a token count. It runs ``finish_grad_sync`` (the synchronous DP reduce-scatter
            when ``overlap_grad_reduce`` is off; only a wait when the reductions were launched during
            backward), then the non-overlappable reductions: sequence-parallel layernorm grads over TP,
            tied embeddings across PP stages, MoE expert-bias updates and aux-loss tracker resets.
        scale: Factor applied to the gradients before finalization, or ``None`` to leave them as sums.
        adam_params: Per-step optimizer hyperparameters.

    Returns:
        ``(update_successful, grad_norm, num_zeros_in_grad)`` as returned by ``optimizer.step()``.
    """
    if scale is not None and scale != 1.0:
        scale_gradients(model, scale)
    finalize_model_grads_func(model, None)
    apply_adam_params(optimizer, adam_params)
    update_successful, grad_norm, num_zeros = optimizer.step()
    return bool(update_successful), None if grad_norm is None else float(grad_norm), num_zeros


def zero_gradients(model: list[MegatronModule], optimizer: Any | None) -> None:
    """Zero the DDP gradient buffers and the optimizer's gradient state (start of a new window).

    The MoE routers keep counts over the calls of one update (the tokens per expert behind the
    ``global_aux_loss`` load-balancing loss, for example). Megatron clears them when gradients are
    finalized; a window dropped without an update is cleared here, or its counts would change the
    gradients of the next window.

    MXFP8 weights gathered during the forward pass (``reuse_grad_buf_for_mxfp8_param_ag`` with
    ``overlap_param_gather``) use the gradient buffer for that gather, so the optimizer's weights are
    copied into the emptied buffer here, as Megatron's training loop does after zeroing. The next
    forward pass gathers them.
    """
    for chunk in model:
        if hasattr(chunk, "zero_grad_buffer"):
            chunk.zero_grad_buffer()
    reset_model_temporary_tensors(get_model_config(model[0]), model)
    if optimizer is not None:
        optimizer.zero_grad()
        for child in getattr(optimizer, "chained_optimizers", [optimizer]):
            if (
                isinstance(child, DistributedOptimizer)
                and not child.is_stub_optimizer  # a rank whose parameters are all frozen has no weights to copy
                and child.ddp_config.reuse_grad_buf_for_mxfp8_param_ag
                and child.ddp_config.overlap_param_gather
            ):
                child._copy_main_params_to_param_buffer()
