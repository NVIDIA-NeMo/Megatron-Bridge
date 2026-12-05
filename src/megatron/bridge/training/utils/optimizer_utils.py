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

"""Resolve optimizer distribution independently of model and training setup."""

from megatron.core.optimizer import OptimizerConfig
from megatron.core.optimizer.emerging_optimizers import _EMERGING_OPTIMIZERS


def uses_layer_wise_optimizer(config: OptimizerConfig) -> bool:
    """Return whether optimizer state is distributed by whole parameter tensors."""
    return config.use_layer_wise_distributed_optimizer or config.optimizer.startswith("dist_")


def mcore_layer_wise_layout_kwargs(use_layer_wise_param_layout: bool) -> dict[str, str | bool]:
    """Return the layout keyword accepted by the installed MCore revision.

    MCore changed its builder and DDP APIs together with OptimizerConfig from a
    boolean to ``layer_wise_param_layout`` in Megatron-LM PR #8919. Bridge's main
    and release pins currently straddle that change. Keep the public Bridge
    boolean option, translating only when calling MCore.
    """
    if "layer_wise_param_layout" in OptimizerConfig.__dataclass_fields__:
        return {"layer_wise_param_layout": "padded" if use_layer_wise_param_layout else "compact"}
    return {"use_layer_wise_param_layout": use_layer_wise_param_layout}


def uses_padded_layer_wise_layout(config: OptimizerConfig) -> bool:
    """Read Bridge's boolean option or a native MCore config's layout choice."""
    if hasattr(config, "use_layer_wise_param_layout"):
        return config.use_layer_wise_param_layout
    return getattr(config, "layer_wise_param_layout", "compact") == "padded"


def uses_distributed_optimizer(config: OptimizerConfig) -> bool:
    """Return whether either distributed optimizer implementation is requested."""
    return config.use_distributed_optimizer or uses_layer_wise_optimizer(config)


def normalize_optimizer_config(config: OptimizerConfig, *, ddp_use_distributed_optimizer: bool = False) -> None:
    """Resolve legacy aliases and distributed requests before model construction.

    Emerging optimizers use layer-wise distribution, while Adam and SGD use
    the ordinary distributed optimizer. Match Core's command-line normalization
    for programmatically constructed Bridge configurations as well.
    """
    optimizer_name = config.optimizer
    if optimizer_name.startswith("dist_"):
        optimizer_name = optimizer_name.removeprefix("dist_")
        config.optimizer = optimizer_name
        config.use_layer_wise_distributed_optimizer = True
    if optimizer_name in ("adam", "sgd"):
        if config.use_layer_wise_distributed_optimizer:
            raise ValueError("Layer-wise distribution requires an emerging optimizer such as muon, not Adam or SGD.")
        return

    if optimizer_name not in _EMERGING_OPTIMIZERS:
        supported = ", ".join(sorted(_EMERGING_OPTIMIZERS))
        raise ValueError(f"Unsupported optimizer {optimizer_name!r}. Supported emerging optimizers: {supported}.")

    if config.use_distributed_optimizer or ddp_use_distributed_optimizer:
        config.use_layer_wise_distributed_optimizer = True
    if config.use_layer_wise_distributed_optimizer:
        config.use_distributed_optimizer = False
        if hasattr(config, "layer_wise_param_layout") and hasattr(config, "use_layer_wise_param_layout"):
            # Bridge keeps its existing boolean option. Match the new MCore
            # optimizer's layout to the translated builder/DDP argument.
            config.layer_wise_param_layout = "padded" if config.use_layer_wise_param_layout else "compact"
        if config.overlap_param_gather_with_optimizer_step:
            raise ValueError("Layer-wise optimizers do not support overlap_param_gather_with_optimizer_step.")
