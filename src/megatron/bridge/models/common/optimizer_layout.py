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

"""Translate Bridge's layout option at the Megatron Core API boundary."""

from megatron.core.optimizer import OptimizerConfig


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
