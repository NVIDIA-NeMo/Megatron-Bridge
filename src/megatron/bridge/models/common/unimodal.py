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

from megatron.training.models.dist_utils import (
    _ddp_wrap,  # noqa: F401
    _print_num_params,  # noqa: F401
    _wrap_with_mp_wrapper,  # noqa: F401
    build_virtual_pipeline_stages,  # noqa: F401
    to_empty_if_meta_device,  # noqa: F401
    unimodal_build_distributed_models,  # noqa: F401
)


def layer_wise_layout_kwargs(use_layer_wise_param_layout: bool) -> dict[str, str | bool]:
    """Translate Bridge's layout option to the installed Core builder/DDP API."""
    from megatron.core.optimizer import OptimizerConfig

    if "layer_wise_param_layout" in OptimizerConfig.__dataclass_fields__:
        return {"layer_wise_param_layout": "padded" if use_layer_wise_param_layout else "compact"}
    return {"use_layer_wise_param_layout": use_layer_wise_param_layout}
