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
"""Load checkpoint-format HF weights into a running vllm model in place."""

from __future__ import annotations

import functools
from collections.abc import Iterable, Set

import torch


def load_weights(
    runner,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    sharded_names: Set[str] = frozenset(),
) -> None:
    """Load ``weights`` (HF names) into ``runner``'s model, in place.

    Most layers run on the checkpoint layout, so ``model.load_weights`` copies straight into their parameters.
    Modules whose quantization method converts weights after loading (fused MoE experts, e.g. the FlashInfer
    TRTLLM block layout, and quantized linears) are rebuilt in the checkpoint layout when their first weight
    arrives, loaded by their own weight loaders, converted, and copied back into their runtime storage, which
    CUDA graphs point to. That is vllm's layerwise reload without its per-call bookkeeping (a dry run of every
    loader on meta tensors to count elements, then a replay), which dominates ``runner.reload_weights``.

    When ``sharded_names`` is provided (e.g. for TP > 1 refit), weights whose name is in ``sharded_names``
    are treated as already TP-sharded for this worker rank so vllm's linear and MoE weight loaders copy them
    directly without slicing a second time; all other weights remain checkpoint-format (unsharded).

    A converted module is finished when the weights move on to another one, so each module's weights must
    arrive together (``RefitPlan`` and Bridge's export both order them by layer); a module seen again after
    that raises.
    """
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
    from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
    from vllm.model_executor.model_loader.reload.layerwise import _copy_and_restore_kernel_tensors, get_layerwise_info
    from vllm.model_executor.model_loader.reload.meta import materialize_layer, restore_layer_on_meta
    from vllm.model_executor.model_loader.reload.utils import get_layer_params_buffers
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    model = runner.get_model()
    converted = [
        module
        for module in model.modules()
        if isinstance(method := getattr(module, "quant_method", None), FusedMoEMethodBase)
        or (isinstance(method, LinearMethodBase) and not isinstance(method, UnquantizedLinearMethod))
    ]
    current: list[torch.nn.Module] = []
    finished: set[torch.nn.Module] = set()
    # Track storage pointers alongside tensor attributes because RoutedExperts.load_weights
    # creates fresh view objects via unsqueeze(0).unbind() before invoking _load_w13/_load_w2.
    sharded_ptrs: set[int] = set()

    def tracked_weights():
        for name, tensor in weights:
            ptr = tensor.data_ptr()
            if name in sharded_names:
                tensor._refit_is_sharded = True
                sharded_ptrs.add(ptr)
            else:
                sharded_ptrs.discard(ptr)
            yield name, tensor

    def finish(module: torch.nn.Module) -> None:
        if hasattr(module, "_already_called_process_weights_after_loading"):
            delattr(module, "_already_called_process_weights_after_loading")
        module.quant_method.process_weights_after_loading(module)
        if hasattr(module, "update_param_tp_status"):
            module.update_param_tp_status()
        info = get_layerwise_info(module)
        _copy_and_restore_kernel_tensors(module, info)
        info.reset()
        finished.add(module)

    def enter(module: torch.nn.Module) -> None:
        if current and current[0] is module:
            return
        if module in finished:
            raise RuntimeError(f"{type(module).__name__}: weights arrived after the module was finished")
        if current:
            finish(current.pop())
        materialize_layer(module, get_layerwise_info(module))
        current.append(module)

    def deferred(module: torch.nn.Module, name: str, loader):
        # The meta parameters are vllm's reload metadata and come back on every call; wrap the original loader.
        loader = getattr(loader, "_deferred_from", loader)

        @functools.wraps(loader)
        def load(param, *args, **kwargs):
            enter(module)
            return loader(getattr(module, name), *args, **kwargs)

        load._deferred_from = loader
        return load

    def is_sharded(tensor: torch.Tensor | None) -> bool:
        return tensor is not None and (
            getattr(tensor, "_refit_is_sharded", False) or tensor.data_ptr() in sharded_ptrs
        )

    def sharded_linear_loader(module, orig_loader):
        # vLLM's weight_loader_v2 (BasevLLMParameter) always slices by tp_rank, whereas
        # module.weight_loader honors param.is_sharded_weight=True for pre-sharded tensors.
        v1_loader = getattr(module, "weight_loader", orig_loader)

        @functools.wraps(orig_loader)
        def load(param, loaded_weight, *args, **kwargs):
            if not is_sharded(loaded_weight):
                return orig_loader(param, loaded_weight, *args, **kwargs)
            prev = getattr(param, "is_sharded_weight", False)
            param.is_sharded_weight = True
            try:
                return v1_loader(param, loaded_weight, *args, **kwargs)
            finally:
                param.is_sharded_weight = prev

        return load

    def sharded_moe_loader(orig_fn):
        @functools.wraps(orig_fn)
        def load(*args, **kwargs):
            if is_sharded(kwargs.get("loaded_weight")):
                kwargs["load_full"] = True
            return orig_fn(*args, **kwargs)

        return load

    restorers: list[tuple[object, str, object]] = []
    with set_current_vllm_config(runner.vllm_config):
        try:
            if sharded_names:
                for module in model.modules():
                    if isinstance(module, LinearBase):
                        for param in module.parameters(recurse=False):
                            orig = getattr(param, "weight_loader", None)
                            if orig is not None:
                                restorers.append((param, "weight_loader", orig))
                                param.weight_loader = sharded_linear_loader(module, orig)
                    elif hasattr(module, "_load_w13") and hasattr(module, "_load_w2"):
                        for attr in ("_load_w13", "_load_w2"):
                            orig = getattr(module, attr)
                            restorers.append((module, attr, orig))
                            setattr(module, attr, sharded_moe_loader(orig))

            for module in converted:
                info = get_layerwise_info(module)
                info.kernel_tensors = get_layer_params_buffers(module)
                info.kernel_non_persistent_buffers = set(module._non_persistent_buffers_set)
                restore_layer_on_meta(module, info)
                for name, param in module.named_parameters(recurse=False):
                    # A parameter without a loader of its own is loaded by vllm's default one.
                    loader = getattr(param, "weight_loader", default_weight_loader)
                    param.weight_loader = deferred(module, name, loader)

            model.load_weights(tracked_weights() if sharded_names else weights)
            if current:
                finish(current.pop())
        finally:
            for obj, attr, orig in reversed(restorers):
                setattr(obj, attr, orig)
    missing = [type(module).__name__ for module in converted if module not in finished]
    if missing:
        raise RuntimeError(f"No weights arrived for {len(missing)} converted modules ({missing[0]}, ...)")
