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

# Patch for https://github.com/facebookresearch/hydra/blob/main/hydra/_internal/instantiate/_instantiate2.py
# until https://github.com/facebookresearch/hydra/issues/2140 is resolved

from types import MethodType
from typing import Any, Callable

from megatron.training.config import instantiate_utils as _mcore_instantiate_utils
from megatron.training.config.instantiate_utils import (
    InstantiationException,
    InstantiationMode,  # noqa: F401  (re-exported for tests / external callers)
    TargetAllowlist,
    _call_target,  # noqa: F401  (re-exported for tests / external callers)
    _convert_node,  # noqa: F401  (re-exported for tests / external callers)
    _convert_target_to_string,  # noqa: F401  (re-exported for tests / external callers)
    _extract_pos_args,  # noqa: F401  (re-exported for tests / external callers)
    _filter_kwargs_for_target,  # noqa: F401  (re-exported for tests / external callers)
    _is_target,  # noqa: F401  (re-exported for tests / external callers)
    _Keys,  # noqa: F401  (re-exported for tests / external callers)
    _locate,  # noqa: F401  (re-exported for tests / external callers)
    _prepare_input_dict_or_list,  # noqa: F401  (re-exported for tests / external callers)
    instantiate,  # noqa: F401  (re-exported for tests / external callers)
    instantiate_node,  # noqa: F401  (re-exported for tests / external callers)
    target_allowlist,
)
from megatron.training.config.instantiate_utils import (
    _resolve_target as _mcore_resolve_target,
)


_ALLOWED_TARGET_PREFIXES: set[str] = {
    "megatron.",
    "torch.",
    "nvidia.",
    "transformers.",
    "numpy.",
    "nemo.",
}

_TARGET_ALLOWLIST_MUTATORS: tuple[str, ...] = (
    "add_prefix",
    "remove_prefix",
    "add_exact",
    "remove_exact",
    "disable",
    "enable",
)
_TARGET_ALLOWLIST_MUTATOR_FUNCTIONS = tuple(getattr(TargetAllowlist, name) for name in _TARGET_ALLOWLIST_MUTATORS)

_ALLOWED_PRIVATE_TARGETS: set[str] = {
    # Legacy Gemma 4 checkpoints serialized the block spec under its previous private name.
    "megatron.bridge.models.gemma.modeling_gemma4._gemma4_block_spec",
    # ERNIE 4.5 checkpoints imported through the provider path serialized its decoder block spec.
    "megatron.bridge.models.ernie.ernie_45_bridge._ernie45_decoder_block_spec",
    # Legacy LLaDA-1.5 provider checkpoints serialized the layer spec under its previous private name.
    "megatron.bridge.diffusion.models.llada15.llada15_provider._llada15_layer_spec",
    # PyTorch exposes torch.nn.functional.gelu as this C-extension symbol, and
    # the YAML function representer serializes it with its underlying module.
    "torch._C._nn.gelu",
}

_DISALLOWED_TARGETS: set[str] = {
    "megatron.bridge.models.conversion.auto_bridge.AutoBridge.from_auto_config",
    "megatron.bridge.models.conversion.auto_bridge.AutoBridge.from_hf_pretrained",
    "megatron.bridge.models.conversion.auto_bridge.AutoBridge.load_megatron_model",
    "megatron.bridge.models.hf_pretrained.safe_config_loader.safe_load_config_with_retry",
    "megatron.bridge.utils.import_utils.safe_import",
    "megatron.bridge.utils.import_utils.safe_import_from",
    "megatron.bridge.utils.instantiate_utils.register_allowed_target_prefix",
    "numpy.ctypeslib.load_library",
    "numpy.load",
    "torch.classes.load_library",
    "torch.ctypes.CDLL",
    "torch.ctypes.OleDLL",
    "torch.ctypes.PyDLL",
    "torch.ctypes.WinDLL",
    "torch.ctypes.cdll.LoadLibrary",
    "torch.ctypes.oledll.LoadLibrary",
    "torch.ctypes.pydll.LoadLibrary",
    "torch.ctypes.windll.LoadLibrary",
    "torch.hub.load",
    "torch.hub.load_state_dict_from_url",
    "torch.load",
    "torch.ops.load_library",
    "torch.utils.cpp_extension.load",
    "torch.utils.cpp_extension.load_inline",
    "torch.utils.model_zoo.load_url",
    "transformers.pipeline",
    *{f"megatron.bridge.utils.instantiate_utils.target_allowlist.{method}" for method in _TARGET_ALLOWLIST_MUTATORS},
    *{
        f"megatron.training.config.instantiate_utils.target_allowlist.{method}"
        for method in _TARGET_ALLOWLIST_MUTATORS
    },
}

# Resolve aliases before enforcing these entries. For example,
# ``numpy.lib.npyio.load`` is the same callable as ``numpy.load`` and
# ``torch.serialization.load`` is the same callable as ``torch.load``.
_DISALLOWED_CANONICAL_TARGETS: set[str] = {
    "numpy.load",
    # Also reject re-exports of the downloader, which can deserialize arbitrary objects.
    "torch.hub.load_state_dict_from_url",
    "torch.serialization.load",
}

_DISALLOWED_TRANSFORMERS_PREFIXES: tuple[str, ...] = (
    "transformers.dynamic_module_utils.",
    "transformers.utils.import_utils.",
    "transformers.pipelines.",
)
_DISALLOWED_TRANSFORMERS_METHODS: frozenset[str] = frozenset({"from_pretrained", "from_config"})

_DISALLOWED_CALLABLE_FIELD_NAMES: set[str] = {
    "collate_impl",
    "hf_filter_lambda",
    "preprocess_fn",
    "process_example_fn",
}


# Mirror Bridge's allowlist into the MLM `target_allowlist` singleton, which is
# the source of truth consulted by `_validate_target_prefix` below. MLM's
# default prefixes are narrower (megatron.training./megatron.core./torch./
# transformers./signal.) and would otherwise reject e.g. `megatron.bridge.*`,
# `nvidia.*`, `numpy.*`, `nemo.*`.
def _as_module_prefix(prefix: str) -> str:
    """Ensure prefix ends with '.' so allowlist matches at module boundaries."""
    return prefix if prefix.endswith(".") else prefix + "."


def _seed_allowlist() -> None:
    for prefix in _ALLOWED_TARGET_PREFIXES:
        target_allowlist.add_prefix(_as_module_prefix(prefix))


_seed_allowlist()


def register_allowed_target_prefix(prefix: str) -> None:
    """Register an additional allowed module prefix for _target_ instantiation.

    This allows extending the default allowlist for use cases that require
    instantiating classes from other packages.
    """
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError(f"Prefix must be a non-empty string, got {prefix!r}")
    _ALLOWED_TARGET_PREFIXES.add(prefix)
    # MLM's `target_allowlist` is the source of truth for `_validate_target_prefix`
    # and requires the trailing dot to match at module boundaries.
    target_allowlist.add_prefix(_as_module_prefix(prefix))


def _reject_unsafe_target_name(*, target: str, full_key: str | int) -> None:
    """Reject known unsafe target names without importing their modules."""
    field_name = full_key.rsplit(".", 1)[-1] if isinstance(full_key, str) else ""
    if field_name in _DISALLOWED_CALLABLE_FIELD_NAMES:
        raise InstantiationException(
            f"Instantiation of '{target}' is not allowed for callable config field '{full_key}'. "
            "Use a registered symbolic option or pass a Python callable from trusted application code."
        )
    if (
        target in _DISALLOWED_TARGETS
        or target.startswith(_DISALLOWED_TRANSFORMERS_PREFIXES)
        or (target.startswith("transformers.") and target.rsplit(".", 1)[-1] in _DISALLOWED_TRANSFORMERS_METHODS)
    ):
        raise InstantiationException(
            f"Instantiation of '{target}' is not allowed because it can bypass target validation."
            + (f"\nfull_key: {full_key}" if full_key else "")
        )


def _validate_target_prefix(*, target: str, full_key: str | int) -> None:
    """Validate that a _target_ string is permitted by Bridge hardening rules."""
    _reject_unsafe_target_name(target=target, full_key=full_key)
    private_segments = [segment for segment in target.split(".") if segment.startswith("_")]
    if private_segments and target not in _ALLOWED_PRIVATE_TARGETS:
        raise InstantiationException(
            f"Instantiation of '{target}' is not allowed because private target path segments are not supported: "
            f"{private_segments}." + (f"\nfull_key: {full_key}" if full_key else "")
        )
    if not target_allowlist.is_allowed(target):
        raise InstantiationException(
            f"Instantiation of '{target}' is not allowed because it is not in the allowlist. "
            f"The target must start with one of the allowed prefixes: "
            f"{sorted(target_allowlist.allowed_prefixes)}. "
            f"Use register_allowed_target_prefix() to add additional allowed prefixes."
            + (f"\nfull_key: {full_key}" if full_key else "")
        )


def _resolve_target(
    target: str | type | Callable[..., Any],
    full_key: str | int,
    check_callable: bool = True,
) -> type | Callable[..., Any] | object:
    """Resolve target string, type, or callable after Bridge validation."""
    if isinstance(target, str):
        _validate_target_prefix(target=target, full_key=full_key)
    resolved_target = _mcore_resolve_target(target, full_key, check_callable)
    if isinstance(target, str):
        # Re-exports can give the same policy object different target names.
        if (
            resolved_target is target_allowlist
            or resolved_target is TargetAllowlist
            or resolved_target is register_allowed_target_prefix
            or (isinstance(resolved_target, MethodType) and resolved_target.__self__ is target_allowlist)
            or any(resolved_target is mutator for mutator in _TARGET_ALLOWLIST_MUTATOR_FUNCTIONS)
        ):
            raise InstantiationException(
                f"Instantiation of '{target}' is not allowed because it exposes the target allowlist."
                + (f"\nfull_key: {full_key}" if full_key else "")
            )
        module = getattr(resolved_target, "__module__", None)
        qualname = getattr(resolved_target, "__qualname__", None)
        canonical_target = f"{module}.{qualname}" if isinstance(module, str) and isinstance(qualname, str) else None
        if canonical_target in _DISALLOWED_CANONICAL_TARGETS:
            raise InstantiationException(
                f"Instantiation of '{target}' is not allowed because it resolves to the unsafe target "
                f"'{canonical_target}'." + (f"\nfull_key: {full_key}" if full_key else "")
            )
        if canonical_target is not None:
            _validate_target_prefix(target=canonical_target, full_key=full_key)
    return resolved_target


_mcore_instantiate_utils._resolve_target = _resolve_target
