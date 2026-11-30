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

"""Selections made during one full checkpoint's forward, available again on its replay."""

from collections.abc import Callable
from contextvars import ContextVar
from typing import ParamSpec, TypeVar

from torch import Tensor, nn


_P = ParamSpec("_P")
_R = TypeVar("_R")
_Selections = dict[nn.Module, tuple[Tensor, Tensor, Tensor]]
_checkpoint_selections: ContextVar[_Selections | None] = ContextVar("ernie55_checkpoint_topk", default=None)


def current_checkpoint_topk_cache() -> _Selections | None:
    """Return this checkpoint's layer selections, or None outside an opted-in checkpoint."""
    return _checkpoint_selections.get()


def with_checkpoint_topk_cache(function: Callable[_P, _R]) -> Callable[_P, _R]:
    """Bind the same layer map to both invocations of a single reentrant checkpoint."""
    selections: _Selections = {}

    def checkpoint_call(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        token = _checkpoint_selections.set(selections)
        try:
            return function(*args, **kwargs)
        finally:
            _checkpoint_selections.reset(token)

    return checkpoint_call
