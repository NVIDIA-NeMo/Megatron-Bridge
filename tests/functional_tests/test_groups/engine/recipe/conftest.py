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
"""Fixtures of the recipe tests: one recipe as shipped, on its own GPU count, with its real weights.

The tests are generated for every recipe function the ``megatron.bridge.engine.recipes`` package exports,
so a new recipe is covered once it is exported there. One pytest run tests one recipe (engines in one
process must share the parallel layout); the tests of the other recipes are skipped::

    <launcher, one process per GPU of the recipe> python -m pytest \
        tests/functional_tests/test_groups/engine/recipe \
        --engine-recipe=<recipe function name> --engine-recipe-assets=<assets.json>

The assets file names what the recipe needs on this cluster::

    {"<recipe function name>": {"recipe_kwargs": {"hf_path": "..."},
                                "checkpoint": "<Megatron checkpoint>",
                                "data": "<offline-packed parquet: input_ids, loss_mask, seq_start_id>"}}
"""

import inspect
import json

import pytest

import megatron.bridge.engine.recipes as recipes
from megatron.bridge.engine import TrainingEngine
from megatron.bridge.engine.recipes import TrainingRecipe
from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks


# A recipe is a function of the recipes package that takes ``hf_path`` and returns a ``TrainingRecipe``.
RECIPE_NAMES = sorted(
    name
    for name, function in vars(recipes).items()
    if inspect.isfunction(function)
    and "hf_path" in inspect.signature(function).parameters
    and inspect.signature(function).return_annotation in ("TrainingRecipe", TrainingRecipe)
)


def pytest_addoption(parser):
    """Add the recipe and assets options (known only when pytest is given this directory)."""
    parser.addoption("--engine-recipe", default=None, choices=RECIPE_NAMES, help="The recipe this run tests")
    parser.addoption("--engine-recipe-assets", default=None, help="JSON file with each recipe's assets")


def pytest_generate_tests(metafunc):
    """One set of tests per exported recipe."""
    if "recipe_name" in metafunc.fixturenames:
        metafunc.parametrize("recipe_name", RECIPE_NAMES, scope="module")


@pytest.fixture(scope="module")
def case(request, recipe_name) -> dict:
    """The selected recipe, built with its assets: ``recipe``, ``checkpoint`` and ``data``."""
    selected = request.config.getoption("engine_recipe", None)
    assets_file = request.config.getoption("engine_recipe_assets", None)
    if selected is None or assets_file is None:
        pytest.fail("the recipe tests need --engine-recipe and --engine-recipe-assets")
    if recipe_name != selected:
        pytest.skip(f"this run tests {selected}")
    with open(assets_file) as handle:
        assets = json.load(handle)
    if recipe_name not in assets:
        pytest.fail(f"{assets_file} has no assets for {recipe_name}")
    entry = assets[recipe_name]
    recipe = getattr(recipes, recipe_name)(**entry["recipe_kwargs"])
    return {
        "recipe": recipe,
        "recipe_kwargs": entry["recipe_kwargs"],
        "registered": any(registered.name == recipe_name for registered in recipes.REGISTRY),
        "checkpoint": entry["checkpoint"],
        "data": entry["data"],
    }


@pytest.fixture(scope="module")
def engine(case):
    """The trainable engine all tests of the recipe share (one model load)."""
    engine = checks.PackReplayEngine.from_recipe(case["recipe"], checkpoint_path=case["checkpoint"], trainable=True)
    yield engine
    if not engine.closed:
        engine.close()


@pytest.fixture(scope="module")
def datums(case):
    """The Datums of the first 8 packs of the recipe's data."""
    return checks.parquet_datums(case["data"], 8)


@pytest.fixture(scope="module")
def one_call_gradients(engine, datums):
    """The gradient buffers after all packs were fed in one ``forward_backward`` call (a copy).

    Taken from the second such call. Megatron compiles its fused functions with ``torch.compile``, and the
    first training call of a process runs another compiled variant of some of them than later calls: on
    the Lightning recipe the MTP head's gradients then differ at rounding scale (1e-3 to 2e-3 of the largest
    entry; exactly 0 with ``TORCH_COMPILE_DISABLE=1``). The difference between the two calls is printed.
    """
    engine.forward_backward(datums)
    first = checks.gradient_buffers(engine, copy=True)
    engine.zero_grad()
    engine.forward_backward(datums)
    gradients = checks.gradient_buffers(engine, copy=True)
    engine.zero_grad()
    gap = checks.gradient_difference(engine, first, gradients)
    print_rank_0(f"[accumulation] the first training call and the second differ by {gap:.3e} (relative)")
    return gradients


@pytest.fixture
def build_frozen(case):
    """``build_frozen()``: a frozen engine on the recipe's checkpoint, closed when the test ends.

    A recipe in the registry is built the way a user without a recipe name builds it, by model:
    ``TrainingEngine(model, seq_length=...)`` finds the recipe from the HF config, the detected GPU
    family and the context length.
    """
    engines = []

    def _build():
        if case["registered"]:
            engine = TrainingEngine(
                case["recipe_kwargs"]["hf_path"],
                seq_length=case["recipe"].model.seq_length,
                hf_revision=case["recipe_kwargs"].get("hf_revision"),
                checkpoint_path=case["checkpoint"],
                trainable=False,
            )
        else:
            engine = TrainingEngine.from_recipe(case["recipe"], checkpoint_path=case["checkpoint"], trainable=False)
        engines.append(engine)
        return engine

    yield _build
    for engine in engines:
        if not engine.closed:
            engine.close()
