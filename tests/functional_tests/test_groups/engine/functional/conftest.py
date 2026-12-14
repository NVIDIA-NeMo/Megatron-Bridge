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
"""Fixtures of the functional tests: one parallel layout per pytest run, on the reduced model.

Run the tests once per layout, on 4 GPUs, with the same ``--engine-work-dir``, "base" first::

    python -m torch.distributed.run --nproc_per_node=4 -m pytest \
        tests/functional_tests/test_groups/engine/functional --engine-layout=base --engine-work-dir=<dir>

The work directory holds what the runs share: the reduced HF config, the checkpoint with the random
weights every engine starts from (written by the first run), and the scores and updates the "base" run
saves for the other layouts to compare with.
"""

import functools
import json
import os
import tempfile

import pytest
import torch

from megatron.bridge.engine import TrainingEngine
from tests.functional_tests.test_groups.engine.functional.reduced import HF_CONFIG, LAYOUTS, reduced_recipe


DEFAULT_WORK_DIR = os.path.join(tempfile.gettempdir(), "engine-functional-tests")


def pytest_addoption(parser):
    """Add the layout and work-directory options (known only when pytest is given this directory)."""
    parser.addoption("--engine-layout", default="base", choices=sorted(LAYOUTS), help="Parallel layout of this run")
    parser.addoption(
        "--engine-work-dir",
        default=DEFAULT_WORK_DIR,
        help="Directory shared by the ranks and by the runs of all layouts",
    )


def pytest_configure(config):
    """Register the marker that names the layouts a test runs on."""
    config.addinivalue_line("markers", "layouts(*names): run the test only on these parallel layouts")


def pytest_collection_modifyitems(config, items):
    """Keep the tests of this run's layout. A test without the marker runs on every layout; with several
    markers (module, function, parameter set) the layout has to be in each."""
    layout = config.getoption("engine_layout", "base")
    kept, dropped = [], []
    for item in items:
        selected = all(layout in marker.args for marker in item.iter_markers("layouts"))
        (kept if selected else dropped).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept


@pytest.fixture(scope="session")
def layout(request) -> str:
    """Name of this run's parallel layout."""
    return request.config.getoption("engine_layout", "base")


@pytest.fixture(scope="session")
def work_dir(request) -> str:
    """Directory shared by the ranks and by the runs of all layouts."""
    path = request.config.getoption("engine_work_dir", DEFAULT_WORK_DIR)
    os.makedirs(os.path.join(path, "reference"), exist_ok=True)
    return path


@pytest.fixture(scope="session")
def hf_dir(work_dir) -> str:
    """HF directory with the reduced model's config. The ``checkpoint`` fixture adds weights for ``export``."""
    path = os.path.join(work_dir, "hf-config")
    os.makedirs(path, exist_ok=True)
    # Every rank writes the same file; the rename keeps a reader from seeing half of it.
    partial = os.path.join(path, f"config.json.{os.getpid()}")
    with open(partial, "w") as handle:
        json.dump(HF_CONFIG, handle, indent=2)
    os.replace(partial, os.path.join(path, "config.json"))
    return path


@pytest.fixture(scope="session")
def make_recipe(layout, hf_dir):
    """``make_recipe(**variant)``: the reduced recipe in this run's layout (arguments of ``reduced_recipe``)."""
    return functools.partial(reduced_recipe, layout, hf_dir)


def _write_hf_weights(hf_dir: str) -> None:
    """Add randomly initialized HF weights to ``hf_dir``. ``export`` reads the weight names and shapes of
    the HF layout from them; their values are never used.

    The HF model class has no MTP head, but the checkpoint layout has one: its tensors are added here, the
    MTP layer as a copy of a full-attention layer (the layout that stores the MTP experts packed).
    """
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(hf_dir)
    state = dict(AutoModelForCausalLM.from_config(config).state_dict())
    attention_layer = f"model.layers.{config.layer_types.index('full_attention')}."
    for name, tensor in list(state.items()):
        if name.startswith(attention_layer):
            state["mtp.layers.0." + name[len(attention_layer) :]] = tensor.clone()
    state["mtp.fc.weight"] = torch.zeros(config.hidden_size, 2 * config.hidden_size)
    for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
        state[f"mtp.{name}.weight"] = torch.ones(config.hidden_size)
    state = {name: tensor.to(torch.bfloat16).contiguous() for name, tensor in state.items()}
    save_file(state, os.path.join(hf_dir, "model.safetensors"))


@pytest.fixture(scope="session")
def checkpoint(work_dir, hf_dir, make_recipe) -> str:
    """Megatron checkpoint with the random weights every engine of every layout starts from.

    The first run that finds none builds an engine with the model's own initialization and saves it;
    rank 0 then completes the HF directory for ``export``. All ranks take the same branch: the marker
    file is written only after the collective save.
    """
    path = os.path.join(work_dir, "checkpoint")
    marker = os.path.join(path, "COMPLETE")
    if not os.path.exists(marker):
        engine = TrainingEngine.from_recipe(make_recipe(), trainable=True, spawn_async_save_worker=False)
        engine.save_state(path)
        engine.close()
        torch.distributed.barrier()
        if torch.distributed.get_rank() == 0:
            _write_hf_weights(hf_dir)
            open(marker, "w").close()
        torch.distributed.barrier()
    return path


@pytest.fixture
def build(checkpoint):
    """``build(recipe, engine_class=TrainingEngine, **from_recipe_arguments)``: an engine on the shared
    checkpoint, closed when the test ends."""
    engines = []

    def _build(recipe, engine_class=TrainingEngine, **kwargs):
        kwargs.setdefault("spawn_async_save_worker", False)
        engine = engine_class.from_recipe(recipe, checkpoint_path=checkpoint, **kwargs)
        engines.append(engine)
        return engine

    yield _build
    for engine in engines:
        if not engine.closed:
            engine.close()
