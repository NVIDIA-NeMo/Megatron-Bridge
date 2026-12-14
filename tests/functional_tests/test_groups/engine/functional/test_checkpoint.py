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
"""``save_state`` / ``load_state`` and ``export``, for full-weight, MXFP8 and LoRA engines."""

import os
import shutil

import pytest

from megatron.bridge.engine import AdamParams, LoraConfig
from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks
from tests.functional_tests.test_groups.engine.functional.reduced import MXFP8, SEQ_LENGTH, VOCAB_SIZE


pytestmark = pytest.mark.layouts("base", "vpp2")

LORA = LoraConfig(rank=8, alpha=16.0)
ADAM = AdamParams(learning_rate=2e-5, weight_decay=0.1)

VARIANTS = [
    pytest.param({}, None, id="full_weights"),
    pytest.param({"overrides": MXFP8}, None, id="mxfp8", marks=pytest.mark.layouts("base")),
    pytest.param({}, LORA, id="lora"),
]


def _update(engine, step: int) -> tuple[float, float]:
    """One update on the packs of ``step``; returns the loss per token and the gradient norm."""
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE, seed=step)
    summary = engine.forward_backward(datums)
    result = engine.optim_step(ADAM)
    assert result["update_successful"]
    return summary.loss_sum / summary.num_loss_tokens, result["grad_norm"]


@pytest.mark.parametrize("variant, lora", VARIANTS)
def test_resumed_run_continues_like_the_uninterrupted_one(
    make_recipe, build, work_dir, layout, request, variant, lora
):
    """``load_state`` into a fresh engine restores everything an update depends on: weights, optimizer
    state, the update count and the caller's state.

    One engine runs four updates and saves after the second. A fresh engine loads the checkpoint and runs
    updates three and four on the same data: losses, gradient norms and final weights must match.
    """
    root = os.path.join(work_dir, f"state-{layout}-{request.node.callspec.id}")
    checks.on_rank0(lambda: shutil.rmtree(root, ignore_errors=True))
    first = build(make_recipe(**variant), checks.PackReplayEngine, lora=lora)
    uninterrupted = []
    for step in (1, 2, 3, 4):
        uninterrupted.append(_update(first, step))
        if step == 2:
            first.save_state(root, user_state={"consumed_steps": step})

    resumed = build(make_recipe(**variant), checks.PackReplayEngine, lora=lora)
    assert resumed.load_state(root) == {"consumed_steps": 2}
    assert resumed.step == 2
    for step in (3, 4):
        loss, grad_norm = _update(resumed, step)
        reference_loss, reference_norm = uninterrupted[step - 1]
        print_rank_0(
            f"[resume] step {step}: loss {loss:.6f} vs {reference_loss:.6f}, "
            f"gradient norm {grad_norm:.6f} vs {reference_norm:.6f}"
        )
        assert abs(loss - reference_loss) / reference_loss < 1e-4
        assert abs(grad_norm - reference_norm) / reference_norm < 1e-3
    _, changed = checks.update_difference(checks.master_params(first), checks.master_params(resumed), lr=2e-5)
    print_rank_0(f"[resume] {changed:.3e} of the weights differ after step 4")
    assert changed < 1e-4


@pytest.mark.layouts("base")
@pytest.mark.parametrize("lora", [None, LORA], ids=["full_weights", "lora"])
def test_load_restores_the_newest_save_of_a_root(make_recipe, build, work_dir, layout, request, lora):
    """``load_state`` reads the root's newest checkpoint each time, also when the same engine has already
    loaded an older checkpoint of that root (a job that saves, loads and saves again to one directory)."""
    root = os.path.join(work_dir, f"newest-{layout}-{request.node.callspec.id}")
    checks.on_rank0(lambda: shutil.rmtree(root, ignore_errors=True))
    engine = build(make_recipe(), checks.PackReplayEngine, lora=lora)
    _update(engine, 1)
    engine.save_state(root, user_state={"consumed_steps": 1})
    assert engine.load_state(root) == {"consumed_steps": 1}
    _update(engine, 2)
    engine.save_state(root, user_state={"consumed_steps": 2})

    assert engine.load_state(root) == {"consumed_steps": 2}
    assert engine.step == 2


@pytest.mark.parametrize("lora", [None, LORA], ids=["full_weights", "lora"])
def test_export_stream_equals_export_directory(make_recipe, build, work_dir, hf_dir, layout, request, lora):
    """``export`` gives the same trained weights under the same names as an HF directory and as a stream of
    ``(name, tensor)`` pairs (how an inference server gets refreshed weights without a file).

    A LoRA engine exports the merged weights, and the adapters alone in the PEFT layout.
    """
    root = os.path.join(work_dir, f"export-{layout}-{request.node.callspec.id}")
    checks.on_rank0(lambda: shutil.rmtree(root, ignore_errors=True))
    engine = build(make_recipe(), lora=lora)
    _update(engine, 1)

    merged = checks.export_difference(engine, os.path.join(root, "model"))
    print_rank_0(f"[export] {merged}")
    assert merged["streamed"] > 0
    assert merged["streamed"] == merged["in_directory"]
    assert not merged["missing"]
    assert merged["max_diff"] == 0.0

    if lora is not None:
        adapters = checks.adapter_export_difference(engine, os.path.join(root, "adapter"), hf_dir)
        print_rank_0(f"[export] adapters: {adapters}")
        assert adapters["streamed"] > 0
        assert not adapters["repeated"]
        assert not adapters["only_in_stream"] and not adapters["only_in_file"]
        assert adapters["max_diff"] == 0.0
