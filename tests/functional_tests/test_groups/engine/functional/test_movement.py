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
"""``cpu()`` / ``cuda()``: an engine leaves the GPU and returns without changing its next update."""

import pytest
import torch

from megatron.bridge.engine import AdamParams, LoraConfig
from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks
from tests.functional_tests.test_groups.engine.functional.reduced import (
    GRADIENT_LIMIT,
    MXFP8,
    OVERLAP_PARAM_GATHER,
    SEQ_LENGTH,
    VOCAB_SIZE,
)


ADAM = AdamParams(learning_rate=1e-5)


def _same_update(plain, moved) -> None:
    """Both engines hold the same accumulated gradients and take the same update from them."""
    gradient_gap = checks.gradient_difference(plain, checks.gradient_buffers(plain), checks.gradient_buffers(moved))
    step_plain, step_moved = plain.optim_step(ADAM), moved.optim_step(ADAM)
    norm_gap = abs(step_plain["grad_norm"] - step_moved["grad_norm"]) / step_plain["grad_norm"]
    _, changed = checks.update_difference(checks.master_params(plain), checks.master_params(moved), lr=1e-5)
    print_rank_0(
        f"[move] gradients differ by {gradient_gap:.3e} (relative), gradient norm by {norm_gap:.3e}, "
        f"{changed:.3e} of the weights took a different update"
    )
    assert step_plain["update_successful"] and step_moved["update_successful"]
    assert gradient_gap < GRADIENT_LIMIT
    assert norm_gap < 1e-4
    assert changed < 1e-5


def _offload(engine) -> None:
    """``cpu()``: the GPU allocation drops by what the engine reports, and the engine refuses to compute."""
    gap, released = checks.offload_and_measure(engine)
    print_rank_0(f"[move] cpu() released {released / 2**20:.0f} MiB per rank (accounting gap {gap} bytes)")
    assert engine.device == "cpu"
    assert released > 0
    assert gap <= 0.02 * released


@pytest.mark.layouts("base", "vpp2")
@pytest.mark.parametrize(
    "variant, lora",
    [
        pytest.param({}, None, id="bf16"),
        pytest.param(
            {"overrides": OVERLAP_PARAM_GATHER}, None, id="overlapped_gather", marks=pytest.mark.layouts("base")
        ),
        pytest.param({"overrides": MXFP8}, None, id="mxfp8", marks=pytest.mark.layouts("base")),
        pytest.param({}, LoraConfig(rank=8, alpha=16.0), id="lora", marks=pytest.mark.layouts("base")),
    ],
)
def test_moves_do_not_change_the_update(make_recipe, build, variant, lora):
    """RL moves the policy away while other engines use the GPUs, also in the middle of an update, so
    live gradients, weights and optimizer state must all survive.

    Two engines take the same four calls. One is moved to the host after the second call; while it is
    away a frozen reference engine is built, scores and is closed. Its update must equal the other
    engine's. Then both start from the same weights, the first makes an idle round trip, and a second
    update checks that the optimizer state survived.
    """
    recipe = make_recipe(**variant)
    datums = checks.synthetic_datums(8, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    chunks = checks.split_by_pack(datums, 4)
    plain = build(recipe, checks.PackReplayEngine, lora=lora)
    moved = build(recipe, checks.PackReplayEngine, lora=lora)
    if lora is not None:
        checks.copy_trainable_weights(plain, moved)
    assert checks.update_difference(checks.master_params(plain), checks.master_params(moved), lr=1e-5)[0] == 0.0

    for chunk in chunks:
        plain.forward_backward(chunk)
    for index, chunk in enumerate(chunks):
        moved.forward_backward(chunk)
        if index == 1:
            _offload(moved)  # open window: the gradients of the first two calls travel with the engine
            with pytest.raises(RuntimeError):
                moved.forward_only(chunk)
            reference = build(recipe, trainable=False)
            assert not checks.gathered_output_problems(chunk, reference.forward_only(chunk))
            reference.close()
            moved.cuda()
            assert moved.device == "cuda"
    _same_update(plain, moved)

    # Two engines in one process can differ at rounding scale in a few gradients, and one weight that
    # updates differently makes the next update diverge. Start the second update from the same weights;
    # the optimizer state is not copied, so it is still compared.
    with torch.no_grad():
        for master_plain, master_moved in zip(checks.master_params(plain), checks.master_params(moved)):
            master_moved.copy_(master_plain)
        for chunk_plain, chunk_moved in zip(plain.model, moved.model):
            for param_plain, param_moved in zip(chunk_plain.parameters(), chunk_moved.parameters()):
                param_moved.copy_(param_plain)
    _offload(moved)  # idle engine: nothing to keep but weights and optimizer state
    moved.cuda()
    plain.forward_backward(datums)
    moved.forward_backward(datums)
    _same_update(plain, moved)


@pytest.mark.layouts("base")
def test_mxfp8_with_overlapped_gather_refuses_a_move_in_an_open_window(make_recipe, build):
    """MXFP8 weights that are gathered into the gradient buffer cannot move while gradients are
    accumulated and gathers overlap: ``cpu()`` raises instead of losing gradients, and an idle move works."""
    overrides = {**MXFP8, **OVERLAP_PARAM_GATHER, "ddp.reuse_grad_buf_for_mxfp8_param_ag": True}
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    engine = build(make_recipe(overrides=overrides), checks.PackReplayEngine)
    engine.forward_backward(datums)
    with pytest.raises(NotImplementedError):
        engine.cpu()
    assert engine.optim_step(ADAM)["update_successful"]

    # The scoring call first: with overlapped gathers its forward pass completes the new weights on every rank.
    scores = engine.forward_only(datums).logprobs
    before = checks.state_checksums(engine)
    _offload(engine)
    engine.cuda()
    assert checks.state_checksums(engine) == before
    assert checks.score_difference(engine.forward_only(datums).logprobs, scores) == 0.0
