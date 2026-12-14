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
"""``forward_only``: the scoring call RL uses for old-policy and reference logprobs."""

import os

import pytest
import torch

from tests.functional_tests.test_groups.engine import checks
from tests.functional_tests.test_groups.engine.functional.reduced import SEQ_LENGTH, VOCAB_SIZE


pytestmark = pytest.mark.parametrize("pad_to_max_length", [False, True], ids=["content_sized", "padded"])


def test_scoring_output(make_recipe, build, pad_to_max_length):
    """Every Datum gets one logprob per token, in the caller's order, the same on every rank, whether the
    result is gathered or left on the ranks that computed it."""
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    engine = build(make_recipe(pad_to_max_length=pad_to_max_length), trainable=False)
    info = engine.parallel_info

    gathered = engine.forward_only(datums)
    assert not checks.gathered_output_problems(datums, gathered)
    assert checks.same_on_every_rank(gathered)

    # Each rank's own pieces: with pipeline stages the last stage computes them and its pipeline gets a copy.
    local = engine.forward_only(datums, gather_output=False)
    worst, positions = checks.local_output_difference(gathered, local)
    assert worst < 1e-3
    assert positions == sum(datum.num_tokens for datum in datums) * info["tp_size"] * info["pp_size"]

    # broadcast_output=False leaves the result on the last pipeline stage.
    held = engine.forward_only(datums, broadcast_output=False)
    last_stage = info["pp_rank"] == info["pp_size"] - 1
    misplaced = torch.tensor(int((held is not None) != last_stage), device="cuda")
    torch.distributed.all_reduce(misplaced)
    assert misplaced.item() == 0


def test_scores_follow_the_caller_order(make_recipe, build, pad_to_max_length):
    """With the packs held fixed, reversing the caller's list changes only the engine's bookkeeping: every
    rank runs the same rows, so each Datum must get exactly the same logprobs back."""
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    engine = build(make_recipe(pad_to_max_length=pad_to_max_length), checks.PackReplayEngine, trainable=False)
    engine.replay_when_scoring = True
    forward = engine.forward_only(datums).logprobs
    backward = engine.forward_only(datums[::-1]).logprobs[::-1]
    assert checks.score_difference(forward, backward) == 0.0


@pytest.mark.xfail(
    raises=AssertionError,
    reason="scores depend on the pack a sequence is scored in; see 'Batch invariance' in the engine TODO.md",
)
def test_score_does_not_depend_on_the_input_order(make_recipe, build, pad_to_max_length):
    """A Datum's logprobs are the same when the batch is scored in reversed order (the engine packs the
    reversed list differently)."""
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    engine = build(make_recipe(pad_to_max_length=pad_to_max_length), trainable=False)
    forward = engine.forward_only(datums).logprobs
    backward = engine.forward_only(datums[::-1]).logprobs[::-1]
    assert checks.score_difference(forward, backward) < 1e-3


def test_scoring_leaves_gradients_untouched(make_recipe, build, pad_to_max_length):
    """Scoring on a trainable engine writes nothing into the gradient buffers."""
    datums = checks.synthetic_datums(2, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    engine = build(make_recipe(pad_to_max_length=pad_to_max_length), trainable=True)
    assert not checks.gathered_output_problems(datums, engine.forward_only(datums))
    assert checks.gradient_sum(engine) == 0.0


def test_scores_equal_the_base_layout(make_recipe, build, work_dir, layout, pad_to_max_length):
    """Pipeline stages and tensor parallelism change where the model runs, not what it scores.

    The "base" run saves its scores; the other layouts compare with them. Tensor parallelism changes the
    arithmetic and with it some expert choices, so its scores are close and not identical.
    """
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    engine = build(make_recipe(pad_to_max_length=pad_to_max_length), trainable=False)
    logprobs = engine.forward_only(datums).logprobs
    reference_file = os.path.join(work_dir, "reference", f"scores-padded{int(pad_to_max_length)}.pt")
    if layout == "base":
        checks.on_rank0(lambda: torch.save([values.float().cpu() for values in logprobs], reference_file))
        return
    assert os.path.exists(reference_file), "run the base layout first, with the same --engine-work-dir"
    reference = torch.load(reference_file)
    if layout == "tp2":
        assert abs(checks.mean_nll(datums, logprobs) / checks.mean_nll(datums, reference) - 1) < 5e-3
    else:
        assert checks.score_difference(logprobs, reference) < 1e-3
