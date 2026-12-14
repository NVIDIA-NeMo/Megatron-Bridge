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
"""A recipe as shipped is correct: no overrides, its own layout, precision and GPU count, real weights.

The tests run in file order on one trainable engine and leave it between updates (no open accumulation
window). They cover what an end-to-end run would only show as a worse reward: construction, the scoring
contract, gradient accumulation, an update, and ``cpu()`` / ``cuda()``.
"""

import pytest

from megatron.bridge.engine import AdamParams
from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks


def test_frozen_engine_next_to_the_policy(engine, build_frozen, datums, recipe_name):
    """RL keeps a trainable policy and a frozen reference in one process: both load the same weights and
    score alike, and closing the reference frees it without disturbing the policy."""
    policy_checksum = checks.weight_checksum(engine)
    frozen = build_frozen()
    frozen_checksum = checks.weight_checksum(frozen)
    scoring = datums[: len(datums) // 2]
    score_gap = checks.score_difference(frozen.forward_only(scoring).logprobs, engine.forward_only(scoring).logprobs)
    print_rank_0(
        f"[construction] weight checksum: policy {policy_checksum:.9e}, frozen {frozen_checksum:.9e}; "
        f"their scores differ by {score_gap:.3e}; parallel_info {engine.parallel_info}"
    )
    survivors = checks.close_and_count_survivors(frozen)

    assert abs(frozen_checksum - policy_checksum) <= 1e-9 * policy_checksum
    assert score_gap < 1e-3
    assert survivors == 0
    assert checks.weight_checksum(engine) == policy_checksum


def test_scoring_output(engine, datums, recipe_name):
    """Every Datum gets one logprob per token, in the caller's order, the same on every rank, whether the
    result is gathered or left on the ranks that computed it; scoring leaves the gradient buffers alone."""
    scoring = datums[: len(datums) // 2]
    info = engine.parallel_info
    gathered = engine.forward_only(scoring)
    local = engine.forward_only(scoring, gather_output=False)
    worst, positions = checks.local_output_difference(gathered, local)
    print_rank_0(
        f"[scoring] mean NLL {checks.mean_nll(scoring, gathered.logprobs):.6f}; local pieces differ by {worst:.3e}"
    )

    assert not checks.gathered_output_problems(scoring, gathered)
    assert checks.same_on_every_rank(gathered)
    assert worst < 1e-3
    assert positions == sum(datum.num_tokens for datum in scoring) * info["tp_size"] * info["pp_size"]
    assert checks.gradient_sum(engine) == 0.0


def test_scores_follow_the_caller_order(engine, datums, recipe_name):
    """With the packs held fixed, reversing the caller's list changes only the engine's bookkeeping: every
    rank runs the same rows, so each Datum must get exactly the same logprobs back."""
    scoring = datums[: len(datums) // 2]
    engine.replay_when_scoring = True
    try:
        forward = engine.forward_only(scoring).logprobs
        backward = engine.forward_only(scoring[::-1]).logprobs[::-1]
    finally:
        engine.replay_when_scoring = False
    assert checks.score_difference(forward, backward) == 0.0


@pytest.mark.xfail(
    raises=AssertionError,
    reason="scores depend on the pack a sequence is scored in; see 'Batch invariance' in the engine TODO.md",
)
def test_score_does_not_depend_on_the_input_order(engine, datums, recipe_name):
    """A Datum's logprobs are the same when the batch is scored in reversed order (the engine packs the
    reversed list differently)."""
    scoring = datums[: len(datums) // 2]
    forward = engine.forward_only(scoring).logprobs
    backward = engine.forward_only(scoring[::-1]).logprobs[::-1]
    gap = checks.score_difference(forward, backward)
    print_rank_0(f"[scoring] reversed input order changes a logprob by up to {gap:.3e}")
    assert gap < 1e-3


def test_one_call_equals_four_calls(engine, datums, one_call_gradients, recipe_name):
    """The same packs fed in one ``forward_backward`` call or in four give the same accumulated gradients."""
    outputs = [engine.forward_backward(chunk) for chunk in checks.split_by_pack(datums, 4)]
    gap = checks.gradient_difference(engine, one_call_gradients, checks.gradient_buffers(engine))
    engine.zero_grad()
    print_rank_0(f"[accumulation] gradients of 1 call and of 4 calls differ by {gap:.3e} (relative)")
    assert sum(output.num_loss_tokens for output in outputs) > 0
    # Repeated calls differ at rounding scale in a few convolution weights (Gated DeltaNet, Mamba): up to
    # 1e-4 of the largest entry on the Lightning recipe. A lost or doubled call changes gradients by order 1.
    assert gap < 5e-4


def test_move_in_an_open_window(engine, datums, one_call_gradients, build_frozen, recipe_name):
    """``cpu()`` after half of an update's calls and ``cuda()`` before the rest: the gradients of the
    earlier calls travel with the engine, and a frozen engine can use the GPUs in between.

    A recipe whose weights cannot move in an open window (MXFP8 weights gathered into the gradient
    buffer, with overlapped gathers) must refuse instead.
    """
    chunks = checks.split_by_pack(datums, 4)
    ddp = engine.recipe.ddp
    for chunk in chunks[:2]:
        engine.forward_backward(chunk)
    if getattr(ddp, "reuse_grad_buf_for_mxfp8_param_ag", False) and ddp.overlap_param_gather:
        with pytest.raises(NotImplementedError):
            engine.cpu()
        engine.zero_grad()
        return
    gap_bytes, released = checks.offload_and_measure(engine)
    with pytest.raises(RuntimeError):
        engine.forward_only(chunks[0])
    reference = build_frozen()
    reference_problems = checks.gathered_output_problems(chunks[0], reference.forward_only(chunks[0]))
    reference.close()
    engine.cuda()
    for chunk in chunks[2:]:
        engine.forward_backward(chunk)
    gap = checks.gradient_difference(engine, one_call_gradients, checks.gradient_buffers(engine))
    engine.zero_grad()
    print_rank_0(
        f"[move] cpu() released {released / 2**30:.1f} GiB per rank (accounting gap {gap_bytes} bytes); "
        f"gradients differ from the unmoved run by {gap:.3e} (relative)"
    )
    assert gap_bytes <= 0.02 * released
    assert not reference_problems
    assert gap < 1e-3


def test_update_and_idle_move(engine, datums, recipe_name):
    """An update changes the weights, and an idle engine comes back from the host with the same weights,
    master weights and optimizer state, ready for the next update. Whether updates improve the model is
    for the end-to-end test to show."""
    optimizer = engine.recipe.optimizer
    adam = AdamParams(learning_rate=optimizer.lr, weight_decay=optimizer.weight_decay)
    scoring = datums[: len(datums) // 2]
    initial = checks.state_checksums(engine)
    first = engine.forward_backward(datums)
    first_step = engine.optim_step(adam)

    # The scoring call first: with overlapped gathers its forward pass completes the new weights on every rank.
    scores = engine.forward_only(scoring).logprobs
    before = checks.state_checksums(engine)
    gap_bytes, released = checks.offload_and_measure(engine)
    engine.cuda()
    after = checks.state_checksums(engine)
    score_gap = checks.score_difference(engine.forward_only(scoring).logprobs, scores)

    second = engine.forward_backward(datums)
    second_step = engine.optim_step(adam)
    losses = [output.loss_sum / output.num_loss_tokens for output in (first, second)]
    print_rank_0(
        f"[update] loss per token {losses[0]:.6f} -> {losses[1]:.6f}; gradient norm {first_step['grad_norm']:.6f} -> "
        f"{second_step['grad_norm']:.6f}; cpu() released {released / 2**30:.1f} GiB per rank; scores differ by "
        f"{score_gap:.3e} after the move; state sums at the start {initial}, before the move {before}, after {after}"
    )
    assert first_step["update_successful"] and second_step["update_successful"]
    assert before["masters"] != initial["masters"]
    assert gap_bytes <= 0.02 * released
    assert after == before
    assert score_gap == 0.0
