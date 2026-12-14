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
"""Gradient accumulation: several ``forward_backward`` calls before one ``optim_step``."""

import pytest

from megatron.bridge.engine import AdamParams
from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks
from tests.functional_tests.test_groups.engine.functional.reduced import (
    GRADIENT_LIMIT,
    MXFP8,
    OVERLAP_PARAM_GATHER,
    SEQ_LENGTH,
    VOCAB_SIZE,
)


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param({}, id="bf16"),
        pytest.param({"overrides": MXFP8}, id="mxfp8", marks=pytest.mark.layouts("base")),
        pytest.param(
            {"overrides": {**MXFP8, **OVERLAP_PARAM_GATHER}},
            id="mxfp8_overlapped_gather",
            marks=pytest.mark.layouts("base"),
        ),
        pytest.param({"mtp_detach_heads": False}, id="coupled_mtp", marks=pytest.mark.layouts("base")),
    ],
)
def test_one_call_equals_four_calls(make_recipe, build, variant):
    """The same packs fed in one call or in four give the same gradients and the same update.

    RL feeds an update in chunks, so the gradients of earlier calls must survive later calls exactly. The
    gradient buffers are the decisive comparison: a first Adam step only uses the sign of the gradient.
    """
    recipe = make_recipe(**variant)
    datums = checks.synthetic_datums(8, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    adam = AdamParams(learning_rate=2e-5, weight_decay=0.1)
    one = build(recipe, checks.PackReplayEngine)
    four = build(recipe, checks.PackReplayEngine)
    assert checks.update_difference(checks.master_params(one), checks.master_params(four), lr=2e-5)[0] == 0.0

    output_one = one.forward_backward(datums)
    outputs_four = [four.forward_backward(chunk) for chunk in checks.split_by_pack(datums, 4)]
    gradient_gap = checks.gradient_difference(one, checks.gradient_buffers(one), checks.gradient_buffers(four))
    step_one = one.optim_step(adam)
    step_four = four.optim_step(adam)
    norm_gap = abs(step_one["grad_norm"] - step_four["grad_norm"]) / step_one["grad_norm"]
    _, changed = checks.update_difference(checks.master_params(one), checks.master_params(four), lr=2e-5)
    print_rank_0(
        f"[accumulation] gradients differ by {gradient_gap:.3e} (relative), gradient norm "
        f"{step_one['grad_norm']:.6f} vs {step_four['grad_norm']:.6f} ({norm_gap:.3e}), "
        f"{changed:.3e} of the weights took a different update"
    )

    assert output_one.num_loss_tokens == sum(output.num_loss_tokens for output in outputs_four)
    assert step_one["update_successful"] and step_four["update_successful"]
    assert gradient_gap < GRADIENT_LIMIT
    assert norm_gap < 1e-4
    assert changed < 1e-5


def test_dropped_window_does_not_change_the_next_one(make_recipe, build):
    """``zero_grad`` drops an update. The next one starts clean: the same call gives the same gradients
    before and after a dropped window on other data.

    The MoE routers keep counts over the calls of one update (tokens per expert, for the load-balancing
    loss), which a dropped window must not hand to the next.
    """
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    other = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE, seed=1)
    engine = build(make_recipe(), checks.PackReplayEngine)
    engine.forward_backward(datums)
    first = checks.gradient_buffers(engine, copy=True)
    engine.zero_grad()
    assert checks.gradient_sum(engine) == 0.0

    engine.forward_backward(other)
    engine.zero_grad()
    engine.forward_backward(datums)
    gradient_gap = checks.gradient_difference(engine, first, checks.gradient_buffers(engine))
    print_rank_0(
        f"[zero_grad] the same call before and after a dropped window: gradients differ by {gradient_gap:.3e}"
    )
    assert gradient_gap < GRADIENT_LIMIT
