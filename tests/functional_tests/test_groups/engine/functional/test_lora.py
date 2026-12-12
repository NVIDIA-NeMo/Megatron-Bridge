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
"""LoRA engines: adapters train on a frozen base."""

import pytest

from megatron.bridge.engine import AdamParams, LoraConfig
from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks
from tests.functional_tests.test_groups.engine.functional.reduced import SEQ_LENGTH, VOCAB_SIZE


@pytest.mark.layouts("base", "vpp2")
def test_adapters_off_scores_the_frozen_base(make_recipe, build):
    """LoRA training leaves the base weights untouched: ``forward_only(disable_adapters=True)`` scores
    exactly what a frozen engine on the same checkpoint scores. RL uses that call to get reference
    logprobs from the policy engine without a second engine.
    """
    scoring = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    policy = build(make_recipe(), lora=LoraConfig(rank=8, alpha=16.0))

    # lora_B starts at zero, so adapters on and off agree before any update.
    on = policy.forward_only(scoring).logprobs
    off = policy.forward_only(scoring, disable_adapters=True).logprobs
    assert checks.score_difference(on, off) == 0.0

    for step in (1, 2, 3, 4):
        policy.forward_backward(checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE, seed=step))
        assert policy.optim_step(AdamParams(learning_rate=2e-5, weight_decay=0.1))["update_successful"]

    on = policy.forward_only(scoring).logprobs
    off = policy.forward_only(scoring, disable_adapters=True).logprobs
    base = build(make_recipe(), trainable=False).forward_only(scoring).logprobs
    off_gap = checks.score_difference(off, base)
    on_gap = checks.score_difference(on, base)
    print_rank_0(f"[lora] after 4 updates: adapters off vs frozen engine {off_gap:.3e}, adapters on {on_gap:.3e}")
    assert off_gap == 0.0
    assert on_gap > 0.0
