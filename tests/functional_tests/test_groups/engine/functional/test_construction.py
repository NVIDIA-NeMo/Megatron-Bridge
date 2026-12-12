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
"""Several engines in one process: RL keeps a trainable policy and a frozen reference side by side."""

from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks
from tests.functional_tests.test_groups.engine.functional.reduced import SEQ_LENGTH, VOCAB_SIZE


def test_frozen_engine_next_to_a_trainable_one(make_recipe, build):
    """Both engines load the same weights and score alike, and closing either one frees its model
    without disturbing the other."""
    datums = checks.synthetic_datums(2, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    policy = build(make_recipe(), trainable=True)
    frozen = build(make_recipe(), trainable=False)
    policy_checksum = checks.weight_checksum(policy)
    frozen_checksum = checks.weight_checksum(frozen)
    frozen_scores = frozen.forward_only(datums).logprobs
    score_gap = checks.score_difference(frozen_scores, policy.forward_only(datums).logprobs)
    print_rank_0(
        f"[construction] weight checksum: trainable {policy_checksum:.9e}, frozen {frozen_checksum:.9e}; "
        f"their scores differ by {score_gap:.3e}"
    )
    assert frozen_checksum == policy_checksum
    assert score_gap < 1e-3

    assert checks.close_and_count_survivors(policy) == 0
    assert checks.weight_checksum(frozen) == frozen_checksum
    assert checks.score_difference(frozen.forward_only(datums).logprobs, frozen_scores) == 0.0
    assert checks.close_and_count_survivors(frozen) == 0
