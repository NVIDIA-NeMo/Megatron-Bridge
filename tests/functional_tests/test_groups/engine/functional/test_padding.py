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
"""``pad_to_max_length``: padding a pack to the full length must not change what the model scores."""

import pytest

from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks
from tests.functional_tests.test_groups.engine.functional.reduced import SEQ_LENGTH, VOCAB_SIZE


@pytest.mark.xfail(
    raises=AssertionError,
    reason="scores depend on the pack a sequence is scored in; see 'Batch invariance' in the engine TODO.md",
)
def test_padding_does_not_change_the_scores(make_recipe, build):
    """The same Datums in the same order, scored with content-sized and with padded packs.

    Each pack holds two Datums; the padding follows the second. The report says, per position in the
    pack, how far the scores are apart and where the first differing token is.
    """
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    content_sized = build(make_recipe(pad_to_max_length=False), trainable=False).forward_only(datums).logprobs
    padded = build(make_recipe(pad_to_max_length=True), trainable=False).forward_only(datums).logprobs
    for index, (datum, plain, with_padding) in enumerate(zip(datums, content_sized, padded)):
        gap = (plain.float().cpu() - with_padding.float().cpu()).abs()
        differing = (gap >= 1e-3).nonzero().flatten()
        nonzero = gap.nonzero().flatten()
        print_rank_0(
            f"[padding] datum {index} ({'first' if index % 2 == 0 else 'last'} in its pack, {datum.num_tokens} "
            f"tokens): max difference {gap.max():.3e}; {differing.numel()} tokens differ by 1e-3 or more, the "
            f"first at {int(differing[0]) if differing.numel() else -1}; {nonzero.numel()} differ at all, the "
            f"first at {int(nonzero[0]) if nonzero.numel() else -1}"
        )
    assert checks.score_difference(content_sized, padded) < 1e-3
