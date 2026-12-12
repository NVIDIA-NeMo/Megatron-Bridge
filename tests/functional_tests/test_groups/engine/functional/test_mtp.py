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
"""The detached MTP head: its loss trains the head only, and its gradient has its own divisor.

``optim_step`` reports the gradient norm of the main model (``grad_norm``) and of the head
(``mtp_grad_norm``). Each test runs one update on two engines that differ in one setting and compares
the norm that must not change. The load-balancing loss is off, so the main gradient has one source.
"""

import pytest

from megatron.bridge.engine import AdamParams, NormalizationPolicy
from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks
from tests.functional_tests.test_groups.engine.functional.reduced import SEQ_LENGTH, VOCAB_SIZE


pytestmark = pytest.mark.layouts("base")

NO_AUX_LOSS = {"model.moe_aux_loss_coeff": 0.0}


def _one_update(engine):
    """One update; returns the gradient norm of the main model and of a detached head (``None`` if coupled)."""
    engine.forward_backward(checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE))
    result = engine.optim_step(AdamParams(learning_rate=2e-5, weight_decay=0.1))
    assert result["update_successful"]
    return result["grad_norm"], result.get("mtp_grad_norm")


def test_detached_head_sends_no_gradient_into_the_main_model(make_recipe, build):
    """The main gradient equals that of a coupled head whose loss weight is zero."""
    detached = build(make_recipe(overrides=NO_AUX_LOSS), checks.PackReplayEngine)
    weightless = build(
        make_recipe(mtp_detach_heads=False, overrides={**NO_AUX_LOSS, "model.mtp_loss_scaling_factor": 0.0}),
        checks.PackReplayEngine,
    )
    main, _ = _one_update(detached)
    main_without_mtp_loss, _ = _one_update(weightless)
    print_rank_0(f"[mtp] main gradient norm: detached head {main:.6f}, no MTP loss {main_without_mtp_loss:.6f}")
    assert abs(main - main_without_mtp_loss) / main < 1e-4


def test_normalization_does_not_change_the_head_divisor(make_recipe, build):
    """``normalization`` changes what the main gradients are divided by, not the head's."""
    by_tokens = build(make_recipe(overrides=NO_AUX_LOSS), checks.PackReplayEngine)
    by_samples = build(make_recipe(overrides=NO_AUX_LOSS), checks.PackReplayEngine)
    by_samples.normalization = NormalizationPolicy.SAMPLE_MEAN
    main_tokens, head_tokens = _one_update(by_tokens)
    main_samples, head_samples = _one_update(by_samples)
    print_rank_0(
        f"[mtp] token_mean: main {main_tokens:.6f} head {head_tokens:.6f}; "
        f"sample_mean: main {main_samples:.6f} head {head_samples:.6f}"
    )
    assert abs(head_tokens - head_samples) / head_tokens < 1e-4
    assert abs(main_tokens - main_samples) / main_tokens > 1e-2


def test_target_scope_does_not_change_the_main_gradient(make_recipe, build):
    """``mtp_target_scope`` changes which positions the head's loss covers, not the main gradient."""
    primary = build(make_recipe(overrides=NO_AUX_LOSS), checks.PackReplayEngine)
    all_valid = build(make_recipe(overrides={**NO_AUX_LOSS, "mtp_target_scope": "all_valid"}), checks.PackReplayEngine)
    main_primary, head_primary = _one_update(primary)
    main_all_valid, head_all_valid = _one_update(all_valid)
    print_rank_0(
        f"[mtp] primary: main {main_primary:.6f} head {head_primary:.6f}; "
        f"all_valid: main {main_all_valid:.6f} head {head_all_valid:.6f}"
    )
    assert abs(main_primary - main_all_valid) / main_primary < 1e-4
    assert abs(head_primary - head_all_valid) / head_primary > 1e-3
