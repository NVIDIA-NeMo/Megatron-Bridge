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
"""The RL losses, with synthetic RL fields: policy losses, the value loss, and losses on the raw logits."""

import math
from dataclasses import replace

import pytest
import torch

from megatron.bridge.engine import AdamParams, LoraConfig
from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks
from tests.functional_tests.test_groups.engine.functional.logits_losses import CANDIDATES_KEY, LogitsLossEngine
from tests.functional_tests.test_groups.engine.functional.reduced import GRADIENT_LIMIT, SEQ_LENGTH, VOCAB_SIZE


def _seeded(length: int, seed: int, *, scale: float = 1.0) -> torch.Tensor:
    return scale * torch.randn(length, generator=torch.Generator().manual_seed(seed))


@pytest.mark.layouts("base", "vpp2")
def test_policy_losses(make_recipe, build):
    """``ppo_clip`` and ``importance_sampling``: the per-token RL fields of a Datum reach the loss at the
    right tokens, the metrics are reduced over all ranks, and training computes the logprobs scoring does.

    Old and reference logprobs are the engine's own scores, so before any update the ratio is 1 everywhere.
    """
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    engine = build(make_recipe())
    for index, (datum, logprobs) in enumerate(zip(datums, engine.forward_only(datums).logprobs)):
        old = logprobs.detach().cpu().float()
        datum.old_logprobs = old
        datum.reference_logprobs = old.clone()
        datum.rollout_logprobs = old + _seeded(len(old), 7_000 + index, scale=0.5)
        datum.advantages = _seeded(len(old), 9_000 + index)
    active_tokens = sum(int(datum.loss_mask.sum()) for datum in datums)
    adam = AdamParams(learning_rate=1e-5)
    kwargs = {"clip_low": 0.2, "clip_high": 0.2, "kl_beta": 0.1, "tis_coef": 1.5}

    first = engine.forward_backward(datums, loss_fn="ppo_clip", loss_kwargs=kwargs)
    print_rank_0(f"[ppo_clip, policy == old] loss_sum {first.loss_sum:.4f} metrics {first.metrics}")
    assert math.isfinite(first.loss_sum)
    assert first.num_loss_tokens == active_tokens
    assert first.metrics["clipped_tokens"] == 0
    assert first.metrics["abs_logprob_diff_sum"] / active_tokens < 1e-2
    assert first.metrics["kl_sum"] / active_tokens < 1e-4
    assert first.metrics["tis_truncated_tokens"] > 0
    assert engine.optim_step(adam)["update_successful"]

    second = engine.forward_backward(datums, loss_fn="ppo_clip", loss_kwargs=kwargs)
    print_rank_0(f"[ppo_clip, after one update] loss_sum {second.loss_sum:.4f} metrics {second.metrics}")
    assert math.isfinite(second.loss_sum)
    assert second.metrics["abs_logprob_diff_sum"] > 0
    engine.optim_step(adam)

    third = engine.forward_backward(datums, loss_fn="importance_sampling", loss_kwargs={"tis_coef": 1.5})
    assert math.isfinite(third.loss_sum)
    assert third.num_loss_tokens == active_tokens
    assert set(third.metrics) == {"abs_logprob_diff_sum", "tis_truncated_tokens"}
    engine.optim_step(adam)


@pytest.mark.layouts("base", "vpp2")
def test_value_loss(make_recipe, build):
    """An engine built with ``output_head="value"`` scores values, and ``value_loss`` trains them toward
    the targets (here the current values plus one)."""
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    engine = build(make_recipe(), output_head="value")
    scored = engine.forward_only(datums)
    assert scored.logprobs is None and len(scored.values) == len(datums)
    for datum, values in zip(datums, scored.values):
        values = values.detach().cpu().float()
        assert values.shape == datum.target_ids.shape
        datum.loss_inputs = {"returns": values + 1.0, "old_values": values.clone()}
    active_tokens = sum(int(datum.loss_mask.sum()) for datum in datums)
    adam = AdamParams(learning_rate=1e-5)

    first = engine.forward_backward(datums)  # value_loss is the default on a value-head engine
    print_rank_0(f"[value_loss, targets = values + 1] loss_sum {first.loss_sum:.4f} metrics {first.metrics}")
    assert first.num_loss_tokens == active_tokens
    assert abs(first.loss_sum - 0.5 * active_tokens) < 1e-2 * active_tokens
    assert abs(first.metrics["value_abs_error_sum"] / active_tokens - 1.0) < 1e-2
    assert engine.optim_step(adam)["update_successful"]

    after = engine.forward_only(datums)
    shift = torch.cat(
        [
            (values.detach().cpu().float() - datum.loss_inputs["old_values"])[datum.loss_mask.bool()]
            for values, datum in zip(after.values, datums)
        ]
    )
    print_rank_0(f"[value shift] mean {shift.mean():.4f} min {shift.min():.3f} max {shift.max():.3f}")
    assert shift.mean() > 0

    clipped = engine.forward_backward(datums, loss_kwargs={"clip": 0.5})
    assert "value_clipped_tokens" in clipped.metrics
    engine.optim_step(adam)


def _gradient_samples(engine, sample_size: int = 65536) -> dict[str, list[torch.Tensor]]:
    """A fixed strided sample of every gradient buffer on this rank, for the main model and for the
    detached MTP head (the parameters Megatron tags with a gradient-norm group of their own)."""
    samples = {"main": [], "head": []}
    for chunk in engine.model:
        for parameter in chunk.parameters():
            grad = getattr(parameter, "main_grad", None)
            if grad is not None:
                flat = grad.flatten()
                part = "main" if getattr(parameter, "grad_norm_group", None) is None else "head"
                samples[part].append(flat[:: max(1, flat.numel() // sample_size)].float().clone())
    return samples


def _relative_difference(reference: list[torch.Tensor], other: list[torch.Tensor]) -> float:
    """``|other - reference| / |reference|`` in L2 over the sampled gradients of every rank."""
    sums = torch.zeros(2, dtype=torch.float64, device="cuda")
    for a, b in zip(reference, other):
        sums[0] += (b - a).double().square().sum()
        sums[1] += a.double().square().sum()
    torch.distributed.all_reduce(sums)
    return float((sums[0] / sums[1].clamp(min=1e-300)).sqrt())


@pytest.mark.layouts("base", "tp2")
def test_logits_losses(make_recipe, build):
    """With ``return_logits=True`` a loss gets the right logits (token axis, vocabulary range, BF16,
    differentiable): a cross entropy built on them trains the model like the built-in one.

    Five calls on one engine whose weights never change: the built-in cross entropy twice (the second gives
    the noise floor), the cross entropy from the logits, the same loss written across candidate ids a Datum
    carries as a ``[T, K]`` loss input, and a loss on another token id, which must give another gradient.
    """
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    with_candidates = []
    for index, datum in enumerate(datums):
        ids = torch.randint(0, VOCAB_SIZE, (datum.num_tokens, 16), generator=torch.Generator().manual_seed(index))
        ids[:, 0] = datum.target_ids
        ids[:, -1] = ids[:, 1]
        with_candidates.append(replace(datum, loss_inputs={CANDIDATES_KEY: ids}))
    engine = build(make_recipe(), LogitsLossEngine)

    runs = [
        ("cross_entropy", datums),
        ("cross_entropy", datums),
        ("logits_cross_entropy", datums),
        ("split_cross_entropy", with_candidates),
        ("second_slot_nll", with_candidates),
    ]
    losses, differences, steps, reference, previous = [], [], [], None, None
    for loss_fn, data in runs:
        summary = engine.forward_backward(data, loss_fn=loss_fn, return_logits=loss_fn != "cross_entropy")
        samples = _gradient_samples(engine)
        engine.zero_grad()  # no optimizer step: every call sees the same weights
        reference = reference or samples
        previous = previous or samples
        losses.append(summary.loss_sum)
        differences.append(_relative_difference(reference["main"], samples["main"]))
        steps.append(_relative_difference(previous["main"], samples["main"]))
        print_rank_0(
            f"[logits] {loss_fn}: loss_sum {summary.loss_sum:.4f}, main gradient difference to the first call "
            f"{differences[-1]:.2e}, to the previous call {steps[-1]:.2e}; MTP head gradient difference to the "
            f"first call {_relative_difference(reference['head'], samples['head']):.2e}"
        )
        previous = samples
    for index in (1, 2, 3):
        assert abs(losses[index] - losses[0]) < 1e-3 * abs(losses[0])
    # A repeated call gives the same gradients. Two ways of writing the same loss differ by about 1.2% on
    # this model, the two losses on the logits from each other as much as from the built-in one.
    assert differences[1] < 1e-4
    assert differences[2] < 2e-2 and differences[3] < 2e-2
    assert differences[4] > 0.2


class _PackReplayLogitsLossEngine(checks.PackReplayEngine, LogitsLossEngine):
    """The logits losses on the caller's packs, so one call and four calls run the same microbatches."""


@pytest.mark.layouts("base", "tp2")
def test_logits_loss_accumulates_over_calls(make_recipe, build):
    """A loss on the logits accumulates like the built-in one: 8 packs in one call or in four give the
    same gradients."""
    datums = checks.synthetic_datums(8, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    engine = build(make_recipe(), _PackReplayLogitsLossEngine)
    one = engine.forward_backward(datums, loss_fn="logits_cross_entropy", return_logits=True)
    one_call = checks.gradient_buffers(engine, copy=True)
    engine.zero_grad()
    four = [
        engine.forward_backward(chunk, loss_fn="logits_cross_entropy", return_logits=True)
        for chunk in checks.split_by_pack(datums, 4)
    ]
    gradient_gap = checks.gradient_difference(engine, one_call, checks.gradient_buffers(engine))
    loss_four = sum(output.loss_sum for output in four)
    print_rank_0(
        f"[logits] 1 call and 4 calls: gradients differ by {gradient_gap:.3e}, loss_sum {one.loss_sum:.4f} vs "
        f"{loss_four:.4f}"
    )
    assert one.num_loss_tokens == sum(output.num_loss_tokens for output in four)
    assert abs(loss_four - one.loss_sum) < 1e-5 * abs(one.loss_sum)
    assert gradient_gap < GRADIENT_LIMIT


@pytest.mark.layouts("base")
def test_logits_loss_with_lora(make_recipe, build):
    """On a LoRA engine a loss on the logits trains the adapters like the built-in cross entropy."""
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    engine = build(make_recipe(), LogitsLossEngine, lora=LoraConfig(rank=8, alpha=16.0))
    # One update first: lora_B starts at zero, which leaves lora_A without a gradient.
    engine.forward_backward(datums)
    assert engine.optim_step(AdamParams(learning_rate=1e-3))["update_successful"]

    built_in = engine.forward_backward(datums)
    reference = _gradient_samples(engine)
    engine.zero_grad()
    from_logits = engine.forward_backward(datums, loss_fn="logits_cross_entropy", return_logits=True)
    samples = _gradient_samples(engine)
    engine.zero_grad()
    difference = _relative_difference(reference["main"], samples["main"])
    print_rank_0(
        f"[logits] LoRA: loss_sum {built_in.loss_sum:.4f} vs {from_logits.loss_sum:.4f}, adapter gradients differ "
        f"by {difference:.2e}"
    )
    assert sum(sample.numel() for sample in reference["main"]) > 0
    assert abs(from_logits.loss_sum - built_in.loss_sum) < 1e-3 * abs(built_in.loss_sum)
    assert difference < 2e-2
