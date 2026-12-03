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
"""Logits-loss gate: losses run with ``return_logits=True`` score token ids from the raw logits.

With ``forward_backward(return_logits=True)`` the loss method receives this rank's differentiable logits
(``ModelOutput.logits``, ``[1, T_local, V / tp]``) instead of target logprobs. The gate's losses turn
them into logprobs at chosen token ids with ``VocabParallelLogProbs`` below (chunked, and aware of a
vocabulary split over tensor-parallel ranks) and are compared with the engine's plain cross entropy on
one trainable engine whose weights never change (no optimizer step):

- ``logits_cross_entropy`` scores ``target_ids``: its loss sum and its gradient buffers must match the
  plain cross entropy (the recipe's kernel).
- ``split_cross_entropy`` also scores candidate ids the Datums carry as a ``[T, K]`` ``loss_inputs``
  tensor (slot 0 holds the target id, the last slot repeats slot 1, the others are seeded random ids)
  and writes the cross entropy across them: 0.25 on the target, 0.75 on slot 0, +0.5 on slot 1 and
  -0.5 on its repeat, which cancel. It must match as well.
- ``second_slot_nll`` trains on slot 1 alone and must give a different gradient, so the comparison is
  not vacuous.

Gradients match within ``--grad-tolerance``; two plain cross-entropy calls give the noise floor.

``VocabParallelLogProbs`` is adapted from ``_VocabParallelSelectiveLogProbs`` in Megatron-LM
(https://github.com/NVIDIA/Megatron-LM, ``megatron/rl/rl_utils.py`` at revision
9fdc9f7e1fc78463e3e8882d492fd36d4083a5e9, BSD 3-Clause, Copyright NVIDIA CORPORATION), which scores one
id per position. This version scores K ids per position and always returns FP32.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace

import torch
from score_packed_parquet import packs_to_datums

import megatron.bridge.engine.recipes as recipes
from megatron.bridge.engine import Datum, ModelOutput, PreparedMicrobatch, TrainingEngine
from megatron.bridge.utils.common_utils import print_rank_0


logger = logging.getLogger(__name__)

CANDIDATES_KEY = "candidate_token_ids"  # a [T, K] int64 custom loss input, as an adapter would carry it
_CHUNK_BYTES = 512 * 2**20  # bound on the FP32 temporaries of one chunk of positions


class VocabParallelLogProbs(torch.autograd.Function):
    """``log_softmax(logits)[..., token_ids]`` without a full-vocabulary FP32 copy of the logits.

    Call ``VocabParallelLogProbs.apply(logits, token_ids, tp_group, chunk_tokens, owns_logits)``:

    - ``logits``: ``[..., V / tp]``, this TP rank's slice of the vocabulary (rank ``r`` holds ids
      ``[r * V / tp, (r + 1) * V / tp)``).
    - ``token_ids``: ``[..., K]`` int64 ids in ``[0, V)``, the same on every TP rank; an id may repeat.
    - ``tp_group``: the process group the vocabulary is split over, ``None`` for a single rank.
    - ``chunk_tokens``: positions per chunk, ``None`` to derive it from ``_CHUNK_BYTES``.
    - ``owns_logits``: nothing else reads ``logits`` after this call, so the backward may write the
      gradient into their memory.

    Returns FP32 ``[..., K]``, identical on every TP rank. The softmax normalizer is computed in FP32,
    one chunk of positions at a time; the backward recomputes the softmax the same way.
    """

    @staticmethod
    def forward(ctx, logits, token_ids, tp_group, chunk_tokens, owns_logits):
        """Score the ids; keep the logits and one normalizer per position for the backward."""
        vocab_local = logits.size(-1)
        logits_2d = logits.reshape(-1, vocab_local)
        n = logits_2d.size(0)
        ids = token_ids.reshape(n, -1)

        if tp_group is not None and torch.distributed.is_initialized():
            tp_rank = torch.distributed.get_rank(tp_group)
            tp_world = torch.distributed.get_world_size(tp_group)
        else:
            tp_rank, tp_world = 0, 1

        # Ids another rank holds are read at column 0 and zeroed, so the sum over ranks is the owner's logit.
        vocab_start = tp_rank * vocab_local
        elsewhere = (ids < vocab_start) | (ids >= vocab_start + vocab_local)
        local_ids = (ids - vocab_start).masked_fill(elsewhere, 0)

        chunk = chunk_tokens or max(1, _CHUNK_BYTES // 2 // (vocab_local * 4))
        local_lse = torch.empty(n, dtype=torch.float32, device=logits.device)
        id_logits = torch.empty(ids.shape, dtype=torch.float32, device=logits.device)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            rows = logits_2d[s:e].to(torch.float32, copy=True)
            row_log_softmax = torch.nn.functional.log_softmax(rows, dim=-1)
            # This rank's log-sum-exp, read back from log_softmax at the largest logit: there it is
            # max + log(sum(exp(x - max))) with one rounding, and a -inf logit elsewhere cannot make it NaN.
            row_max, row_argmax = rows.max(dim=-1, keepdim=True)
            local_lse[s:e] = (row_max - row_log_softmax.gather(-1, row_argmax)).squeeze(-1)
            id_logits[s:e] = rows.gather(-1, local_ids[s:e])
        id_logits.masked_fill_(elsewhere, 0.0)

        if tp_world > 1:
            local_stats = torch.cat([local_lse.unsqueeze(1), id_logits], dim=1)  # [n, 1 + K]
            gathered = torch.empty(tp_world * local_stats.numel(), dtype=torch.float32, device=logits.device)
            torch.distributed.all_gather_into_tensor(gathered, local_stats.reshape(-1), group=tp_group)
            gathered = gathered.view(tp_world, n, -1)
            rank_lse = gathered[..., 0]
            rank_max = rank_lse.amax(dim=0)
            total = torch.zeros_like(rank_max)
            id_logits = torch.zeros_like(id_logits)
            for r in range(tp_world):  # a fixed order, so every rank gets the same bits
                total += (rank_lse[r] - rank_max).exp()
                id_logits += gathered[r, :, 1:]
            global_lse = rank_max + total.log()
        else:
            global_lse = local_lse

        ctx.save_for_backward(logits, global_lse, elsewhere, local_ids)
        ctx.chunk = chunk
        ctx.owns_logits = owns_logits
        return (id_logits - global_lse.unsqueeze(-1)).view(token_ids.shape)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        """``d logp[k] / d logit[j] = (j == token_ids[k]) - softmax[j]``, summed over the K ids of a position."""
        logits, global_lse, elsewhere, local_ids = ctx.saved_tensors
        vocab_local = logits.size(-1)
        logits_2d = logits.reshape(-1, vocab_local)
        n = logits_2d.size(0)

        id_grads = grad_output.reshape(n, -1).float()
        row_grads = id_grads.sum(dim=-1, keepdim=True)
        id_grads = id_grads.masked_fill(elsewhere, 0.0)

        base = logits._base
        if (
            ctx.owns_logits
            and logits.is_contiguous()
            and logits.grad_fn is not None
            and (base is None or base.grad_fn is not None)
        ):
            grad_input = logits.detach()
        else:
            grad_input = torch.empty_like(logits)
        grad_2d = grad_input.reshape(-1, vocab_local)

        for s in range(0, n, ctx.chunk):
            e = min(s + ctx.chunk, n)
            # -softmax * (sum of the position's K gradients), with softmax = exp(logit - normalizer).
            rows = logits_2d[s:e].to(torch.float32, copy=True)
            rows.sub_(global_lse[s:e].unsqueeze(-1)).exp_().mul_(row_grads[s:e]).neg_()
            # A position whose gradients sum to zero gets no softmax term, even if its softmax is not finite.
            rows.masked_fill_(row_grads[s:e] == 0, 0.0)
            # Each id adds its own gradient at its column; a repeated id adds up.
            rows.scatter_add_(1, local_ids[s:e], id_grads[s:e])
            grad_2d[s:e] = rows.to(grad_input.dtype)
        return grad_input, None, None, None, None


class LogitsGateEngine(TrainingEngine):
    """Adds the three logits losses the gate trains with."""

    def _logprobs_at(self, output: ModelOutput, token_ids: torch.Tensor) -> torch.Tensor:
        """FP32 logprobs ``[1, T_local, N]`` at ``token_ids`` ``[1, T_local, N]``, from this rank's logits."""
        tp_group = self.process_groups.tp
        logits = output.logits
        assert output.logprobs is None, "a logits loss also received target logprobs"
        assert logits.shape[:2] == token_ids.shape[:2], f"logits {tuple(logits.shape)} do not follow the token axis"
        assert logits.shape[-1] * tp_group.size() == self.recipe.model.vocab_size, "logits do not cover the vocabulary"
        assert output.vocab_start_index == tp_group.rank() * logits.shape[-1], "wrong vocabulary range"
        assert output.vocab_end_index == output.vocab_start_index + logits.shape[-1], "wrong vocabulary range"
        assert logits.dtype == torch.bfloat16, f"the logits were cast to {logits.dtype}"
        # The loss is the only reader of the logits, so the backward may write their gradient in place.
        return VocabParallelLogProbs.apply(logits, token_ids, tp_group, None, True)

    def logits_cross_entropy(self, batch: PreparedMicrobatch, output: ModelOutput) -> torch.Tensor:
        """Negative log-likelihood of the targets, from the logits."""
        logprobs = self._logprobs_at(output, batch.target_ids.unsqueeze(-1))[..., 0]
        return -logprobs[batch.active_mask].sum()

    def split_cross_entropy(self, batch: PreparedMicrobatch, output: ModelOutput) -> torch.Tensor:
        """The cross entropy, written across the target's score and three candidate slots."""
        token_ids = torch.cat([batch.target_ids.unsqueeze(-1), batch.loss_inputs[CANDIDATES_KEY]], dim=-1)
        scores = self._logprobs_at(output, token_ids)  # the target, then the K candidates
        per_token = 0.25 * scores[..., 0] + 0.75 * scores[..., 1] + 0.5 * scores[..., 2] - 0.5 * scores[..., -1]
        return -per_token[batch.active_mask].sum()

    def second_slot_nll(self, batch: PreparedMicrobatch, output: ModelOutput) -> torch.Tensor:
        """Negative log-likelihood of the random id in candidate slot 1."""
        logprobs = self._logprobs_at(output, batch.loss_inputs[CANDIDATES_KEY][..., 1:2])[..., 0]
        return -logprobs[batch.active_mask].sum()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--recipe-kwargs", default="{}")
    parser.add_argument("--overrides", default="{}", help="Recipe fields by dotted path, as JSON")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--parquet", required=True, help="Offline-packed parquet (training or validation split)")
    parser.add_argument("--num-packs", type=int, default=4)
    parser.add_argument("--num-candidates", type=int, default=16)
    parser.add_argument("--grad-tolerance", type=float, default=2e-2, help="Relative L2 gradient difference")
    return parser.parse_args()


def _with_candidates(datums: list[Datum], vocab_size: int, num_candidates: int) -> list[Datum]:
    result = []
    for index, datum in enumerate(datums):
        generator = torch.Generator().manual_seed(1000 + index)  # the same ids on every rank
        ids = torch.randint(0, vocab_size, (datum.num_tokens, num_candidates), generator=generator)
        ids[:, 0] = datum.target_ids
        ids[:, -1] = ids[:, 1]
        result.append(replace(datum, loss_inputs={CANDIDATES_KEY: ids}))
    return result


def _gradient_sample(engine: TrainingEngine, sample_size: int = 65536) -> list[torch.Tensor]:
    """A fixed strided sample of every parameter's accumulated FP32 gradient on this rank."""
    samples = []
    for chunk in engine.model:
        for parameter in chunk.parameters():
            grad = getattr(parameter, "main_grad", None)
            if grad is not None:
                flat = grad.flatten()
                samples.append(flat[:: max(1, flat.numel() // sample_size)].float().clone())
    return samples


def _relative_difference(reference: list[torch.Tensor], other: list[torch.Tensor]) -> float:
    """``|other - reference| / |reference|`` in L2 over the sampled gradients of every rank."""
    sums = torch.zeros(2, dtype=torch.float64, device="cuda")
    for a, b in zip(reference, other):
        sums[0] += (b - a).double().square().sum()
        sums[1] += a.double().square().sum()
    torch.distributed.all_reduce(sums)
    return float((sums[0] / sums[1].clamp(min=1e-300)).sqrt())


def _check_training(
    args: argparse.Namespace, engine: TrainingEngine, datums: list[Datum], scored: list[Datum]
) -> None:
    runs = [
        ("cross_entropy", datums, "cross_entropy"),
        ("cross_entropy, again", datums, "cross_entropy"),
        ("logits_cross_entropy", datums, "logits_cross_entropy"),
        ("split_cross_entropy", scored, "split_cross_entropy"),
        ("second_slot_nll", scored, "second_slot_nll"),
    ]
    losses, differences, reference, previous = [], [], None, None
    for label, data, loss_fn in runs:
        summary = engine.forward_backward(data, loss_fn=loss_fn, return_logits=loss_fn != "cross_entropy")
        sample = _gradient_sample(engine)
        engine.zero_grad()  # no optimizer step: every run sees the same weights
        reference = sample if reference is None else reference
        losses.append(summary.loss_sum)
        differences.append(_relative_difference(reference, sample))
        print_rank_0(
            f"[train] {label}: loss_sum {summary.loss_sum:.4f} tokens {summary.num_loss_tokens} "
            f"gradient difference to the first run {differences[-1]:.2e}, "
            f"to the previous run {_relative_difference(previous or sample, sample):.2e}"
        )
        previous = sample
    for index in (1, 2, 3):
        label = runs[index][0]
        assert abs(losses[index] - losses[0]) < 1e-3 * abs(losses[0]), f"{label}: loss sum {losses[index]}"
        assert differences[index] < args.grad_tolerance, f"{label}: gradients differ by {differences[index]:.2e}"
    assert differences[4] > 10 * args.grad_tolerance, "a loss on another token id gave the cross-entropy gradient"


def main() -> None:
    """Run the logits-loss checks on every rank."""
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()
    assert args.num_candidates >= 3, "the gate uses slots 0, 1 and the last one"
    recipe = getattr(recipes, args.recipe)(**json.loads(args.recipe_kwargs))
    recipes.apply_recipe_overrides(recipe, json.loads(args.overrides))
    datums = packs_to_datums(args.parquet, args.num_packs)
    scored = _with_candidates(datums, int(recipe.model.vocab_size), args.num_candidates)
    print_rank_0(f"[data] {len(datums)} datums, {sum(d.num_tokens for d in datums):,} tokens")

    engine = LogitsGateEngine.from_recipe(recipe, checkpoint_path=args.checkpoint, trainable=True)
    print_rank_0(f"[engine] built; parallel_info={engine.parallel_info}")
    _check_training(args, engine, datums, scored)
    engine.close()
    torch.distributed.barrier()
    print_rank_0("LOGITS LOSS GATE PASSED")
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
