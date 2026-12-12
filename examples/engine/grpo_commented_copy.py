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
"""GRPO on the commented-copy task: long prompts and short responses, vllm colocated with the policy engine.

The loop is ``grpo_vllm.py``'s (refresh vllm, offload the policy, sample, score, normalize within each
group, train with PPO-clip and truncated importance sampling); only the task differs. Every sequence is
about ``--prompt-tokens`` long, so the policy trains at the recipe's full context, while generation stays
short because the length is in the prompt. The reward is the density of an exact copy (``commented_copy.py``):
an exact copy needs the model to read a function from deep inside the prompt, and density, the amount of
comments up to a bounded target, is what the reward asks for beyond the prompt's request, so it climbs
with training and then stays.
Prompts are generated per round from ``--seed`` and the prompt index, so no dataset is read.
"""

import argparse
import json
import logging
import os
import time

import torch
from commented_copy import CopyPrompt, build_prompt, score, token_credits
from dapo_math import Sample, group_advantages, to_datum
from grpo_vllm import (
    RunLogger,
    build_engine,
    out_of_wall_time,
    resume_round,
    save_round,
    summarize_samples,
    train_round,
)
from transformers import AutoTokenizer
from vllm_rollout import VllmRollout

from megatron.bridge.engine import TrainingEngine
from megatron.bridge.utils.common_utils import print_rank_0


EVAL_INDEX_OFFSET = 1_000_000  # held-out prompts: indices no training round reaches


def parse_args() -> argparse.Namespace:
    """Arguments of the example; the engine, update and checkpoint ones are those of ``grpo_vllm.py``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", default=None, help="Recipe function name in megatron.bridge.engine.recipes")
    parser.add_argument("--recipe-kwargs", default="{}", help="JSON keyword arguments for --recipe")
    parser.add_argument("--model", default=None, help="HF model ID or directory; resolves the recipe (not --recipe)")
    parser.add_argument("--seq-length", type=int, default=None, help="Packed tokens per microbatch, with --model")
    parser.add_argument("--hardware", default=None, help="GPU family for --model, e.g. GB300 (default: detect)")
    parser.add_argument("--overrides", default="{}", help="Recipe fields by dotted path, as JSON")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--prompts-per-round", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument(
        "--batch-baseline",
        action="store_true",
        help="Normalize rewards over the round's whole batch instead of within each prompt's group; "
        "allows --group-size 1 (one response per prompt)",
    )
    parser.add_argument(
        "--line-credit",
        type=float,
        default=0.0,
        help="Credit the copy per line: the tokens of a code line that does not copy the requested function get "
        "the negative of this as advantage, copied lines get what --copied-lines says, and all other tokens "
        "get the response's advantage, then taken from the density alone "
        "(0: one advantage per response, from the reward)",
    )
    parser.add_argument(
        "--copied-lines",
        choices=("zero", "response", "density", "credit"),
        default="zero",
        help="With --line-credit, the advantage of the tokens of correctly copied code lines: zero, the "
        "response's advantage, +line-credit times the response's density, or +line-credit. 'credit' pays a "
        "response without comments on every token, and the policy ends up writing the bare function",
    )
    parser.add_argument("--prompt-tokens", type=int, default=128000, help="Token budget of every prompt")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max response tokens")
    parser.add_argument("--comment-ratio", type=float, default=5.0, help="Comment-to-code size that earns density 1")
    parser.add_argument("--thinking", action="store_true", help="Let the chat template turn reasoning on")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the prompt stream")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--steps-per-round", type=int, default=2)
    parser.add_argument("--calls-per-step", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--clip-low", type=float, default=0.2)
    parser.add_argument("--clip-high", type=float, default=0.28)
    parser.add_argument("--tis-coef", type=float, default=2.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--vllm-cuda-graphs", action="store_true", help="Let vllm compile and capture CUDA graphs")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--eval-every", type=int, default=0, help="Score the held-out set every N rounds (0: never)")
    parser.add_argument("--eval-prompts", type=int, default=8)
    parser.add_argument("--eval-samples", type=int, default=2, help="Samples per held-out prompt")
    parser.add_argument("--responses-dir", default=None, help="Write each round's responses here as JSONL")
    parser.add_argument("--save-every", type=int, default=0, help="save_state every N rounds (0: never)")
    parser.add_argument("--save-dir", default=None, help="Checkpoint root; one subdirectory per engine")
    parser.add_argument("--resume-from", default=None, help="Checkpoint root written by --save-dir")
    parser.add_argument(
        "--wall-seconds",
        type=float,
        default=0.0,
        help="Stop before this much wall time has passed since launch: save to --save-dir and exit (0: never)",
    )
    # build_engine reads these; this example trains the full weights with the policy's own routing.
    parser.set_defaults(lora_rank=0, lora_alpha=64.0, router_replay=False)
    return parser.parse_args()


def summarize(samples: list[Sample]) -> dict[str, float]:
    """``summarize_samples`` plus the two parts of the reward and the prompt length."""
    stats = summarize_samples(samples)
    stats["fidelity_mean"] = sum(s.extras["fidelity"] for s in samples) / len(samples)
    stats["density_mean"] = sum(s.extras["density"] for s in samples) / len(samples)
    stats["prompt_tokens_mean"] = sum(len(s.prompt.prompt_ids) for s in samples) / len(samples)
    return stats


def density_advantages(samples: list[Sample], *, group_size: int) -> None:
    """``group_advantages`` on the density instead of the reward, for ``--line-credit``.

    With the copy credited line by line, the response's own advantage is about its comments only, so a
    wrong line does not also pull down the comments around it.
    """
    for start in range(0, len(samples), group_size):
        group = samples[start : start + group_size]
        density = torch.tensor([s.extras["density"] for s in group])
        for s, advantage in zip(group, (density - density.mean()) / (density.std(unbiased=False) + 1e-6)):
            s.advantage = float(advantage)


def token_advantages(sample: Sample, tokenizer, *, credit: float, copied: str = "zero") -> torch.Tensor | None:
    """Per-token advantages of one sample for ``to_datum``.

    Tokens of a code line that is not the copy get ``-credit``; tokens of a copied line get 0, the sample's
    advantage, ``+credit`` times the sample's density, or ``+credit`` (``copied``: zero, response, density,
    credit); every other token gets the sample's advantage. ``None`` when the response has no valid code
    to credit; ``to_datum`` then spreads the sample's advantage.
    """
    pieces = tokenizer.batch_decode([[token] for token in sample.response_ids])
    credits = token_credits(sample.text, sample.prompt.target_source, pieces)
    if credits is None:
        return None
    on_copied = {
        "zero": 0.0,
        "response": sample.advantage,
        "density": credit * sample.extras["density"],
        "credit": credit,
    }[copied]
    values = [-credit if c < 0 else on_copied if c > 0 else sample.advantage for c in credits]
    length = len(sample.prompt.prompt_ids) + len(credits) - 1
    advantages = torch.zeros(length, dtype=torch.float32)
    advantages[length - len(credits) :] = torch.tensor(values)
    return advantages


def stop_for_wall_time(args: argparse.Namespace, last_round_seconds: float | None) -> bool:
    """``out_of_wall_time``, agreed across ranks.

    Each rank measures its own launch time and round time, so near the limit some ranks would stop and save
    while the others start the next round, and both sides then wait on each other until the job is killed.
    """
    if not args.wall_seconds:
        return False
    votes = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(votes, out_of_wall_time(args, last_round_seconds))
    return any(votes)


def write_responses(path: str, samples: list[Sample], held_out: list[Sample]) -> None:
    """One JSON line per response (rank 0): the text with its target and scores, to read what the policy writes."""
    if torch.distributed.get_rank() != 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as out:
        for split, group in (("train", samples), ("eval", held_out)):
            for sample in group:
                record = {
                    "split": split,
                    "prompt_index": sample.prompt.index,
                    "target_name": sample.prompt.target_name,
                    "reward": sample.reward,
                    "fidelity": sample.extras["fidelity"],
                    "density": sample.extras["density"],
                    "advantage": sample.advantage,
                    "response_tokens": len(sample.response_ids),
                    "finish_reason": sample.extras["finish_reason"],
                    "target_source": sample.prompt.target_source,
                    "text": sample.text,
                }
                out.write(json.dumps(record) + "\n")


def rollout_round(
    rollout: VllmRollout,
    policy: TrainingEngine,
    prompts: list[CopyPrompt],
    args: argparse.Namespace,
    *,
    eval_prompts: list[CopyPrompt],
    responses_path: str | None = None,
) -> tuple[list[Sample], dict[str, float]]:
    """``grpo_vllm.rollout_round`` with the commented-copy reward; ``eval_prompts`` may be empty."""
    rollout.refresh_from(policy)
    policy.cpu()
    rollout.wake_kv_cache()
    print_rank_0(f"[round] generating {args.group_size} samples for each of {len(prompts)} prompts")
    samples = rollout.generate(
        prompts, group_size=args.group_size, max_tokens=args.max_tokens, temperature=args.temperature
    )
    held_out = []
    if eval_prompts:
        print_rank_0(f"[round] scoring the held-out set: {len(eval_prompts)} prompts x {args.eval_samples}")
        held_out = rollout.generate(
            eval_prompts, group_size=args.eval_samples, max_tokens=args.max_tokens, temperature=args.temperature
        )
    rollout.sleep()
    for sample in samples + held_out:
        sample.reward = score(sample, comment_ratio=args.comment_ratio)
    # Batch baseline: one group over the whole round. Every prompt is the same task at the same length, so
    # the other prompts' rewards are a fair baseline and a prompt needs only one response.
    group_size = len(samples) if args.batch_baseline else args.group_size
    if args.line_credit:
        density_advantages(samples, group_size=group_size)
    else:
        group_advantages(samples, group_size=group_size)
    if responses_path:
        write_responses(responses_path, samples, held_out)
    return samples, {f"eval_{k}": v for k, v in summarize(held_out).items()} if held_out else {}


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    if args.group_size == 1 and not args.batch_baseline:
        raise SystemExit("--group-size 1 needs --batch-baseline: a group of one response has no advantage")
    policy = build_engine(args)
    if args.prompt_tokens + args.max_tokens > policy.recipe.model.seq_length:
        raise SystemExit("--prompt-tokens plus --max-tokens must fit the recipe's sequence length")
    hf_path = policy.recipe.hf_path  # tokenizer and vllm weights
    tokenizer = AutoTokenizer.from_pretrained(hf_path)

    def prompts_from(start: int, count: int) -> list[CopyPrompt]:
        return [
            build_prompt(i, tokenizer, prompt_tokens=args.prompt_tokens, seed=args.seed, thinking=args.thinking)
            for i in range(start, start + count)
        ]

    eval_prompts = prompts_from(EVAL_INDEX_OFFSET, args.eval_prompts) if args.eval_every > 0 else []

    policy.cpu()  # vllm measures free memory at construction
    rollout = VllmRollout(
        hf_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.prompt_tokens + args.max_tokens + 64,
        enforce_eager=not args.vllm_cuda_graphs,
    )
    rollout.sleep()
    policy.cuda()
    engines = {"policy": policy}
    first_round = resume_round(engines, args)
    logger = RunLogger(args, "grpo")
    print_rank_0("[setup] vllm asleep, policy resident; starting rounds")

    last_round_seconds = None
    for round_index in range(first_round, args.rounds):
        if stop_for_wall_time(args, last_round_seconds):
            print_rank_0(f"[wall] stopping before round {round_index}; saving for the next job")
            save_round(engines, args, round_index)
            break
        start = time.perf_counter()
        prompts = prompts_from(round_index * args.prompts_per_round, args.prompts_per_round)
        evaluate = args.eval_every > 0 and round_index % args.eval_every == 0
        responses_path = None
        if args.responses_dir:
            responses_path = os.path.join(args.responses_dir, f"round-{round_index:04d}.jsonl")
        samples, eval_stats = rollout_round(
            rollout,
            policy,
            prompts,
            args,
            eval_prompts=eval_prompts if evaluate else [],
            responses_path=responses_path,
        )
        stats = {"round": round_index, "rollout_seconds": time.perf_counter() - start, **summarize(samples)}
        stats.update(eval_stats)
        per_token = [None] * len(samples)
        if args.line_credit:
            per_token = [
                token_advantages(s, tokenizer, credit=args.line_credit, copied=args.copied_lines) for s in samples
            ]
            stats["line_credit_samples"] = sum(advantages is not None for advantages in per_token)
            stats["wrong_line_tokens"] = sum(int((a == -args.line_credit).sum()) for a in per_token if a is not None)
        datums = [to_datum(s, advantages=advantages) for s, advantages in zip(samples, per_token)]
        stats.update(train_round(policy, datums, args))
        last_round_seconds = time.perf_counter() - start
        stats["round_seconds"] = last_round_seconds
        logger.log(stats)
        if args.save_every and (round_index + 1) % args.save_every == 0 and round_index + 1 < args.rounds:
            save_round(engines, args, round_index + 1)
    logger.finish()
    policy.close()
    print_rank_0("GRPO COMMENTED COPY EXAMPLE PASSED")
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
