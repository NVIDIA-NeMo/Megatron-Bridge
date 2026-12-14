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
"""RL on the commented-copy task: long prompts and short responses, vllm colocated with the engines.

Without options the loop is ``grpo_vllm.py``'s GRPO (refresh vllm, offload the policy, sample, score,
normalize within each group, train with PPO-clip and truncated importance sampling) on another task, with
rollout routing replay on (``--no-router-replay`` turns it off). Every sequence is
about ``--prompt-tokens`` long, so the policy trains at the recipe's full context, while generation stays
short because the length is in the prompt. The reward is the density of an exact copy (``env/commented_copy.py``):
an exact copy needs the model to read a function from deep inside the prompt, and density, the amount of
comments up to a bounded target, is what the reward asks for beyond the prompt's request, so it climbs
with training and then stays.
Prompts are generated per round from ``--seed`` and the prompt index, so no dataset is read.

With routing replay the policy replays the experts vllm routed every token to. Two optional features turn
the loop into PPO with the engines of ``ppo_vllm.py``, each taking its turn on the GPUs: ``--kl-beta`` (a
frozen reference engine scores the samples, with the same routing, for a KL penalty) and ``--critic`` (a
value-head engine supplies the baseline of the advantages and is trained on the round's samples).
"""

import argparse
import importlib.metadata
import json
import logging
import os
import time

import megatron.core
import torch
import transformer_engine
from env.commented_copy import CopyPrompt, build_prompt, score, token_credits
from env.dapo_math import Sample, group_advantages, to_datum
from grpo_vllm import (
    RunLogger,
    build_engine,
    out_of_wall_time,
    resume_round,
    save_round,
    summarize_samples,
    train_round,
)
from ppo_vllm import critic_round
from transformers import AutoTokenizer
from vllm_utils.vllm_rollout import VllmRollout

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
    parser.add_argument(
        "--router-replay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Rollout routing replay: vllm returns each token's experts, and the policy and the reference replay "
        "them (recipe router_replay=True; the critic keeps its own routing). On by default; a model without "
        "MoE layers needs --no-router-replay",
    )
    parser.add_argument(
        "--kl-beta",
        type=float,
        default=0.0,
        help="Weight of the KL penalty against a frozen reference engine, which is built from --checkpoint and "
        "scores every round's samples (0: no reference engine)",
    )
    parser.add_argument(
        "--critic",
        action="store_true",
        help="Build a value-head engine: it predicts each response's reward (its density with --line-credit), its "
        "estimate replaces the batch mean as the baseline of the advantages, and it is trained every round",
    )
    parser.add_argument("--critic-lr", type=float, default=1e-5)
    parser.add_argument("--value-clip", type=float, default=0.5)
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
    parser.add_argument(
        "--require-resume",
        action="store_true",
        help="Pass criterion: at least one job of the run continued from a saved state",
    )
    # Pass criteria of the run summary (E2E_RL_TEST.md, 4.3); set them per recipe.
    parser.add_argument("--min-prompt-fill", type=float, default=0.93, help="Lowest prompt_fill_min that passes")
    parser.add_argument("--min-reward-hill", type=float, default=0.2, help="Lowest reward_hill that passes")
    parser.add_argument("--min-accuracy-end", type=float, default=0.8, help="Lowest accuracy_end_mean that passes")
    parser.add_argument("--min-reward-end", type=float, default=0.5, help="Lowest reward_end_min that passes")
    parser.add_argument(
        "--max-logprob-diff", type=float, default=0.1, help="Highest train_vs_vllm_abs_logprob_diff_max that passes"
    )
    # build_engine reads these; this example trains the full weights.
    parser.set_defaults(lora_rank=0, lora_alpha=64.0)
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


def copy_credits(sample: Sample, tokenizer) -> torch.Tensor | None:
    """The copy credit of every input position of one sample, ``[T]``: -1 on the tokens of a code line that
    is not the copy, 1 on the tokens of a copied line, 0 elsewhere (the prompt, comments, blank lines, the
    fence). ``None`` when the response has no valid code to credit; it then keeps one advantage throughout.
    """
    pieces = tokenizer.batch_decode([[token] for token in sample.response_ids])
    credits = token_credits(sample.text, sample.prompt.target_source, pieces)
    if credits is None:
        return None
    length = len(sample.prompt.prompt_ids) + len(credits) - 1
    positions = torch.zeros(length, dtype=torch.int64)
    positions[length - len(credits) :] = torch.tensor(credits)
    return positions


def line_advantages(
    sample: Sample, credits: torch.Tensor, advantages: torch.Tensor, *, credit: float, copied: str = "zero"
) -> torch.Tensor:
    """``advantages`` (``[T]``, per token) with the tokens of code lines replaced.

    Tokens of a code line that is not the copy get ``-credit``; tokens of a copied line get 0, the sample's
    advantage, ``+credit`` times the sample's density, or ``+credit`` (``copied``: zero, response, density,
    credit); every other token keeps the advantage it has: the response's, or the critic's estimate.
    """
    on_copied = {
        "zero": 0.0,
        "response": sample.advantage,
        "density": credit * sample.extras["density"],
        "credit": credit,
    }[copied]
    wrong_line = torch.full_like(advantages, -credit)
    copied_line = torch.full_like(advantages, on_copied)
    return torch.where(credits < 0, wrong_line, torch.where(credits > 0, copied_line, advantages))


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
    """``grpo_vllm.rollout_round`` with the commented-copy reward; ``eval_prompts`` may be empty.

    Returns the samples and the round's rollout statistics: the held-out set's under ``eval_*``, the time
    of each step, and the GPU memory free once the policy is on the host (this rank's).
    """
    start = time.perf_counter()
    rollout.refresh_from(policy)
    refreshed = time.perf_counter()
    policy.cpu()
    offloaded = time.perf_counter()
    free_bytes = torch.cuda.mem_get_info()[0]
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
    stats = {
        "refit_seconds": refreshed - start,
        "policy_cpu_seconds": offloaded - refreshed,
        "generate_seconds": time.perf_counter() - offloaded,
        "gpu_free_after_offload_gib": free_bytes / 2**30,
    }
    for sample in samples + held_out:
        sample.reward = score(sample, comment_ratio=args.comment_ratio)
    for sample in held_out:
        sample.routed_experts = None  # the held-out set is only scored
    # Batch baseline: one group over the whole round. Every prompt is the same task at the same length, so
    # the other prompts' rewards are a fair baseline and a prompt needs only one response.
    group_size = len(samples) if args.batch_baseline else args.group_size
    if args.line_credit:
        density_advantages(samples, group_size=group_size)
    else:
        group_advantages(samples, group_size=group_size)
    if responses_path:
        write_responses(responses_path, samples, held_out)
    if held_out:
        stats.update({f"eval_{k}": v for k, v in summarize(held_out).items()})
    return samples, stats


def run_summary(history: list[dict], args: argparse.Namespace) -> dict:
    """The numbers the test is judged by, from the round lines of the whole run (``E2E_RL_TEST.md``, 4.3).

    "Start" is the first 4 rounds and "end" the last 8. ``failed_criteria`` names the pass criteria the
    run misses, against the thresholds in ``args``; a run of fewer than 12 rounds (``--rounds``) is not
    judged, because its start and end overlap.
    """
    rewards = [stats["reward_mean"] for stats in history]
    start, end = rewards[:4], rewards[-8:]
    summary = {
        "rounds_logged": len(history),
        "skipped_updates_total": sum(stats["skipped_updates"] for stats in history),
        "prompt_fill_min": min(stats["prompt_tokens_mean"] for stats in history) / args.prompt_tokens,
        "fidelity_first_round": history[0]["fidelity_mean"],
        "reward_start_mean": sum(start) / len(start),
        "reward_end_mean": sum(end) / len(end),
        "reward_hill": sum(end) / len(end) - sum(start) / len(start),
        "reward_end_min": min(end),
        "accuracy_end_mean": sum(stats["accuracy"] for stats in history[-8:]) / len(end),
        "train_vs_vllm_abs_logprob_diff_max": max(stats["train_vs_vllm_abs_logprob_diff"] for stats in history),
        "round_seconds_mean": sum(stats["round_seconds"] for stats in history) / len(history),
    }
    # Rounds logged before the metric existed have none.
    for name in ("refit_seconds", "policy_tflops_per_gpu", "policy_step_tflops_per_gpu"):
        values = [stats[name] for stats in history if name in stats]
        if values:
            summary[f"{name}_mean"] = sum(values) / len(values)
    if args.kl_beta > 0.0:
        summary["kl_per_token_first_round"] = history[0]["kl_per_token"]
        summary["kl_per_token_max"] = max(stats["kl_per_token"] for stats in history)
    if args.critic:
        summary["value_abs_error_first_round"] = history[0]["value_abs_error"]
        summary["value_abs_error_last_round"] = history[-1]["value_abs_error"]
    # Judged on --rounds, not on the history: a run whose earlier rounds are missing fails rounds_logged.
    if args.rounds >= 12:
        criteria = {
            "rounds_logged": summary["rounds_logged"] == args.rounds,
            "skipped_updates_total": summary["skipped_updates_total"] == 0,
            "prompt_fill_min": summary["prompt_fill_min"] >= args.min_prompt_fill,
            "reward_hill": summary["reward_hill"] >= args.min_reward_hill,
            "accuracy_end_mean": summary["accuracy_end_mean"] >= args.min_accuracy_end,
            "reward_end_min": summary["reward_end_min"] >= args.min_reward_end,
            "train_vs_vllm_abs_logprob_diff_max": summary["train_vs_vllm_abs_logprob_diff_max"]
            <= args.max_logprob_diff,
        }
        if args.require_resume:
            criteria["resumed"] = any("resumed_from_round" in stats for stats in history)
        summary["failed_criteria"] = [name for name, met in criteria.items() if not met]
        summary["passed"] = not summary["failed_criteria"]
    return summary


def read_history(path: str, before_round: int) -> list[dict]:
    """The round lines an earlier job of this run wrote to ``path``, up to ``before_round`` (rank 0)."""
    if torch.distributed.get_rank() != 0 or not os.path.exists(path):
        return []
    with open(path) as lines:
        rounds = {stats["round"]: stats for stats in map(json.loads, lines)}
    return [rounds[index] for index in sorted(rounds) if index < before_round]


def write_history(path: str, history: list[dict]) -> None:
    """All round lines of the run so far, for the job that continues it and for the summary (rank 0)."""
    if torch.distributed.get_rank() != 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as out:
        for stats in history:
            out.write(json.dumps(stats) + "\n")


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO)
    args = parse_args()
    if args.group_size == 1 and not args.batch_baseline:
        raise SystemExit("--group-size 1 needs --batch-baseline: a group of one response has no advantage")
    policy = build_engine(args)
    if args.prompt_tokens + args.max_tokens > policy.recipe.model.seq_length:
        raise SystemExit("--prompt-tokens plus --max-tokens must fit the recipe's sequence length")
    hf_path, hf_revision = policy.recipe.hf_path, policy.recipe.hf_revision  # tokenizer and vllm weights
    tokenizer = AutoTokenizer.from_pretrained(hf_path, revision=hf_revision)

    def prompts_from(start: int, count: int) -> list[CopyPrompt]:
        return [
            build_prompt(i, tokenizer, prompt_tokens=args.prompt_tokens, seed=args.seed, thinking=args.thinking)
            for i in range(start, start + count)
        ]

    eval_prompts = prompts_from(EVAL_INDEX_OFFSET, args.eval_prompts) if args.eval_every > 0 else []

    policy.cpu()  # vllm measures free memory at construction; the engines take turns on the GPUs
    reference = None
    if args.kl_beta > 0.0:
        reference = build_engine(args, trainable=False)
        reference.cpu()
    critic = None
    if args.critic:
        critic = build_engine(args, output_head="value")
        critic.cpu()
    rollout = VllmRollout(
        hf_path,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.prompt_tokens + args.max_tokens + 64,
        enforce_eager=not args.vllm_cuda_graphs,
        return_routed_experts=args.router_replay,
        moe_layers=policy.router_replay_layers if args.router_replay else None,
        revision=hf_revision,
    )
    rollout.sleep()
    policy.cuda()
    engines = {"policy": policy}  # the reference never changes, so it is not saved
    if critic is not None:
        engines["critic"] = critic
    resume_start = time.perf_counter()
    first_round = resume_round(engines, args)
    resume_seconds = time.perf_counter() - resume_start
    # The round lines of the whole run are kept next to the checkpoints, so that a run split over several
    # jobs ends with one summary.
    history = read_history(os.path.join(args.resume_from, "rounds.jsonl"), first_round) if args.resume_from else []
    logger = RunLogger(args, "rl")
    setup = {
        "recipe": args.recipe or args.model,
        "seq_length": policy.recipe.model.seq_length,
        "parallel_info": policy.parallel_info,
        "router_replay": args.router_replay,
        "reference_engine": reference is not None,
        "critic_engine": critic is not None,
        "line_credit": args.line_credit,
        "first_round": first_round,
        "versions": {
            "torch": torch.__version__,
            "megatron_core": megatron.core.__version__,
            "transformer_engine": transformer_engine.__version__,
            "vllm": importlib.metadata.version("vllm"),
        },
    }
    print_rank_0("[setup] " + json.dumps(setup))

    last_round_seconds = None
    completed = True
    for round_index in range(first_round, args.rounds):
        if stop_for_wall_time(args, last_round_seconds):
            print_rank_0(f"[wall] stopping before round {round_index}; saving for the next job")
            save_round(engines, args, round_index)
            completed = False
            break
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        prompts = prompts_from(round_index * args.prompts_per_round, args.prompts_per_round)
        evaluate = args.eval_every > 0 and round_index % args.eval_every == 0
        responses_path = None
        if args.responses_dir:
            responses_path = os.path.join(args.responses_dir, f"round-{round_index:04d}.jsonl")
        samples, rollout_stats = rollout_round(
            rollout,
            policy,
            prompts,
            args,
            eval_prompts=eval_prompts if evaluate else [],
            responses_path=responses_path,
        )
        stats = {"round": round_index, "rollout_seconds": time.perf_counter() - start, **summarize(samples)}
        stats.update(rollout_stats)
        stats["sequences"] = len(samples)
        stats["loss_tokens"] = sum(len(s.response_ids) for s in samples)
        stats["lr"] = args.lr
        if args.resume_from and round_index == first_round:
            stats["resumed_from_round"] = first_round
            stats["resume_seconds"] = resume_seconds
        if args.router_replay:
            stats["routing_mib"] = sum(s.routed_experts.nbytes for s in samples) / 2**20
        credits = [copy_credits(s, tokenizer) if args.line_credit else None for s in samples]
        datums = [to_datum(s) for s in samples]

        if reference is not None:
            reference_start = time.perf_counter()
            reference.cuda()
            # With --router-replay the reference replays vllm's routing as the policy does, so the KL
            # measures the weights' drift alone. With its own routing single tokens can differ by several
            # nats before any update (a trainer on MXFP8 against vllm on BF16), and the KL term is
            # exponential in that gap.
            reference_logprobs = reference.forward_only(datums).logprobs
            reference.cpu()
            for datum, logprobs in zip(datums, reference_logprobs):
                datum.reference_logprobs = logprobs.cpu()
            stats["reference_seconds"] = time.perf_counter() - reference_start
        if critic is not None:
            # With --line-credit the response's own advantage is about its comments, so the critic
            # predicts the density; the copy is credited per line below.
            terminal = [s.extras["density"] if args.line_credit else s.reward for s in samples]
            stats.update(critic_round(critic, samples, datums, args, terminal_rewards=terminal))
        if args.line_credit:
            for sample, datum, positions in zip(samples, datums, credits):
                if positions is not None:
                    datum.advantages = line_advantages(
                        sample, positions, datum.advantages, credit=args.line_credit, copied=args.copied_lines
                    )
            stats["line_credit_samples"] = sum(positions is not None for positions in credits)
            stats["wrong_line_tokens"] = sum(int((p < 0).sum()) for p in credits if p is not None)

        cuda_start = time.perf_counter()
        policy.cuda()
        stats["policy_cuda_seconds"] = time.perf_counter() - cuda_start
        stats.update(train_round(policy, datums, args, kl_beta=args.kl_beta))
        stats["gpu_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30  # this rank's, over the round
        last_round_seconds = time.perf_counter() - start
        stats["round_seconds"] = last_round_seconds
        if args.save_every and (round_index + 1) % args.save_every == 0 and round_index + 1 < args.rounds:
            save_start = time.perf_counter()
            save_round(engines, args, round_index + 1)
            stats["save_seconds"] = time.perf_counter() - save_start
        logger.log(stats)
        history.append(stats)
        if args.save_dir:
            write_history(os.path.join(args.save_dir, "rounds.jsonl"), history)
    failed_criteria = [[]]  # judged on rank 0, which holds the history
    if completed and torch.distributed.get_rank() == 0 and history:
        summary = run_summary(history, args)
        logger.summarize(summary)
        failed_criteria = [summary.get("failed_criteria", [])]
    torch.distributed.broadcast_object_list(failed_criteria, src=0)
    logger.finish()
    for engine in (policy, reference, critic):
        if engine is not None:
            engine.close()
    if failed_criteria[0]:
        print_rank_0("RL COMMENTED COPY TEST FAILED: " + ", ".join(failed_criteria[0]))
    elif not completed:
        print_rank_0("RL COMMENTED COPY STOPPED FOR WALL TIME, NOT JUDGED: continue with --resume-from")
    elif args.rounds < 12:
        print_rank_0("RL COMMENTED COPY FINISHED, NOT JUDGED: fewer than 12 rounds")
    else:
        print_rank_0("RL COMMENTED COPY EXAMPLE PASSED")
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()
    if failed_criteria[0]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
