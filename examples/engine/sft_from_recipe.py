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
"""SFT demo: SFT through ``TrainingEngine`` on offline-packed data, logged to W&B for the baseline comparison.

Each iteration reads ``--packs-per-step`` packed rows (in file order), expands them to Datums, runs
``forward_backward`` in ``--calls-per-step`` chunks, and calls ``optim_step`` with the learning rate from
the recipe's warmup + cosine schedule computed here (the caller owns the schedule).

``--save-at N --save-dir ROOT`` saves an engine checkpoint after step N (``--async-save`` for the
asynchronous path, waited for at the end); ``--resume-from ROOT`` restores it into a fresh engine and
continues from the next step on the next data batch. The data cursor travels as ``user_state``.
``--export-dir DIR`` exports the trained weights as an HF directory after the run; a LoRA engine exports the
merged weights there and the adapters alone, in the PEFT layout, to ``DIR-adapter``.

``PackReplayEngine`` shows how to override ``preprocess``: it keeps each original parquet pack as one
microbatch instead of letting the engine pack the Datums of a call itself.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from collections.abc import Iterator

import pyarrow.parquet as pq
import torch

import megatron.bridge.engine.recipes as recipes
from megatron.bridge.engine import AdamParams, Datum, LoraConfig, PreparedMicrobatch, TrainingEngine, check_datums
from megatron.bridge.engine.batching import assign_to_dp_ranks, filler_microbatch, pack_sequences, shard_for_cp
from megatron.bridge.engine.datum import LORA_EXPERT_ADAPTER_LAYOUTS
from megatron.bridge.utils.common_utils import print_rank_0


logger = logging.getLogger(__name__)


class PackReplayEngine(TrainingEngine):
    """Custom preprocessing: one microbatch per original parquet pack (``Datum.sample_inputs['pack']``).

    Shows the override seam: group Datums your own way, then reuse the engine's public blocks for
    materialization, DP distribution and CP sharding. The engine still validates the result.
    """

    def preprocess(self, data, *, training: bool) -> list[PreparedMicrobatch]:
        """Group by original pack, keep file order, deal to DP replicas, shard for CP."""
        datums = check_datums(data)
        by_pack: dict[int, list[int]] = {}
        for index, datum in enumerate(datums):
            by_pack.setdefault(int(datum.sample_inputs["pack"]), []).append(index)
        groups = [by_pack[key] for key in sorted(by_pack)]
        dp, cp = self.process_groups.dp, self.process_groups.cp
        device = torch.device("cuda", torch.cuda.current_device())
        microbatches = []
        seq_length = self.recipe.model.seq_length
        pad_to_max_length = self.recipe.pad_to_max_length
        filler_width = seq_length if pad_to_max_length else None
        for group in assign_to_dp_ranks(groups, dp.size())[dp.rank()]:
            if group is None:
                mb = filler_microbatch(
                    pad_multiple=self.pad_multiple,
                    device=device,
                    layout="thd",
                    width=filler_width,
                    schema_from=datums[0],
                )
            else:
                mb = pack_sequences(
                    datums,
                    group,
                    seq_length=seq_length,
                    pad_multiple=self.pad_multiple,
                    device=device,
                    pad_to_max_length=pad_to_max_length,
                )
            microbatches.append(shard_for_cp(mb, cp))
        return microbatches


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--recipe-kwargs", default="{}")
    parser.add_argument("--overrides", default="{}", help="Recipe fields by dotted path, as JSON")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--parquet", required=True, help="Offline-packed training parquet")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--packs-per-step", type=int, default=32)
    parser.add_argument("--calls-per-step", type=int, default=1)
    parser.add_argument("--max-lr", type=float, default=2e-5)
    parser.add_argument("--min-lr", type=float, default=2e-6)
    parser.add_argument("--warmup-iters", type=int, default=200)
    parser.add_argument("--decay-iters", type=int, default=300000)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--save-at", type=int, default=0, help="Save an engine checkpoint after this step (0: never)")
    parser.add_argument("--save-dir", default=None, help="Checkpoint root for --save-at")
    parser.add_argument("--async-save", action="store_true", help="Use the asynchronous save for --save-at")
    parser.add_argument("--resume-from", default=None, help="Engine checkpoint root to resume from")
    parser.add_argument("--export-dir", default=None, help="After training, export HF weights here")
    parser.add_argument(
        "--base-model-name-or-path",
        default=None,
        help="HF ID or directory of the model --checkpoint holds, recorded as the adapters' base in the adapter "
        "export (needed by --export-dir with --lora-rank)",
    )
    parser.add_argument("--lora-rank", type=int, default=0, help="Train LoRA adapters of this rank (0: full weights)")
    parser.add_argument("--lora-alpha", type=float, default=64.0, help="LoRA scaling numerator (alpha / rank)")
    parser.add_argument(
        "--lora-expert-adapters",
        choices=sorted(LORA_EXPERT_ADAPTER_LAYOUTS),
        default="shared",
        help="LoRA layout on grouped MoE expert linears (LoraConfig.expert_adapters)",
    )
    return parser.parse_args()


def lora_config(args: argparse.Namespace) -> LoraConfig | None:
    """``--lora-rank`` / ``--lora-alpha`` / ``--lora-expert-adapters`` as the engine's LoRA settings, or ``None``
    for full-weight training."""
    if not args.lora_rank:
        return None
    return LoraConfig(rank=args.lora_rank, alpha=args.lora_alpha, expert_adapters=args.lora_expert_adapters)


def iter_pack_batches(path: str, packs_per_step: int, *, skip_steps: int = 0) -> Iterator[list[Datum]]:
    """Yield ``packs_per_step`` packed rows at a time as Datums, in file order (same on every rank).

    ``skip_steps`` drops that many leading batches, so a resumed run continues on the data its
    checkpointed predecessor had not consumed.
    """
    pack_index = 0
    for batch_index, batch in enumerate(pq.ParquetFile(path).iter_batches(batch_size=packs_per_step)):
        if batch_index < skip_steps:
            pack_index += batch.num_rows
            continue
        datums: list[Datum] = []
        for row in batch.to_pylist():
            ids = torch.tensor(row["input_ids"], dtype=torch.int64)
            mask = torch.tensor(row["loss_mask"], dtype=torch.float32)
            boundaries = list(row["seq_start_id"]) + [len(ids)]
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                if end - start >= 2:
                    datums.append(
                        Datum(
                            input_ids=ids[start : end - 1],
                            target_ids=ids[start + 1 : end],
                            loss_mask=mask[start : end - 1],
                            sample_inputs={"pack": pack_index},
                        )
                    )
            pack_index += 1
        yield datums


def learning_rate(step: int, args: argparse.Namespace) -> float:
    """Megatron's linear warmup then cosine decay, evaluated for 1-based ``step``."""
    if step <= args.warmup_iters:
        return args.max_lr * step / args.warmup_iters
    if step > args.decay_iters:
        return args.min_lr
    ratio = (step - args.warmup_iters) / (args.decay_iters - args.warmup_iters)
    return args.min_lr + 0.5 * (math.cos(math.pi * ratio) + 1.0) * (args.max_lr - args.min_lr)


def _chunks(datums: list[Datum], n: int) -> list[list[Datum]]:
    """Split into ``n`` chunks along original pack boundaries (never splits a pack across calls)."""
    packs = sorted({int(d.sample_inputs["pack"]) for d in datums})
    size = -(-len(packs) // n)
    chunks = []
    for i in range(0, len(packs), size):
        members = set(packs[i : i + size])
        chunks.append([d for d in datums if int(d.sample_inputs["pack"]) in members])
    return chunks


def train(args: argparse.Namespace, recipe) -> None:
    """The engine-driven reproduction of the baseline schedule."""
    adapter_export = bool(args.export_dir and args.lora_rank and args.lora_expert_adapters != "outer_shared")
    if adapter_export and not args.base_model_name_or_path:
        raise SystemExit("--export-dir with --lora-rank needs --base-model-name-or-path for the adapter export")
    engine = TrainingEngine.from_recipe(
        recipe, checkpoint_path=args.checkpoint, trainable=True, lora=lora_config(args)
    )
    print_rank_0(f"[engine] built; parallel_info={engine.parallel_info}")
    run = None
    if args.wandb_project and torch.distributed.get_rank() == 0:
        import wandb

        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.wandb_name, config=vars(args))

    first_step = 1
    if args.resume_from:
        # The data cursor and the schedule step come from the saved user state. engine.step counts
        # successful updates only, so it falls behind after a skipped update and is not a data cursor.
        user_state = engine.load_state(args.resume_from)
        assert user_state is not None and "consumed_steps" in user_state, f"no data cursor in {user_state!r}"
        first_step = user_state["consumed_steps"] + 1
        print_rank_0(f"[ckpt] resumed from {args.resume_from}: updates {engine.step}, user_state {user_state}")
    batches = iter_pack_batches(args.parquet, args.packs_per_step, skip_steps=first_step - 1)
    handle = None
    for step in range(first_step, args.iters + 1):
        datums = next(batches)
        start = time.time()
        outs = [engine.forward_backward(chunk) for chunk in _chunks(datums, args.calls_per_step)]
        lr = learning_rate(step, args)
        result = engine.optim_step(AdamParams(learning_rate=lr, weight_decay=args.weight_decay))
        torch.cuda.synchronize()
        elapsed = time.time() - start
        loss_sum = sum(o.loss_sum for o in outs)
        tokens = sum(o.num_loss_tokens for o in outs)
        metrics = {
            "lm loss": loss_sum / max(tokens, 1),
            "loss_sum": loss_sum,
            "num_loss_tokens": tokens,
            "num_datums": len(datums),
            "grad_norm": result["grad_norm"],
            "learning_rate": lr,
            "iteration_time": elapsed,
            "update_successful": result["update_successful"],
        }
        print_rank_0(
            f"[train] step {step}: lm loss {metrics['lm loss']:.4f} tokens {tokens} "
            f"grad_norm {result['grad_norm']:.4f} mtp_grad_norm {result.get('mtp_grad_norm', float('nan')):.4f} "
            f"lr {lr:.3e} time {elapsed:.1f}s"
        )
        if run is not None:
            run.log(metrics, step=step)
        if args.save_at and step == args.save_at:
            start = time.time()
            handle = engine.save_state(args.save_dir, user_state={"consumed_steps": step}, async_save=args.async_save)
            print_rank_0(f"[ckpt] save_state({args.save_dir}) at step {step} issued in {time.time() - start:.1f}s")
    if handle is not None:
        start = time.time()
        handle.wait()
        print_rank_0(f"[ckpt] checkpoint {handle.path} durable; wait took {time.time() - start:.1f}s")
    if args.export_dir:
        start = time.time()
        engine.export(path=args.export_dir)
        print_rank_0(f"[export] directory {args.export_dir} written in {time.time() - start:.1f}s")
        if adapter_export:
            adapter_dir = args.export_dir.rstrip("/") + "-adapter"
            engine.export(path=adapter_dir, adapter_only=True, base_model_name_or_path=args.base_model_name_or_path)
            print_rank_0(f"[export] adapter directory {adapter_dir} written")
        elif args.lora_rank:
            print_rank_0("[export] no adapter-only export: not implemented for outer_shared expert adapters yet")
    if run is not None:
        run.finish()
    engine.close()
    print_rank_0("TRAINING RUN FINISHED")


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO)
    args = _parse_args()
    recipe = getattr(recipes, args.recipe)(**json.loads(args.recipe_kwargs))
    recipes.apply_recipe_overrides(recipe, json.loads(args.overrides))
    train(args, recipe)
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
