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
"""Refit end to end: a TrainingEngine on M GPUs refits N vLLM engines on other GPUs; performance and accuracy.

The trainer perturbs every weight (so nothing matches the checkpoint by accident), then:

1. performance: ``--refits`` refits, each timed on the trainer (issued / done) and on the rollout (receive
   plus vLLM's ``reload_weights``), next to ``export(streaming=True)``, the colocated path's gather;
2. logprobs: the rollout samples ``--num-prompts`` prompts with the refitted weights, the trainer scores
   the samples with ``forward_only``, and the mean |trainer - vLLM| logprob over response tokens must stay
   under ``--max-logprob-diff``;
3. weights: every vLLM parameter must equal, bit for bit, what the same engine holds after loading the
   trainer's ``export()`` (the colocated path) through the same ``reload_weights``.

Each rollout rank is one TP-1 vLLM engine. Run both sides at once, e.g.::

    CUDA_VISIBLE_DEVICES=0,1 python -m torch.distributed.run --nproc-per-node 2 refit_vllm.py trainer \\
        --hf-path /path/to/qwen35_moe_text --port 29700 --rollout-world 2 --tp 2 --ep 2 --out /tmp/refit &
    for r in 0 1; do CUDA_VISIBLE_DEVICES=$((r + 2)) python refit_vllm.py rollout --rank $r \\
        --hf-path /path/to/qwen35_moe_text --port 29700 --rollout-world 2 --out /tmp/refit & done; wait
"""

from __future__ import annotations

import argparse
import logging
import os
import time
import zlib

import torch
import vllm_weights
from dapo_math import MathPrompt, Sample, response_slice, to_datum
from vllm_rollout_remote import _generate, _get, _open_store, _post

from megatron.bridge.engine.refit import RefitReceiver, RolloutLayout


logger = logging.getLogger("refit_vllm")

_QUESTIONS = (
    "What is the sum of the first 100 positive integers?",
    "Explain why the square root of 2 is irrational.",
    "Write a short poem about gradient descent.",
    "How many prime numbers are there below 50? List them.",
    "Describe the difference between a list and a tuple in Python.",
    "If a train travels 120 km in 1.5 hours, what is its average speed?",
    "Summarize the plot of a heist movie in three sentences.",
    "Solve for x: 3x + 7 = 22.",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("role", choices=("trainer", "rollout"))
    parser.add_argument("--hf-path", required=True, help="HF checkpoint (Qwen3.5-MoE text)")
    parser.add_argument("--address", default="127.0.0.1", help="Host of trainer rank 0")
    parser.add_argument("--port", type=int, required=True, help="Refit rendezvous; the command store uses port + 1")
    parser.add_argument("--rank", type=int, default=0, help="This rank among the rollout ranks")
    parser.add_argument("--rollout-world", type=int, required=True, help="Rollout ranks")
    parser.add_argument("--rollout-tp", type=int, default=1, help="Rollout tensor parallelism")
    parser.add_argument("--out", required=True, help="Directory for the reference export")
    parser.add_argument("--tp", type=int, default=1, help="Trainer tensor parallelism")
    parser.add_argument("--ep", type=int, default=1, help="Trainer expert parallelism")
    parser.add_argument("--pp", type=int, default=1, help="Trainer pipeline parallelism")
    parser.add_argument("--fp8", action="store_true", help="Trainer keeps FP8 primary weights (TE current scaling)")
    parser.add_argument("--lora", action="store_true", help="Trainer is a LoRA engine (merged refit)")
    parser.add_argument("--perturb", type=float, default=1e-3, help="Std of the noise added to every weight")
    parser.add_argument("--refits", type=int, default=5)
    parser.add_argument("--execution-batch-mb", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=600.0, help="Seconds one refit may take")
    parser.add_argument("--seq-length", type=int, default=1024, help="Trainer sequence length")
    parser.add_argument("--num-prompts", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-logprob-diff", type=float, default=0.05)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument(
        "--loader",
        choices=("selective", "reload_weights", "load_weights"),
        default="selective",
        help="Rollout loader: vllm_weights.load_weights (layerwise reload of converted modules only), the runner's "
        "whole-model reload_weights, or the model's bare load_weights (wrong for converted modules)",
    )
    return parser.parse_args()


# ---- trainer --------------------------------------------------------------------------------------------


def _build_engine(args: argparse.Namespace):
    from transformers import AutoConfig

    from megatron.bridge.engine import LoraConfig, TrainingEngine
    from megatron.bridge.engine.recipes.qwen35 import _rl_recipe
    from megatron.bridge.models.conversion.auto_bridge import AutoBridge
    from megatron.bridge.training.mixed_precision import bf16_with_fp8_current_scaling_mixed

    model = AutoBridge.from_hf_config(AutoConfig.from_pretrained(args.hf_path)).get_model_config()
    model.tensor_model_parallel_size = args.tp
    model.sequence_parallel = args.tp > 1
    model.expert_model_parallel_size = args.ep
    model.expert_tensor_parallel_size = 1
    model.pipeline_model_parallel_size = args.pp
    model.variable_seq_lengths = args.pp > 1
    model.seq_length = args.seq_length
    model.pipeline_dtype = torch.bfloat16
    recipe = _rl_recipe(model, env_vars={}, pad_to_max_length=False, hf_path=args.hf_path, hf_revision=None)
    if args.fp8:
        recipe.mixed_precision = bf16_with_fp8_current_scaling_mixed()
        recipe.mixed_precision.fp8_param_gather = True
    lora = LoraConfig(rank=8, alpha=16) if args.lora else None
    engine = TrainingEngine.from_recipe(recipe, checkpoint_path=args.hf_path, lora=lora, spawn_async_save_worker=False)

    with torch.no_grad():
        for chunk in engine.model:
            for name, param in chunk.named_parameters():
                if type(param.data) is not torch.Tensor:  # FP8 storage keeps the checkpoint values
                    continue
                generator = torch.Generator(device=param.device).manual_seed(zlib.crc32(name.encode()))
                noise = torch.randn(param.shape, generator=generator, device=param.device, dtype=torch.float32)
                param.add_((args.perturb * noise).to(param.dtype))
    return engine


class _Rollout:
    """The trainer's side of the command store: rank 0 posts, every rank gets the answers."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.world = args.rollout_world
        self.store = _open_store(args.address, args.port, 4 * 3600.0, is_master=True)
        self.step = 0

    def ask(self, command: dict | None) -> int:
        step, self.step = self.step, self.step + 1
        _post(self.store, f"command/{step}", command)
        return step

    def answers(self, step: int) -> list:
        return [_get(self.store, f"result/{step}/{rank}") for rank in range(self.world)]

    def close(self) -> None:
        self.ask(None)
        self.store.wait([f"left/{rank}" for rank in range(self.world)])


def _on_rank0(fn):
    """Run ``fn`` on rank 0 and broadcast its result."""
    out = [fn() if torch.distributed.get_rank() == 0 else None]
    torch.distributed.broadcast_object_list(out, src=0)
    return out[0]


def _prompts(args: argparse.Namespace) -> list[MathPrompt]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.hf_path)
    prompts = []
    for index in range(args.num_prompts):
        messages = [{"role": "user", "content": _QUESTIONS[index % len(_QUESTIONS)]}]
        text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        prompts.append(MathPrompt(index, tokenizer(text, add_special_tokens=False)["input_ids"], ""))
    return prompts


def _logprob_gap(engine, rollout: _Rollout | None, args: argparse.Namespace) -> float:
    """Mean |trainer - vLLM| logprob over the response tokens vLLM samples with the refitted weights."""
    from megatron.bridge.utils.common_utils import print_rank_0

    prompts = _prompts(args)
    command = {
        "op": "generate",
        "prompts": [(p.index, p.prompt_ids) for p in prompts],
        "n": 1,
        "max_tokens": args.max_tokens,
        "temperature": 1.0,
        "top_p": 1.0,
    }
    step = _on_rank0(lambda: rollout.ask(command))
    records = _on_rank0(lambda: [record for answer in rollout.answers(step) for record in answer])
    by_index = {p.index: p for p in prompts}
    samples = [
        Sample(by_index[r["index"]], r["response_ids"], r["logprobs"], r["text"]) for r in records if r["response_ids"]
    ]
    datums = [to_datum(sample) for sample in samples]
    scored = engine.forward_only(datums).logprobs
    diffs = torch.cat(
        [(response_slice(d, lp.cpu()) - response_slice(d, d.rollout_logprobs)).abs() for d, lp in zip(datums, scored)]
    )
    mean_diff, max_diff = float(diffs.mean()), float(diffs.max())
    print_rank_0(
        f"[refit] logprobs: {len(samples)} samples, {diffs.numel()} response tokens, "
        f"mean |trainer - vLLM| {mean_diff:.4f}, max {max_diff:.4f}"
    )
    return mean_diff


def run_trainer(args: argparse.Namespace) -> None:
    """Build and perturb the engine, refit, check logprobs and weights, and report."""
    from megatron.bridge.utils.common_utils import print_rank_0

    engine = _build_engine(args)
    rank0 = torch.distributed.get_rank() == 0
    rollout = _Rollout(args) if rank0 else None
    failures = []

    start = time.perf_counter()
    rollout_layout = RolloutLayout(args.rollout_world, tensor_parallel_size=args.rollout_tp)
    ticket = engine.prepare_rollout(rollout_layout, execution_batch_bytes=args.execution_batch_mb << 20)
    if rank0:
        rollout.store.set("refit/ticket", ticket)
    plan = engine.connect_rollout()
    routes = {True: [0, 0], False: [0, 0]}
    for spec in plan.specs:
        is_reshard = not spec.wire_flat
        routes[is_reshard][0] += 1
        routes[is_reshard][1] += torch.Size(spec.global_shape).numel() * spec.dtype.itemsize
    print_rank_0(
        f"[refit] connected in {time.perf_counter() - start:.1f} s: {plan.num_batches} batches, "
        f"reshard {routes[True][0]} tensors {routes[True][1] / 2**30:.2f} GiB, "
        f"collective {routes[False][0]} tensors {routes[False][1] / 2**30:.2f} GiB"
    )

    # 1. performance
    for i in range(args.refits):
        step = _on_rank0(lambda: rollout.ask({"op": "refit"}))
        torch.distributed.barrier()
        start = time.perf_counter()
        handle = engine.refit(timeout_s=args.timeout)
        issued = time.perf_counter() - start
        handle.synchronize()
        torch.distributed.barrier()
        done = time.perf_counter() - start
        loaded = _on_rank0(lambda: max(rollout.answers(step)))
        # store.get blocks, so this is refit() called -> every rollout rank finished reload_weights.
        end_to_end = time.perf_counter() - start
        print_rank_0(
            f"[refit] refit {i}: issued in {issued * 1e3:.1f} ms, done in {done * 1e3:.1f} ms; "
            f"rollout receive + reload_weights {loaded * 1e3:.1f} ms; end to end {end_to_end * 1e3:.1f} ms"
        )
    for i in range(2):
        start = time.perf_counter()
        for _ in engine.export(streaming=True):
            pass
        torch.cuda.synchronize()
        torch.distributed.barrier()
        print_rank_0(f"[refit] export(streaming=True) {i}: {(time.perf_counter() - start) * 1e3:.1f} ms")

    # 2. logprobs: vLLM samples with the refitted weights, the trainer scores them.
    if args.fp8:
        # forward_only on FP8 needs token counts divisible by 8, which unpadded samples are not.
        print_rank_0("[refit] logprobs: skipped with --fp8")
    else:
        mean_diff = _logprob_gap(engine, rollout, args)
        if not mean_diff <= args.max_logprob_diff:
            failures.append(f"mean logprob diff {mean_diff:.4f} > {args.max_logprob_diff}")

    # 3. weights: the rollout loads the reference export through the same reload_weights and compares.
    reference = {name: tensor.cpu() for name, tensor in engine.export(streaming=True) if rank0}
    if rank0:
        os.makedirs(args.out, exist_ok=True)
        torch.save(reference, f"{args.out}/reference.pt")
    del reference
    step = _on_rank0(lambda: rollout.ask({"op": "check", "path": f"{args.out}/reference.pt"}))
    for rank, answer in enumerate(_on_rank0(lambda: rollout.answers(step))):
        print_rank_0(
            f"[refit] weights: rollout rank {rank}: {answer['checked']} vLLM parameters, {answer['diff']}; "
            f"{args.loader} of the GPU-resident export alone {answer['reload_s'] * 1e3:.1f} ms"
        )
        if answer["mismatched"]:
            failures.append(f"rollout rank {rank}: {answer['mismatched']} parameters differ, e.g. {answer['diff']}")

    if rank0:
        rollout.close()
    engine.close()
    if failures:
        raise SystemExit("REFIT VLLM FAILED: " + "; ".join(failures))
    print_rank_0("REFIT VLLM PASSED")


# ---- rollout ----------------------------------------------------------------------------------------------


def _model_runner(llm):
    for path in (
        "llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner",
        "llm_engine.model_executor.driver_worker.worker.model_runner",
    ):
        obj = llm
        for attr in path.split("."):
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None:
            return obj
    raise AttributeError("Could not locate vLLM's in-process model_runner")


def _snapshot(runner) -> dict[str, torch.Tensor]:
    return {name: param.detach().cpu().clone() for name, param in runner.model.named_parameters()}


def _load(runner, weights, loader: str, *, sharded_names: frozenset[str] = frozenset()) -> None:
    if loader == "selective":
        vllm_weights.load_weights(runner, weights, sharded_names=sharded_names)
    elif loader == "load_weights":
        runner.model.load_weights(weights=weights)
    else:
        runner.reload_weights(weights_iterator=weights, is_checkpoint_format=True)


def _check(runner, path: str, loader: str) -> dict:
    """Compare the refitted parameters with the reference export loaded through the same loader."""
    refitted = _snapshot(runner)
    exported = {name: tensor.cuda() for name, tensor in torch.load(path, mmap=True).items()}
    torch.cuda.synchronize()
    start = time.perf_counter()
    _load(runner, iter(exported.items()), loader)
    torch.cuda.synchronize()
    reload_s = time.perf_counter() - start
    del exported
    mismatched = [
        name for name, param in runner.model.named_parameters() if not torch.equal(param.cpu(), refitted[name])
    ]
    return {
        "checked": len(refitted),
        "mismatched": len(mismatched),
        "diff": mismatched[:5] or "all equal",
        "reload_s": reload_s,
    }


def run_rollout(args: argparse.Namespace) -> None:
    """One rollout rank (standalone TP-1, or one worker of a TP>1 vLLM engine via torchrun)."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"  # keep the engine core, and its model, in this process
    from vllm import LLM

    rollout_rank = args.rank
    llm_kwargs = {}
    if args.rollout_tp > 1:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        rollout_rank = args.rank + int(os.environ.get("RANK", "0"))
        torch.cuda.set_device(local_rank)
        llm_kwargs["distributed_executor_backend"] = "external_launcher"
    else:
        torch.cuda.set_device(0)

    tp_group_id = rollout_rank // args.rollout_tp
    num_tp_groups = args.rollout_world // args.rollout_tp
    llm = LLM(
        model=args.hf_path,
        tensor_parallel_size=args.rollout_tp,
        load_format="dummy",
        enforce_eager=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.seq_length,
        enable_prefix_caching=False,
        seed=tp_group_id,
        dtype="bfloat16",
        **llm_kwargs,
    )
    runner = _model_runner(llm)
    store = _open_store(args.address, args.port, 4 * 3600.0, is_master=False)
    ticket = store.get("refit/ticket")
    layout = RolloutLayout(args.rollout_world, tensor_parallel_size=args.rollout_tp)
    receiver = RefitReceiver(ticket, rollout_rank, layout)
    sharded_names = frozenset(spec.resolved_name for spec in receiver.plan.specs if spec.dst_shard_dim is not None)

    step = 0
    while (command := _get(store, f"command/{step}")) is not None:
        if command["op"] == "refit":
            start = time.perf_counter()
            staged = receiver.receive(timeout_s=args.timeout)
            in_receive = [0.0]

            def timed(it=iter(staged)):
                while True:
                    tick = time.perf_counter()
                    item = next(it, None)
                    in_receive[0] += time.perf_counter() - tick
                    if item is None:
                        return
                    yield item[0].resolved_name, item[1]

            _load(runner, timed(), args.loader, sharded_names=sharded_names)
            loaded = time.perf_counter() - start
            receiver.synchronize()
            torch.cuda.synchronize()
            result = time.perf_counter() - start
            logger.info(
                f"[refit] rollout rank {rollout_rank}: refit {step}: host in receive {in_receive[0] * 1e3:.1f} ms, "
                f"load returned at {loaded * 1e3:.1f} ms, landed at {result * 1e3:.1f} ms"
            )
        elif command["op"] == "generate":
            mine = command["prompts"][tp_group_id::num_tp_groups]
            records = _generate(llm, dict(command, prompts=mine))
            result = records if rollout_rank % args.rollout_tp == 0 else []
        else:
            result = _check(runner, command["path"], args.loader)
        _post(store, f"result/{step}/{rollout_rank}", result)
        logger.info(f"[refit] rollout rank {rollout_rank}: {command['op']} {step} done")
        step += 1
    store.set(f"left/{rollout_rank}", b"")
    receiver.close()


def main() -> None:
    """Run one side."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    args = _parse_args()
    if args.role == "trainer":
        run_trainer(args)
    else:
        run_rollout(args)


if __name__ == "__main__":
    main()
