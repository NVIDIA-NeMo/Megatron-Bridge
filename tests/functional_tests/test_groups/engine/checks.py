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
"""Measurements the TrainingEngine tests assert on.

Every measurement here is a collective and returns the same numbers on every rank, so an assertion on
its result passes or fails on all ranks together.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
import types
import weakref
from collections import Counter
from collections.abc import Callable
from typing import Any

import pyarrow.parquet as pq
import torch

from megatron.bridge.engine import Datum, ForwardOutput, PreparedMicrobatch, TrainingEngine, check_datums
from megatron.bridge.engine.batching import assign_to_dp_ranks, filler_microbatch, pack_sequences, shard_for_cp
from megatron.bridge.utils.common_utils import print_rank_0


class PackReplayEngine(TrainingEngine):
    """Trains on the caller's packs: the Datums that share ``sample_inputs["pack"]`` form one microbatch,
    ordered by ``sample_inputs["slot"]``.

    The default engine packs the Datums of each call itself, so one call and four calls on the same Datums
    would run different microbatches. With fixed packs only the number of calls differs. Scoring keeps the
    engine's own packing unless ``replay_when_scoring`` is set; with it, the order of the caller's list
    changes nothing but the engine's bookkeeping.
    """

    replay_when_scoring = False

    def preprocess(self, data, *, training: bool) -> list[PreparedMicrobatch]:
        """Group by pack, keep the pack order, deal the packs to the data-parallel replicas, split for CP."""
        if not training and not self.replay_when_scoring:
            return super().preprocess(data, training=training)
        datums = check_datums(data)
        by_pack: dict[int, list[int]] = {}
        for index, datum in enumerate(datums):
            by_pack.setdefault(int(datum.sample_inputs["pack"]), []).append(index)
        groups = [
            sorted(by_pack[key], key=lambda index: int(datums[index].sample_inputs["slot"])) for key in sorted(by_pack)
        ]
        dp, cp = self.process_groups.dp, self.process_groups.cp
        device = torch.device("cuda", torch.cuda.current_device())
        seq_length = self.recipe.model.seq_length
        pad_to_max_length = self.recipe.pad_to_max_length
        microbatches = []
        for group in assign_to_dp_ranks(groups, dp.size())[dp.rank()]:
            if group is None:
                microbatch = filler_microbatch(
                    pad_multiple=self.pad_multiple,
                    device=device,
                    layout="thd",
                    width=seq_length if pad_to_max_length else None,
                    schema_from=datums[0],
                )
            else:
                microbatch = pack_sequences(
                    datums,
                    group,
                    seq_length=seq_length,
                    pad_multiple=self.pad_multiple,
                    device=device,
                    pad_to_max_length=pad_to_max_length,
                )
            hybrid_model = bool(getattr(self.recipe.model, "is_hybrid_model", False))
            microbatches.append(shard_for_cp(microbatch, cp, hybrid_model=hybrid_model))
        return microbatches


def synthetic_datums(num_packs: int, *, seq_length: int, vocab_size: int, seed: int = 0) -> list[Datum]:
    """Seeded random Datums, two per pack, of different lengths.

    Each is longer than a third of ``seq_length`` and at most three eighths of it, so the engine's own
    packing also puts exactly two in a pack, whatever it pads a sequence to: a call on an even number of
    packs then has an even number of microbatches, which virtual pipeline stages need. About 70% of the
    positions are supervised. Every rank gets the same Datums.
    """
    generator = torch.Generator().manual_seed(seed)
    datums = []
    for pack in range(num_packs):
        for slot in range(2):
            length = int(torch.randint(seq_length // 3 + 1, 3 * seq_length // 8 + 1, (1,), generator=generator))
            ids = torch.randint(0, vocab_size, (length + 1,), generator=generator)
            mask = (torch.rand(length, generator=generator) < 0.7).float()
            sample_inputs = {"pack": pack, "slot": slot}
            datums.append(Datum(input_ids=ids[:-1], target_ids=ids[1:], loss_mask=mask, sample_inputs=sample_inputs))
    return datums


def parquet_datums(path: str, num_packs: int) -> list[Datum]:
    """The first ``num_packs`` rows of an offline-packed parquet file, one Datum per stored sequence.

    Columns: ``input_ids``, ``loss_mask``, ``seq_start_id``. Inputs are a sequence without its last token
    and targets the sequence shifted by one, as in SFT.
    """
    datums = []
    for pack, row in enumerate(pq.read_table(path).slice(0, num_packs).to_pylist()):
        ids = torch.tensor(row["input_ids"], dtype=torch.int64)
        mask = torch.tensor(row["loss_mask"], dtype=torch.float32)
        boundaries = list(row["seq_start_id"]) + [len(ids)]
        for slot, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
            if end - start >= 2:
                datums.append(
                    Datum(
                        input_ids=ids[start : end - 1],
                        target_ids=ids[start + 1 : end],
                        loss_mask=mask[start : end - 1],
                        sample_inputs={"pack": pack, "slot": slot},
                    )
                )
    return datums


def split_by_pack(datums: list[Datum], num_calls: int) -> list[list[Datum]]:
    """Split into ``num_calls`` chunks of whole packs."""
    packs = sorted({int(datum.sample_inputs["pack"]) for datum in datums})
    size = -(-len(packs) // num_calls)
    chunks = []
    for first in range(0, len(packs), size):
        members = set(packs[first : first + size])
        chunks.append([datum for datum in datums if int(datum.sample_inputs["pack"]) in members])
    return chunks


def on_rank0(compute: Callable[[], Any]) -> Any:
    """Run ``compute`` on rank 0 and return its result on every rank."""
    result = [compute() if torch.distributed.get_rank() == 0 else None]
    torch.distributed.broadcast_object_list(result, src=0)
    return result[0]


def weight_checksum(engine: TrainingEngine) -> float:
    """Sum of ``|weight|`` over all parameters of all ranks, accumulated in float64 (a BF16 tensor summed
    in its own precision would hide small changes)."""
    total = torch.zeros((), dtype=torch.float64, device="cuda")
    for chunk in engine.model:
        for parameter in chunk.parameters():
            total += parameter.detach().abs().sum(dtype=torch.float64)
    torch.distributed.all_reduce(total)
    return total.item()


def _holders(target: Any) -> list[str]:
    """Who still refers to ``target``, for the failure message: the function and line of a stack frame,
    the type of anything else."""
    described = []
    own_frame = sys._getframe()
    for referrer in gc.get_referrers(target):
        if referrer is own_frame:
            continue
        if isinstance(referrer, types.FrameType):
            code = referrer.f_code
            described.append(f"frame of {code.co_qualname} ({os.path.basename(code.co_filename)}:{referrer.f_lineno})")
        else:
            described.append(type(referrer).__name__)
    return described


def close_and_count_survivors(engine: TrainingEngine) -> int:
    """``engine.close()``; return on how many ranks the model object is still alive afterwards.

    pytest keeps every log record of the running test. A record that carries an exception (the cuDNN
    package logs one when a Gated DeltaNet kernel falls back to Python) keeps the traceback, and through
    its frames the model whose forward pass was running. Those tracebacks are dropped first: they are
    held by the test session, not by the engine.
    """
    for handler in logging.getLogger().handlers:
        for record in getattr(handler, "records", []):
            carried = list(record.args) if isinstance(record.args, tuple) else []
            if record.exc_info:
                carried.append(record.exc_info[1])
                record.exc_info = None
            for item in carried:
                if isinstance(item, BaseException):
                    item.__traceback__ = None
    model = weakref.ref(engine.model[0])
    engine.close()
    gc.collect()
    if model() is not None:
        print_rank_0(f"the closed engine's model is still referenced by: {_holders(model())}")
    alive = torch.tensor(int(model() is not None), device="cuda")
    torch.distributed.all_reduce(alive)
    return int(alive.item())


# ---- scoring -----------------------------------------------------------------------------------------


def gathered_output_problems(datums: list[Datum], output: ForwardOutput) -> list[str]:
    """What is wrong with a gathered scoring result: one finite logprob, not above zero, per target token."""
    if output.sample_indices is not None or len(output.logprobs) != len(datums):
        return [f"{len(output.logprobs)} entries for {len(datums)} Datums"]
    problems = []
    for index, (datum, values) in enumerate(zip(datums, output.logprobs)):
        if values.shape != (datum.num_tokens,):
            problems.append(f"datum {index}: shape {tuple(values.shape)} for {datum.num_tokens} tokens")
        elif not torch.isfinite(values).all():
            problems.append(f"datum {index}: non-finite logprobs")
        elif not (values <= 1e-3).all():
            problems.append(f"datum {index}: logprob above zero ({values.max():.4f})")
    return problems


def same_on_every_rank(output: ForwardOutput) -> bool:
    """Whether every rank holds the same gathered scores (a float64 checksum compared across the world)."""
    checksum = torch.stack([values.double().sum() for values in output.logprobs]).sum().reshape(1).cuda()
    gathered = [torch.empty_like(checksum) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(gathered, checksum)
    return len({float(value) for value in gathered}) == 1


def local_output_difference(gathered: ForwardOutput, local: ForwardOutput) -> tuple[float, int]:
    """Largest difference between any rank's own pieces (``gather_output=False``) and the gathered result,
    and the number of positions all ranks hold together."""
    worst = torch.zeros((), device="cuda")
    count = torch.zeros((), device="cuda", dtype=torch.int64)
    for index, positions, values in zip(local.sample_indices, local.token_positions, local.logprobs):
        if positions.numel():
            reference = gathered.logprobs[index].to(values.device)[positions]
            worst = torch.maximum(worst, (reference - values).abs().max().float())
            count += positions.numel()
    torch.distributed.all_reduce(worst, op=torch.distributed.ReduceOp.MAX)
    torch.distributed.all_reduce(count)
    return worst.item(), int(count.item())


def score_difference(a: list[torch.Tensor], b: list[torch.Tensor]) -> float:
    """Largest difference over every token of two gathered results (identical on every rank)."""
    return max((x.float().cpu() - y.float().cpu()).abs().max().item() for x, y in zip(a, b))


def mean_nll(datums: list[Datum], logprobs: list[torch.Tensor]) -> float:
    """Mean negative logprob over the supervised tokens."""
    total = sum(float((-values.float().cpu() * datum.loss_mask).sum()) for datum, values in zip(datums, logprobs))
    return total / sum(float(datum.loss_mask.sum()) for datum in datums)


# ---- gradients, weights and optimizer state --------------------------------------------------------


def gradient_buffers(engine: TrainingEngine, *, copy: bool = False) -> list[tuple[bool, torch.Tensor]]:
    """The FP32 gradient buffer (``main_grad``) of every parameter that has one, in model order, each with
    whether the parameter is dense (reduced over DP x CP) or an expert weight (reduced over expert DP)."""
    return [
        (getattr(parameter, "allreduce", True), parameter.main_grad.clone() if copy else parameter.main_grad)
        for chunk in engine.model
        for parameter in chunk.parameters()
        if getattr(parameter, "main_grad", None) is not None
    ]


def gradient_difference(
    engine: TrainingEngine, a: list[tuple[bool, torch.Tensor]], b: list[tuple[bool, torch.Tensor]]
) -> float:
    """Largest difference between two sets of accumulated gradients, relative to the largest gradient entry.

    Each parameter's difference is summed over the group DDP reduces it over before the maximum is taken,
    so the result does not depend on which data-parallel replica held which pack.
    """
    assert len(a) == len(b), "gradient buffers differ in layout"
    groups = engine.process_groups
    diff = torch.zeros((), device="cuda")
    scale = torch.zeros((), device="cuda")
    for (dense, grad_a), (_, grad_b) in zip(a, b):
        group = groups.dp_cp if dense else groups.expt_dp
        delta = grad_a.float() - grad_b.float()
        total = grad_a.float().clone()
        if group is not None and group.size() > 1:
            torch.distributed.all_reduce(delta, group=group)
            torch.distributed.all_reduce(total, group=group)
        diff = torch.maximum(diff, delta.abs().max())
        scale = torch.maximum(scale, total.abs().max())
    torch.distributed.all_reduce(diff, op=torch.distributed.ReduceOp.MAX)
    torch.distributed.all_reduce(scale, op=torch.distributed.ReduceOp.MAX)
    return (diff / scale.clamp(min=1e-30)).item()


def gradient_sum(engine: TrainingEngine) -> float:
    """Sum of ``|gradient|`` over every gradient buffer of every rank."""
    total = torch.zeros((), device="cuda", dtype=torch.float64)
    for _, grad in gradient_buffers(engine):
        total += grad.abs().sum(dtype=torch.float64)
    torch.distributed.all_reduce(total)
    return total.item()


def master_params(engine: TrainingEngine, *, copy: bool = False) -> list[torch.Tensor]:
    """This rank's share of the FP32 master weights the distributed optimizer updates (the model's
    parameters when the optimizer keeps none)."""
    optimizers = getattr(engine.optimizer, "chained_optimizers", [engine.optimizer])
    masters = [t for opt in optimizers for group in getattr(opt, "shard_fp32_from_float16_groups", []) for t in group]
    masters = masters or [parameter.detach() for chunk in engine.model for parameter in chunk.parameters()]
    return [tensor.clone() for tensor in masters] if copy else masters


def update_difference(a: list[torch.Tensor], b: list[torch.Tensor], *, lr: float) -> tuple[float, float]:
    """Over two sets of master weights of all ranks: the largest difference, and the share of elements
    that differ by more than a tenth of an Adam step (``lr``), which means a different update direction."""
    diff = torch.zeros((), device="cuda")
    differing = torch.zeros((), device="cuda", dtype=torch.float64)
    total = torch.zeros((), device="cuda", dtype=torch.float64)
    for tensor_a, tensor_b in zip(a, b):
        delta = (tensor_a.detach().float() - tensor_b.detach().float()).abs()
        diff = torch.maximum(diff, delta.max())
        differing += (delta > 0.1 * lr).sum()
        total += delta.numel()
    torch.distributed.all_reduce(diff, op=torch.distributed.ReduceOp.MAX)
    torch.distributed.all_reduce(differing)
    torch.distributed.all_reduce(total)
    return diff.item(), (differing / total).item()


def state_checksums(engine: TrainingEngine) -> dict[str, float]:
    """Float64 sums of ``|x|`` over all ranks for the model weights, the master weights and the optimizer's
    per-parameter state. Equal sums before and after a ``cpu()`` / ``cuda()`` round trip mean nothing changed."""
    optimizers = getattr(engine.optimizer, "chained_optimizers", [engine.optimizer])
    state = [
        value
        for opt in optimizers
        for entry in opt.optimizer.state.values()
        for value in entry.values()
        if isinstance(value, torch.Tensor)
    ]
    groups = {
        "weights": [parameter.detach() for chunk in engine.model for parameter in chunk.parameters()],
        "masters": master_params(engine),
        "optimizer_state": state,
    }
    sums = torch.zeros(len(groups), device="cuda", dtype=torch.float64)
    for index, tensors in enumerate(groups.values()):
        for tensor in tensors:
            sums[index] += tensor.abs().sum(dtype=torch.float64)
    torch.distributed.all_reduce(sums)
    return dict(zip(groups, sums.tolist()))


def copy_trainable_weights(source: TrainingEngine, target: TrainingEngine) -> None:
    """Give ``target`` the trainable weights of ``source`` and refresh its optimizer's master weights.

    LoRA's ``lora_A`` is drawn at build time, so two LoRA engines built in one process start differently.
    """
    with torch.no_grad():
        for chunk_source, chunk_target in zip(source.model, target.model):
            pairs = zip(chunk_source.named_parameters(), chunk_target.named_parameters())
            for (name_source, param_source), (name_target, param_target) in pairs:
                assert name_source == name_target, f"parameter order differs: {name_source} vs {name_target}"
                if param_source.requires_grad:
                    param_target.copy_(param_source)
    target.optimizer.reload_model_params()


def offload_and_measure(engine: TrainingEngine) -> tuple[int, int]:
    """``engine.cpu()``; return, as the largest value over all ranks, the gap between the drop of the GPU
    allocation and the bytes the engine reports it released, and the reported bytes."""
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    engine.cpu()
    torch.cuda.synchronize()
    freed = before - torch.cuda.memory_allocated()
    numbers = torch.tensor(
        [abs(freed - engine.offloaded_bytes), engine.offloaded_bytes], device="cuda", dtype=torch.float64
    )
    torch.distributed.all_reduce(numbers, op=torch.distributed.ReduceOp.MAX)
    return int(numbers[0].item()), int(numbers[1].item())


# ---- export ------------------------------------------------------------------------------------------


def export_difference(engine: TrainingEngine, export_dir: str) -> dict[str, Any]:
    """Write an HF directory, then stream the weights and compare every streamed tensor with the file.

    Returns the number of streamed tensors, the number the directory holds, the streamed names missing
    from the directory, and the largest difference.
    """
    from safetensors import safe_open

    engine.export(path=export_dir)
    torch.distributed.barrier()
    rank0 = torch.distributed.get_rank() == 0
    weight_map: dict[str, str] = {}
    index_file = os.path.join(export_dir, "model.safetensors.index.json")
    if rank0 and os.path.exists(index_file):
        with open(index_file) as handle:
            weight_map = json.load(handle)["weight_map"]
    streamed, max_diff, missing, files = 0, 0.0, [], {}
    for name, tensor in engine.export(streaming=True):  # every rank drains the stream
        streamed += 1
        if not rank0:
            continue
        file_name = weight_map.get(name, "model.safetensors")
        if file_name not in files:
            files[file_name] = safe_open(os.path.join(export_dir, file_name), framework="pt")
        if name not in files[file_name].keys():
            missing.append(name)
            continue
        saved = files[file_name].get_tensor(name)
        max_diff = max(max_diff, (tensor.detach().cpu().float() - saved.float()).abs().max().item())
    in_directory = len(weight_map) if weight_map else sum(len(file.keys()) for file in files.values())
    return on_rank0(
        lambda: {"streamed": streamed, "in_directory": in_directory, "missing": missing, "max_diff": max_diff}
    )


def adapter_export_difference(
    engine: TrainingEngine, adapter_dir: str, base_model_name_or_path: str
) -> dict[str, Any]:
    """Write a PEFT adapter directory, then stream the adapters, convert the stream to the PEFT layout and
    compare it with the file.

    Returns the number of streamed tensors, the names the stream repeats, the names only the stream or only
    the file has, and the largest difference.
    """
    from safetensors import safe_open

    from megatron.bridge.models.conversion.model_bridge import HFWeightTuple
    from megatron.bridge.models.conversion.peft_bridge import convert_adapter_weights_to_peft_state

    engine.export(path=adapter_dir, adapter_only=True, base_model_name_or_path=base_model_name_or_path)
    torch.distributed.barrier()
    rank0 = torch.distributed.get_rank() == 0
    streamed = []
    for name, tensor in engine.export(streaming=True, adapter_only=True):
        if rank0:
            streamed.append(HFWeightTuple(name, tensor.detach().cpu().clone()))

    def compare() -> dict[str, Any]:
        counts = Counter(item.param_name for item in streamed)
        state, _, _ = convert_adapter_weights_to_peft_state(streamed)
        saved = safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), framework="pt")
        file_keys = set(saved.keys())
        return {
            "streamed": len(streamed),
            "repeated": sorted(name for name, count in counts.items() if count > 1),
            "only_in_stream": sorted(set(state) - file_keys),
            "only_in_file": sorted(file_keys - set(state)),
            "max_diff": max(
                (
                    (state[key].float() - saved.get_tensor(key).float()).abs().max().item()
                    for key in set(state) & file_keys
                ),
                default=0.0,
            ),
        }

    return on_rank0(compare)
