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
"""Disaggregated refit: push a trainer's weights to rollout ranks on other GPUs over NCCL M2N.

Every HF tensor takes one of two routes, fixed when the two sides connect:

* **reshard**: the trainer's local Megatron shard already is a canonical HF view (Bridge's
  ``LocalHFParamSpec``: dense and expert linear weights, the bulk of a MoE model's bytes). It moves
  shard-to-shard from the trainer's TP/ETP layout to the rollout's, with no gather and no copy.
* **collective**: everything else (fused QKV, offset norms, vocab-padded embeddings, GDN projections,
  LoRA-merged weights). Bridge's export gathers it on the trainer (TP/EP/PP), and the full tensor goes
  from the trainer ranks to every rollout rank as a flat wire tensor.

Trainer-side planning (``build_tensor_reshard_specs``, ``collapse_2d_dst_specs``,
``group_tensor_reshard_specs``, and ``validate_nccl_version``) is delegated lazily to
``megatron.core.resharding``. This module imports only stdlib and ``torch`` (plus ``nccl4py`` when
connecting) at top level, so a rollout process without Megatron can load this file by path
(``importlib.util.spec_from_file_location``); the plan crosses as plain JSON.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
from math import prod
from typing import Any

import torch


logger = logging.getLogger(__name__)

_EXPERT_INDEX = re.compile(r"\.experts\.(\d+)\.")
# Vocab-parallel tensors carry Megatron's vocab padding, so their local shards are not HF views.
_VOCAB_PARAMS = ("word_embeddings.weight", "output_layer.weight")
_RESHARD_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

RankGrid = tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class RolloutLayout:
    """How the rollout ranks hold the weights; the trainer and every rollout rank pass the same value.

    Rollout rank ``r`` is communicator rank ``M + r``. A tensor that tensor-parallel engines shard is split
    along the dim the trainer's Megatron layer shards (0 for column-, 1 for row-parallel) over each run of
    ``tensor_parallel_size`` consecutive ranks. With ``expert_parallel_size > 1``, expert ``e`` of ``E``
    lives whole on the ranks with ``r % expert_parallel_size == e // (E // expert_parallel_size)`` (vLLM's
    linear placement when expert parallelism spans its data- and tensor-parallel ranks).
    """

    world_size: int
    tensor_parallel_size: int = 1
    expert_parallel_size: int = 1

    def __post_init__(self) -> None:
        if self.world_size % self.tensor_parallel_size or self.world_size % self.expert_parallel_size:
            raise ValueError(f"{self} does not tile its world size.")


@dataclass(frozen=True)
class RefitSpec:
    """Wire projection of MCore's ``TensorReshardSpec`` for JSON-serializable M2N streaming."""

    resolved_name: str
    src_ranks: tuple[int, ...]
    dst_ranks: tuple[int, ...]
    global_shape: tuple[int, ...]
    src_local_shape: tuple[int, ...]
    dst_local_shape: tuple[int, ...]
    dtype: torch.dtype
    src_shard_dim: int | None
    dst_shard_dim: int | None
    dst_mesh: RankGrid | None = None
    wire_flat: bool = False
    part_index: int = 0
    part_count: int = 1

    @property
    def effective_dst_mesh(self) -> RankGrid:
        """Destination rank grid (2-D when ``dst_mesh`` is set, otherwise 1-D ``(dst_ranks,)``)."""
        return self.dst_mesh if self.dst_mesh is not None else (self.dst_ranks,)


@dataclass(frozen=True)
class RefitPlan:
    """Batched sequence of ``RefitSpec``s shared between trainer and rollout over JSON."""

    src_world_size: int
    dst_world_size: int
    batches: tuple[tuple[RefitSpec, ...], ...]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_batches(self) -> int:
        """Number of ``nccl.m2n.group()`` submission batches."""
        return len(self.batches)

    @property
    def specs(self) -> tuple[RefitSpec, ...]:
        """All specs in issue order across batches."""
        return tuple(spec for batch in self.batches for spec in batch)

    def to_dict(self) -> dict[str, Any]:
        """Convert to a plain JSON-serializable dict."""
        encoded_batches = [
            [
                [
                    s.resolved_name,
                    s.src_ranks,
                    s.dst_ranks,
                    s.global_shape,
                    s.src_local_shape,
                    s.dst_local_shape,
                    str(s.dtype).removeprefix("torch."),
                    s.src_shard_dim,
                    s.dst_shard_dim,
                    s.dst_mesh,
                    s.wire_flat,
                    s.part_index,
                    s.part_count,
                ]
                for s in batch
            ]
            for batch in self.batches
        ]
        return {
            "src_world": self.src_world_size,
            "dst_world": self.dst_world_size,
            "metadata": self.metadata,
            "batches": encoded_batches,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RefitPlan:
        """Inverse of ``to_dict``."""
        batches = tuple(
            tuple(
                RefitSpec(
                    resolved_name=name,
                    src_ranks=tuple(src_ranks),
                    dst_ranks=tuple(dst_ranks),
                    global_shape=tuple(global_shape),
                    src_local_shape=tuple(src_local_shape),
                    dst_local_shape=tuple(dst_local_shape),
                    dtype=getattr(torch, dtype),
                    src_shard_dim=src_shard_dim,
                    dst_shard_dim=dst_shard_dim,
                    dst_mesh=tuple(map(tuple, dst_mesh)) if dst_mesh is not None else None,
                    wire_flat=wire_flat,
                    part_index=part_index,
                    part_count=part_count,
                )
                for (
                    name,
                    src_ranks,
                    dst_ranks,
                    global_shape,
                    src_local_shape,
                    dst_local_shape,
                    dtype,
                    src_shard_dim,
                    dst_shard_dim,
                    dst_mesh,
                    wire_flat,
                    part_index,
                    part_count,
                ) in batch
            )
            for batch in raw["batches"]
        )
        return cls(
            src_world_size=raw["src_world"],
            dst_world_size=raw["dst_world"],
            batches=batches,
            metadata=raw.get("metadata", {}),
        )

    def encode(self) -> bytes:
        """Serialize to plain JSON so rollout processes do not need Megatron classes to decode."""
        return json.dumps(self.to_dict()).encode()

    @classmethod
    def decode(cls, data: bytes) -> RefitPlan:
        """Inverse of ``encode``."""
        return cls.from_dict(json.loads(data))


def _encode_ticket(plan: RefitPlan, nccl_id: bytes) -> bytes:
    """Pack a ``RefitPlan`` and 128-byte NCCL ``UniqueId`` into a transport-agnostic JSON ticket."""
    return json.dumps(
        {
            "nccl_id": base64.b64encode(nccl_id).decode("ascii"),
            "plan": plan.to_dict(),
        }
    ).encode()


def _decode_ticket(ticket: bytes) -> tuple[RefitPlan, bytes]:
    """Inverse of ``_encode_ticket``."""
    raw = json.loads(ticket)
    return RefitPlan.from_dict(raw["plan"]), base64.b64decode(raw["nccl_id"])


class _Watchdog:
    """Aborts the channel unless the refit it guards completes within ``timeout_s`` of starting."""

    abort_grace_s = 30.0

    def __init__(self, channel: _Channel, timeout_s: float) -> None:
        self.timeout_s = timeout_s
        self.fired = False
        self.event: torch.cuda.Event | None = None
        self._done = threading.Event()
        deadline = time.monotonic() + timeout_s
        threading.Thread(target=self._run, args=(channel, deadline), daemon=True).start()

    def _run(self, channel: _Channel, deadline: float) -> None:
        while time.monotonic() < deadline:
            if self._done.wait(0.01) or (self.event is not None and self.event.query()):
                return
        self.fired = True
        threading.Thread(target=channel.abort, daemon=True).start()
        if not self._done.wait(self.abort_grace_s):
            logger.critical("%s The refit stayed blocked after the abort; exiting the process.", self.error())
            os._exit(1)

    def stop(self) -> None:
        self._done.set()

    def error(self) -> TimeoutError:
        return TimeoutError(f"refit did not complete within {self.timeout_s} s; the channel was aborted.")


@dataclass
class RefitHandle:
    """Completion of one asynchronous M2N send or receive, recorded on the refit stream."""

    event: torch.cuda.Event
    watchdog: _Watchdog | None = None

    def wait(self) -> None:
        """Order the current stream after the transfer, without blocking the host."""
        torch.cuda.current_stream().wait_event(self.event)

    def synchronize(self) -> None:
        """Block the host until the transfer is complete."""
        if self.watchdog is None:
            self.event.synchronize()
            return
        while not self.event.query() and not self.watchdog.fired:
            time.sleep(1e-4)
        if self.watchdog.fired:
            self.watchdog.stop()
            raise self.watchdog.error()


@dataclass(frozen=True)
class _CompiledSide:
    """Pre-compiled, rank-local NCCL M2N descriptor state for one side (src or dst) of a ``RefitSpec``."""

    # Pre-built nccl.m2n.Mesh (1-D rank tuple or 2-D replicated TP grid) for this side.
    mesh: Any
    # Placement tuple matching ``mesh`` dims: ``(Shard/Replicate,)`` or ``(Replicate, Shard/Replicate)``.
    placements: tuple[Any, ...]
    # Shape passed to nccl.m2n.DistTensor (flattened to 1-D when ``spec.wire_flat`` is True).
    wire_shape: tuple[int, ...]
    # Expected logical local tensor shape on this side (used to validate caller buffers before view).
    shape: tuple[int, ...]
    # Whether the current communicator rank participates on this side and supplies a local buffer.
    member: bool


def _pack_waves(
    compiled: list[tuple[RefitSpec, _CompiledSide, _CompiledSide]],
) -> list[list[tuple[RefitSpec, _CompiledSide, _CompiledSide]]]:
    """Partition a batch's compiled specs into overlap-free ``m2n.group()`` waves.

    NCCL M2N rejects two entries in the same ``m2n.group()`` that read or write the same buffer
    on any rank (for example, one trainer expert sent to two non-contiguous rollout ranks under
    EP replication, which cannot be merged into a single contiguous ``ncclMesh_t``). Greedy wave
    packing keeps disjoint entries in one group and schedules duplicate accesses in follow-up
    groups within the same batch.
    """
    waves: list[list[tuple[RefitSpec, _CompiledSide, _CompiledSide]]] = []
    wave_src: list[set[tuple[str, int]]] = []
    wave_dst: list[set[tuple[str, int]]] = []
    for item in compiled:
        spec = item[0]
        src_keys = {(spec.resolved_name, r) for r in spec.src_ranks}
        dst_keys = {(spec.resolved_name, r) for r in spec.dst_ranks}
        for idx, (used_src, used_dst) in enumerate(zip(wave_src, wave_dst)):
            if used_src.isdisjoint(src_keys) and used_dst.isdisjoint(dst_keys):
                waves[idx].append(item)
                used_src.update(src_keys)
                used_dst.update(dst_keys)
                break
        else:
            waves.append([item])
            wave_src.append(src_keys)
            wave_dst.append(dst_keys)
    return waves


class _Channel:
    """Single-communicator NCCL M2N channel executing a batched ``RefitPlan`` on a side stream."""

    def __init__(self, plan: RefitPlan, rank: int, comm: Any) -> None:
        from nccl import m2n

        self.plan = plan
        self.rank = rank
        self.comm = comm
        self.handle = m2n.init()
        self.aborted = False
        self.stream = torch.cuda.Stream()
        self.batches = [[self._compile(spec) for spec in batch] for batch in plan.batches]
        self.waves = [_pack_waves(compiled) for compiled in self.batches]

    @classmethod
    def connect(cls, plan: RefitPlan, nccl_id: bytes, rank: int, *, is_source: bool) -> _Channel:
        """Build the M+N NCCL communicator from a shared ``RefitPlan`` and ``UniqueId``."""
        from nccl.core.communicator import Communicator
        from nccl.core.utils import UniqueId

        comm_rank = rank if is_source else plan.src_world_size + rank
        world_size = plan.src_world_size + plan.dst_world_size
        comm = Communicator.init(nranks=world_size, rank=comm_rank, unique_id=UniqueId.from_bytes(nccl_id))
        return cls(plan, comm_rank, comm)

    def _compile(self, spec: RefitSpec) -> tuple[RefitSpec, _CompiledSide, _CompiledSide]:
        from nccl import m2n

        def _compile_side(grid: RankGrid, shape: tuple[int, ...], shard_dim: int | None) -> _CompiledSide:
            two_d = len(grid) > 1
            effective_dim = shard_dim if shard_dim is not None and len(grid[0]) > 1 else None
            inner = m2n.Shard(effective_dim) if effective_dim is not None else m2n.Replicate()
            # M2N handles at most 3 dims; whole/collective tensors travel flat.
            wire = (int(prod(shape)),) if spec.wire_flat else shape
            return _CompiledSide(
                mesh=m2n.Mesh.from_ranks(grid if two_d else grid[0]),
                placements=(m2n.Replicate(), inner) if two_d else (inner,),
                wire_shape=wire,
                shape=shape,
                member=any(self.rank in row for row in grid),
            )

        src = _compile_side((spec.src_ranks,), spec.src_local_shape, spec.src_shard_dim)
        dst = _compile_side(spec.effective_dst_mesh, spec.dst_local_shape, spec.dst_shard_dim)
        return spec, src, dst

    def issue(
        self,
        batch: int,
        sources: Mapping[str, torch.Tensor],
        destinations: Mapping[str, torch.Tensor],
    ) -> None:
        """Record one batch's specs as overlap-free ``m2n.group()`` wave(s) on ``self.stream``."""
        from nccl import m2n

        for wave in self.waves[batch]:
            with m2n.group():
                for spec, src, dst in wave:
                    descriptors = []
                    for side, buffers in ((src, sources), (dst, destinations)):
                        buffer = buffers[spec.resolved_name] if side.member else None
                        if buffer is not None:
                            if buffer.dtype != spec.dtype or tuple(buffer.shape) != side.shape:
                                raise ValueError(
                                    f"{spec.resolved_name}: buffer {tuple(buffer.shape)} {buffer.dtype}, "
                                    f"expected {side.shape} {spec.dtype}."
                                )
                            buffer = buffer.view(side.wire_shape)
                        descriptors.append(
                            m2n.DistTensor(
                                buffer, side.wire_shape, spec.dtype, mesh=side.mesh, placements=side.placements
                            )
                        )
                    self.handle.reshard(self.comm, *descriptors, stream=self.stream)

    def fence(self, watchdog: _Watchdog | None) -> RefitHandle:
        handle = RefitHandle(self.stream.record_event(), watchdog)
        if watchdog is not None:
            watchdog.event = handle.event
        return handle

    @contextlib.contextmanager
    def guarded(self, timeout_s: float | None) -> Iterator[_Watchdog | None]:
        """Arm a watchdog for one refit and convert watchdog-triggered aborts into ``TimeoutError``."""
        if self.aborted:
            raise RuntimeError("The refit channel was aborted; reconnect both sides.")
        watchdog = _Watchdog(self, timeout_s) if timeout_s is not None else None
        try:
            yield watchdog
        except Exception as error:
            if watchdog is not None:
                watchdog.stop()
                if watchdog.fired:
                    raise watchdog.error() from error
            raise

    def abort(self) -> None:
        self.aborted = True
        self.comm.abort()

    def close(self) -> None:
        self.handle.destroy()
        if not self.aborted:
            self.comm.destroy()


# ---- trainer side ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _View:
    param: torch.Tensor
    spec: Any  # LocalHFParamSpec

    def tensor(self) -> torch.Tensor:
        return self.spec.select(self.param.detach())


def _natural_key(name: str) -> tuple:
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name))


def _is_contiguous_mesh(mesh: tuple[int, ...]) -> bool:
    return bool(mesh) and mesh == tuple(range(mesh[0], mesh[0] + len(mesh)))


def _split_shape(shape: tuple[int, ...], dim: int, parts: int) -> tuple[int, ...]:
    if shape[dim] % parts:
        raise ValueError(f"dim {dim} of {shape} does not split evenly over {parts} ranks.")
    return shape[:dim] + (shape[dim] // parts,) + shape[dim + 1 :]


def _reshard_views(tasks: list[Any], pg_collection: Any) -> tuple[dict[str, _View], list[Any]]:
    """This rank's HF views that can go shard-to-shard, as MCore ``ParameterMetadata`` entries."""
    from megatron.core.resharding import ParameterMetadata

    rank = torch.distributed.get_rank()
    rank_list_cache: dict[tuple[int, ...], list[int]] = {}

    def _dedup(ranks: list[int]) -> list[int]:
        key = tuple(ranks)
        if key not in rank_list_cache:
            rank_list_cache[key] = list(key)
        return rank_list_cache[key]

    views: dict[str, _View] = {}
    metadata: list[ParameterMetadata] = []
    for task in tasks:
        param = task.param_weight
        if (
            param is None
            or param.ndim != 2
            or param.dtype not in _RESHARD_DTYPES
            or type(param.data) is not torch.Tensor  # quantized storage (FP8 tensor subclasses)
            or task.global_param_name.endswith(_VOCAB_PARAMS)
            or getattr(param, "partition_stride", 1) != 1
        ):
            continue

        specs = task.local_hf_param_specs()
        expert = not getattr(param, "allreduce", True)
        is_tp = bool(getattr(param, "tensor_model_parallel", False))
        partition_dim = int(getattr(param, "partition_dim", 0)) if is_tp else 0

        if is_tp:
            tp_group = pg_collection.expt_tp if expert else pg_collection.tp
            tp_ranks = _dedup(torch.distributed.get_process_group_ranks(tp_group))
        else:
            tp_ranks = _dedup([rank])

        dp_group = getattr(pg_collection, "expt_dp" if expert else "dp", None)
        dp_ranks = _dedup(torch.distributed.get_process_group_ranks(dp_group)) if dp_group is not None else None

        for spec in specs:
            match = _EXPERT_INDEX.search(spec.name)
            expert_index = int(match.group(1)) if expert and match else None
            views[spec.name] = _View(param, spec)
            shape = tuple(spec.selected_shape(param.shape))
            metadata.append(
                ParameterMetadata(
                    name=task.global_param_name,
                    shape=shape,
                    dtype=param.dtype,
                    element_size=param.element_size(),
                    is_tp=is_tp,
                    partition_dim=partition_dim,
                    partition_stride=1,
                    is_ep=expert_index is not None,
                    owner_rank=rank,
                    tensor_parallel_group_ranks=tp_ranks,
                    data_parallel_group_ranks=dp_ranks,
                    resolved_name=spec.name,
                    global_expert_index=expert_index,
                )
            )
    return views, metadata


def _build_m2n_plan(
    trainer_world_size: int,
    layout: RolloutLayout,
    src_metadata_by_rank: list[list[Any]],
    collective_tensors: list[tuple[str, tuple[int, ...], torch.dtype]],
    *,
    execution_batch_bytes: int,
    my_rank: int = 0,
) -> RefitPlan:
    """Build a ``RefitPlan`` directly from MCore's ``TensorReshardSpec`` planner and grouper."""
    from megatron.core.resharding import (
        ParameterMetadata,
        build_tensor_reshard_specs,
        collapse_2d_dst_specs,
        global_shape_for_mesh,
        group_tensor_reshard_specs,
        tensor_mesh,
        validate_native_mesh_metadata,
    )

    raw_src: dict[str, list[ParameterMetadata]] = {}
    for rank_meta in src_metadata_by_rank:
        for meta in rank_meta:
            raw_src.setdefault(meta.resolved_name or meta.name, []).append(meta)

    src_param_metadata: dict[str, list[ParameterMetadata]] = {}
    reshard_meta: dict[str, tuple[tuple[int, ...], torch.dtype, int | None, int | None]] = {}

    for name, metas in raw_src.items():
        by_mesh: dict[tuple[int, ...], dict[int, ParameterMetadata]] = {}
        for meta in metas:
            by_mesh.setdefault(tensor_mesh(meta), {})[meta.owner_rank] = meta

        contiguous_meshes = sorted(mesh for mesh in by_mesh if _is_contiguous_mesh(mesh))
        if not contiguous_meshes:
            raise RuntimeError(f"{name}: no replica's shards sit on consecutive ranks ({sorted(by_mesh)}).")

        ref_sig = None
        valid_metas: list[ParameterMetadata] = []
        for mesh in contiguous_meshes:
            replica_by_rank = by_mesh[mesh]
            err = validate_native_mesh_metadata(name, "source", mesh, replica_by_rank)
            if err is not None:
                raise RuntimeError(err)

            first = replica_by_rank[mesh[0]]
            sig = (
                global_shape_for_mesh(first, mesh),
                first.dtype,
                first.partition_dim if first.is_tp else None,
                first.global_expert_index,
            )
            if ref_sig is None:
                ref_sig = sig
            elif sig != ref_sig:
                raise RuntimeError(f"Trainer ranks disagree on {name}: {ref_sig} vs {sig}.")

            valid_metas.extend(replica_by_rank[r] for r in mesh)

        assert ref_sig is not None
        src_param_metadata[name] = valid_metas
        reshard_meta[name] = ref_sig

    num_experts = 1 + max((sig[3] for sig in reshard_meta.values() if sig[3] is not None), default=-1)
    if layout.expert_parallel_size > 1 and num_experts % layout.expert_parallel_size:
        raise ValueError(f"{num_experts} experts do not split over {layout.expert_parallel_size} ranks.")

    all_trainers = list(range(trainer_world_size))
    collective_order: dict[str, int] = {}
    for idx, (name, shape, dtype) in enumerate(collective_tensors):
        collective_order[name] = idx
        src_param_metadata[name] = [
            ParameterMetadata(
                name=name,
                shape=shape,
                dtype=dtype,
                element_size=dtype.itemsize,
                is_tp=False,
                owner_rank=r,
                tensor_parallel_group_ranks=all_trainers,
                resolved_name=name,
            )
            for r in all_trainers
        ]

    plan_metadata = {"layout": asdict(layout), "num_experts": num_experts}
    if not src_param_metadata:
        return RefitPlan(trainer_world_size, layout.world_size, (), metadata=plan_metadata)

    offset = trainer_world_size
    rollout_ranks = list(range(offset, offset + layout.world_size))
    dst_by_rank: dict[int, dict[str, ParameterMetadata]] = {r: {} for r in rollout_ranks}

    for name, (global_shape, dtype, tp_dim, expert) in reshard_meta.items():
        if expert is not None and layout.expert_parallel_size > 1:
            owner = expert // (num_experts // layout.expert_parallel_size)
            for r in range(layout.world_size):
                if r % layout.expert_parallel_size == owner:
                    rank = offset + r
                    dst_by_rank[rank][name] = ParameterMetadata(
                        name=name,
                        shape=global_shape,
                        dtype=dtype,
                        element_size=dtype.itemsize,
                        is_tp=False,
                        is_ep=True,
                        owner_rank=rank,
                        tensor_parallel_group_ranks=[rank],
                        resolved_name=name,
                        global_expert_index=expert,
                    )
        elif tp_dim is not None and layout.tensor_parallel_size > 1:
            tp = layout.tensor_parallel_size
            local_shape = _split_shape(global_shape, tp_dim, tp)
            for start in range(0, layout.world_size, tp):
                group = rollout_ranks[start : start + tp]
                for rank in group:
                    dst_by_rank[rank][name] = ParameterMetadata(
                        name=name,
                        shape=local_shape,
                        dtype=dtype,
                        element_size=dtype.itemsize,
                        is_tp=True,
                        partition_dim=tp_dim,
                        owner_rank=rank,
                        tensor_parallel_group_ranks=group,
                        resolved_name=name,
                    )
        else:
            for rank in rollout_ranks:
                dst_by_rank[rank][name] = ParameterMetadata(
                    name=name,
                    shape=global_shape,
                    dtype=dtype,
                    element_size=dtype.itemsize,
                    is_tp=False,
                    is_ep=expert is not None,
                    owner_rank=rank,
                    tensor_parallel_group_ranks=rollout_ranks,
                    resolved_name=name,
                    global_expert_index=expert,
                )

    for name, shape, dtype in collective_tensors:
        for rank in rollout_ranks:
            dst_by_rank[rank][name] = ParameterMetadata(
                name=name,
                shape=shape,
                dtype=dtype,
                element_size=dtype.itemsize,
                is_tp=False,
                owner_rank=rank,
                tensor_parallel_group_ranks=rollout_ranks,
                resolved_name=name,
            )

    reshard_names = frozenset(reshard_meta)

    def _plan_sort_key(spec: Any) -> tuple:
        if spec.resolved_name in reshard_names:
            return (0, _natural_key(spec.resolved_name), spec.part_index, spec.dst_ranks)
        return (1, (collective_order[spec.resolved_name],), spec.part_index, spec.dst_ranks)

    specs, error = build_tensor_reshard_specs(dst_by_rank, src_param_metadata, my_rank, sort_key=_plan_sort_key)
    if specs is None:
        raise RuntimeError(f"Failed to build refit plan: {error}")

    collapsed = collapse_2d_dst_specs(specs)
    grouped = group_tensor_reshard_specs(
        collapsed, execution_batch_bytes, group_boundary_key=lambda spec: spec.resolved_name in reshard_names
    )
    batches = tuple(
        tuple(
            RefitSpec(
                resolved_name=s.resolved_name,
                src_ranks=s.src_ranks,
                dst_ranks=s.dst_ranks,
                global_shape=s.global_shape,
                src_local_shape=s.src_local_shape,
                dst_local_shape=s.dst_local_shape,
                dtype=s.dtype,
                src_shard_dim=s.src_shard_dim,
                dst_shard_dim=s.dst_shard_dim,
                dst_mesh=s.dst_mesh,
                wire_flat=s.resolved_name not in reshard_names,
                part_index=s.part_index,
                part_count=s.part_count,
            )
            for param_specs in batch
            for s in param_specs
        )
        for batch in grouped
    )
    return RefitPlan(trainer_world_size, layout.world_size, batches, metadata=plan_metadata)


class RefitSender:
    """The trainer's end of the refit channel; prepared by ``TrainingEngine.prepare_rollout`` on every rank."""

    def __init__(
        self,
        model: list[Any],
        export_state: Any,
        pg_collection: Any,
        *,
        layout: RolloutLayout,
        execution_batch_bytes: int,
        merged_adapters: bool,
    ) -> None:
        import nccl.core as nccl_core
        from megatron.core.resharding import validate_nccl_version

        validate_nccl_version(nccl_core)

        self._model = model
        self._bridge = export_state.bridge
        if export_state.tasks is None:
            export_state.tasks = self._bridge.get_conversion_tasks(model)
        tasks = export_state.tasks

        # LoRA weights are only correct after Bridge merges the adapters, so they all take the collective route.
        self._views, metadata = ({}, []) if merged_adapters else _reshard_views(tasks, pg_collection)
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        metadata_by_rank: list[list[Any]] = [[] for _ in range(world_size)]
        torch.distributed.all_gather_object(metadata_by_rank, metadata)
        resharded = {meta.name for rank_meta in metadata_by_rank for meta in rank_meta}
        self._collective_tasks = [task for task in tasks if task.global_param_name not in resharded]

        collective = [(name, tuple(tensor.shape), tensor.dtype) for name, tensor in self._export()]
        plan = _build_m2n_plan(
            world_size,
            layout,
            metadata_by_rank,
            collective,
            execution_batch_bytes=execution_batch_bytes,
            my_rank=rank,
        )

        nccl_id = [nccl_core.get_unique_id().as_bytes if rank == 0 else None]
        torch.distributed.broadcast_object_list(nccl_id, src=0)
        assert nccl_id[0] is not None

        self._rank = rank
        self._plan = plan
        self._nccl_id: bytes = nccl_id[0]
        self._ticket = _encode_ticket(plan, self._nccl_id)
        self._channel: _Channel | None = None
        self._warmed_up = False

    @property
    def ticket(self) -> bytes:
        """Transport-agnostic JSON handshake bytes to pass to every ``RefitReceiver``."""
        return self._ticket

    @property
    def plan(self) -> RefitPlan:
        """The plan both sides issue."""
        return self._plan

    @property
    def connected(self) -> bool:
        """Whether ``connect()`` has established the NCCL communicator."""
        return self._channel is not None

    def connect(self) -> RefitPlan:
        """Build the M+N NCCL communicator; collective with the rollout."""
        if self._channel is not None:
            raise RuntimeError("connect_rollout was already called on this engine.")
        self._channel = _Channel.connect(self._plan, self._nccl_id, self._rank, is_source=True)
        return self._plan

    def _export(self) -> Iterator[tuple[str, torch.Tensor]]:
        if not self._collective_tasks:  # an empty task list would mean "all tasks" to Bridge
            return iter(())
        return (
            (item.param_name, item.weight)
            for item in self._bridge.export_hf_weights(
                self._model,
                cpu=False,
                show_progress=False,
                conversion_tasks=self._collective_tasks,
                merge_adapter_weights=True,
            )
        )

    def send(self, timeout_s: float | None = None) -> RefitHandle:
        """Enqueue one refit of the current weights; collective over the trainer and the rollout.

        The first send skips ``timeout_s`` because NCCL M2N's initial window registration performs
        uninterruptible ``cuMemMap`` calls that cannot be aborted by ``comm.abort()``.
        """
        if self._channel is None:
            raise RuntimeError("refit needs connect_rollout first.")
        channel = self._channel
        # First refit registers M2N windows via uninterruptible cuMemMap; skip watchdog until warmed up.
        effective_timeout = timeout_s if self._warmed_up else None
        with channel.guarded(effective_timeout) as watchdog:
            self._issue()
        self._warmed_up = True
        return channel.fence(watchdog)

    def _issue(self) -> None:
        assert self._channel is not None
        channel, current = self._channel, torch.cuda.current_stream()
        exported = self._export()
        for batch, compiled in enumerate(channel.batches):
            specs = list(dict.fromkeys(spec for spec, _, _ in compiled))
            buffers: dict[str, torch.Tensor] = {}
            for spec in specs:
                if not spec.wire_flat:
                    if spec.resolved_name in self._views:
                        buffers[spec.resolved_name] = self._views[spec.resolved_name].tensor()
                    continue
                name, tensor = next(exported)
                if (
                    name != spec.resolved_name
                    or tuple(tensor.shape) != spec.global_shape
                    or tensor.dtype != spec.dtype
                ):
                    raise RuntimeError(f"Export produced {name} {tuple(tensor.shape)}, the plan expects {spec}.")
                buffers[name] = tensor.contiguous()

            channel.stream.wait_stream(current)
            channel.issue(batch, buffers, {})
            for tensor in buffers.values():
                tensor.record_stream(channel.stream)

        if next(exported, None) is not None:
            raise RuntimeError("Export produced more tensors than the plan holds.")

    def close(self) -> None:
        """Destroy the communicator if connected."""
        if self._channel is not None:
            self._channel.close()
            self._channel = None


# ---- rollout side ------------------------------------------------------------------------------------

Destination = Callable[[RefitSpec, tuple[int, ...]], "torch.Tensor | None"]


class RefitReceiver:
    """One rollout rank's end of the refit channel; construct it on every rollout rank."""

    def __init__(self, ticket: bytes, rank: int, layout: RolloutLayout) -> None:
        plan, nccl_id = _decode_ticket(ticket)
        expected_layout = asdict(layout)
        actual_layout = plan.metadata.get("layout")
        if actual_layout != expected_layout:
            raise ValueError(f"The trainer planned for {actual_layout}; this rollout is {expected_layout}.")

        self._channel = _Channel.connect(plan, nccl_id, rank, is_source=False)
        self._warmed_up = False
        self._last: RefitHandle | None = None

    @property
    def plan(self) -> RefitPlan:
        """The plan both sides issue."""
        return self._channel.plan

    def local_specs(self) -> list[tuple[RefitSpec, tuple[int, ...]]]:
        """Specs this rank receives, paired with the local tensor shape each arrives in."""
        return [(spec, dst.shape) for batch in self._channel.batches for spec, _, dst in batch if dst.member]

    def receive(
        self, destination: Destination | None = None, *, timeout_s: float | None = None
    ) -> Iterator[tuple[RefitSpec, torch.Tensor]]:
        """Receive one refit batch by batch, overlapping batch k+1 transfer with batch k loading.

        The first receive skips ``timeout_s`` because NCCL M2N's initial window registration performs
        uninterruptible ``cuMemMap`` calls that cannot be aborted by ``comm.abort()``.
        """
        channel, current = self._channel, torch.cuda.current_stream()
        # First refit registers M2N windows via uninterruptible cuMemMap; skip watchdog until warmed up.
        effective_timeout = timeout_s if self._warmed_up else None
        with channel.guarded(effective_timeout) as watchdog:
            pending: tuple[torch.cuda.Event, list[tuple[RefitSpec, torch.Tensor]]] | None = None
            for batch, compiled in enumerate(channel.batches):
                buffers: dict[str, torch.Tensor] = {}
                staged: list[tuple[RefitSpec, torch.Tensor]] = []
                for spec, _, dst in compiled:
                    if not dst.member:
                        continue
                    buffer = destination(spec, dst.shape) if destination is not None else None
                    if buffer is None:
                        buffer = torch.empty(dst.shape, dtype=spec.dtype, device="cuda")
                        staged.append((spec, buffer))
                    buffers[spec.resolved_name] = buffer

                channel.stream.wait_stream(current)
                channel.issue(batch, {}, buffers)
                landed = channel.stream.record_event()
                if pending is not None:
                    current.wait_event(pending[0])
                    yield from pending[1]
                pending = (landed, staged)

            if pending is not None:
                current.wait_event(pending[0])
                yield from pending[1]
        self._warmed_up = True
        self._last = channel.fence(watchdog)

    def synchronize(self) -> None:
        """Block the host until the last drained ``receive`` has landed."""
        if self._last is not None:
            self._last.synchronize()

    def close(self) -> None:
        """Destroy the communicator."""
        self._channel.close()


__all__ = [
    "Destination",
    "RefitHandle",
    "RefitPlan",
    "RefitReceiver",
    "RefitSender",
    "RefitSpec",
    "RolloutLayout",
]
