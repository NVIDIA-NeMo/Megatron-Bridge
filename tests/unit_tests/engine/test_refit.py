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

import torch
from megatron.core.resharding import ParameterMetadata

from megatron.bridge.engine.refit import (
    RefitPlan,
    RolloutLayout,
    _build_m2n_plan,
    _decode_ticket,
    _encode_ticket,
    _pack_waves,
)


BF16 = torch.bfloat16


def _meta(name, local_shape, tp_dim, tp_ranks, dp_ranks, expert, rank):
    return ParameterMetadata(
        name=f"megatron.{name}",
        shape=local_shape,
        dtype=BF16,
        element_size=BF16.itemsize,
        is_tp=tp_dim is not None,
        partition_dim=tp_dim or 0,
        partition_stride=1,
        is_ep=expert is not None,
        owner_rank=rank,
        tensor_parallel_group_ranks=tp_ranks,
        data_parallel_group_ranks=dp_ranks,
        resolved_name=name,
        global_expert_index=expert,
    )


def _plan(layout: RolloutLayout) -> RefitPlan:
    """Trainer TP2 x DP2 on ranks 0-3 (TP innermost) with EP4 experts, plus one collective tensor."""
    metadata_by_rank = [[] for _ in range(4)]
    for rank in range(4):
        tp_base = (rank // 2) * 2
        tp_ranks = [tp_base, tp_base + 1]
        dp_ranks = [rank % 2, (rank % 2) + 2]
        metadata_by_rank[rank].append(_meta("mlp.gate_proj.weight", (8, 16), 0, tp_ranks, dp_ranks, None, rank))
        metadata_by_rank[rank].append(
            _meta(f"experts.{rank}.down_proj.weight", (16, 4), 1, [rank], [rank], rank, rank)
        )
    return _build_m2n_plan(
        4,
        layout,
        metadata_by_rank,
        [("embed.weight", (32, 16), BF16)],
        execution_batch_bytes=1 << 30,
    )


def _specs(plan: RefitPlan, name: str) -> list:
    return [spec for spec in plan.specs if spec.resolved_name == name]


def test_plan_merges_shards_into_2d_and_1d_m2n_specs():
    plan = _plan(RolloutLayout(world_size=4, tensor_parallel_size=2, expert_parallel_size=4))
    # Natural name order keeps a layer's experts together whichever trainer rank holds them; the rollout's
    # loader finishes a layer when the next one starts.
    assert [spec.resolved_name for spec in plan.specs] == [
        *(f"experts.{e}.down_proj.weight" for e in range(4)),
        "mlp.gate_proj.weight",
        "mlp.gate_proj.weight",
        "embed.weight",
    ]
    # Reshard and collective specs never share a batch.
    assert [len(batch) for batch in plan.batches] == [6, 1]
    assert plan.num_batches == 2
    # The rollout rebuilds the plan and NCCL UniqueId from plain JSON ticket bytes.
    assert RefitPlan.decode(plan.encode()) == plan
    fake_id = bytes(range(128))
    assert _decode_ticket(_encode_ticket(plan, fake_id)) == (plan, fake_id)

    # Two TP2 source replicas feeding two TP2 rollout rows preserve source balancing as disjoint 1-D specs.
    dense_specs = _specs(plan, "mlp.gate_proj.weight")
    assert [(s.src_ranks, s.effective_dst_mesh, s.src_shard_dim, s.dst_shard_dim) for s in dense_specs] == [
        ((0, 1), ((4, 5),), 0, 0),
        ((2, 3), ((6, 7),), 0, 0),
    ]
    assert all(s.global_shape == (16, 16) and not s.wire_flat for s in dense_specs)

    # Three TP2 rollout rows from two TP2 source replicas collapse only the rows sharing a source replica.
    plan_3rows = _plan(RolloutLayout(world_size=6, tensor_parallel_size=2, expert_parallel_size=2))
    assert [(s.src_ranks, s.effective_dst_mesh) for s in _specs(plan_3rows, "mlp.gate_proj.weight")] == [
        ((0, 1), ((4, 5), (8, 9))),
        ((2, 3), ((6, 7),)),
    ]

    # EP4 places expert e whole on rollout rank 4 + e.
    (expert3,) = _specs(plan, "experts.3.down_proj.weight")
    assert expert3.src_ranks == (3,) and expert3.effective_dst_mesh == ((7,),) and expert3.dst_shard_dim is None

    # Collective tensors travel flat and go whole to every rollout rank.
    (embed,) = _specs(plan, "embed.weight")
    assert embed.src_ranks == (0, 1, 2, 3) and embed.effective_dst_mesh == ((4, 5, 6, 7),) and embed.wire_flat


def test_replicated_expert_targets_emit_one_spec_per_destination_block():
    # Rollout EP2 over 4 ranks: expert 3 lives on rollout ranks 5 and 7, one spec per contiguous block.
    plan = _plan(RolloutLayout(world_size=4, expert_parallel_size=2))
    assert [spec.effective_dst_mesh for spec in _specs(plan, "experts.3.down_proj.weight")] == [((5,),), ((7,),)]
    # Duplicate source reads of replicated experts split into separate overlap-free m2n.group() waves.
    waves = _pack_waves([(spec, None, None) for spec in plan.batches[0]])
    assert len(waves) == 2
    assert [
        spec.effective_dst_mesh for spec, _, _ in waves[0] if spec.resolved_name == "experts.3.down_proj.weight"
    ] == [((5,),)]
    assert [
        spec.effective_dst_mesh for spec, _, _ in waves[1] if spec.resolved_name == "experts.3.down_proj.weight"
    ] == [((7,),)]
    (dense,) = _specs(plan, "mlp.gate_proj.weight")
    assert dense.src_ranks == (0, 1) and dense.effective_dst_mesh == ((4, 5, 6, 7),)
