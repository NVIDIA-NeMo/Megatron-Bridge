# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from megatron.core import parallel_state

import megatron.bridge.models.conversion.model_bridge as model_bridge_module
from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import (
    AdapterWeightConversionTask,
    HFSourcedWeightTuple,
    HFWeightTuple,
    MegatronModelBridge,
    MegatronWeightTuple,
    WeightConversionTask,
)
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    ColumnParallelMapping,
    MambaInProjMapping,
    MegatronParamMapping,
    RowParallelMapping,
    _fuse_gdn_separate_to_grouped,
    merge_gdn_linear_weights,
    merge_qkv_weights,
)
from megatron.bridge.models.conversion.peft_bridge import AdapterWeight
from megatron.bridge.peft.lora_layers import LoRALinear
from megatron.bridge.peft.lora_merge import LoRAMerge


class DummyBridge(MegatronModelBridge):
    def provider_bridge(self, hf_pretrained):  # pragma: no cover - not used in tests
        return None

    def mapping_registry(self):  # pragma: no cover - not used in tests
        return MegatronMappingRegistry()


@pytest.fixture(autouse=True)
def _patch_parallel_state(monkeypatch):
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_tensor_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "megatron.bridge.peft.lora.parallel_state.get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "megatron.bridge.peft.lora.parallel_state.get_tensor_model_parallel_group",
        lambda: None,
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_tensor_model_parallel_group",
        lambda: None,
    )


def _check_merge(rank, tp_group, layout, scale):
    torch.manual_seed(123)
    dim, width, rows = 4, 6, 8
    base_full = torch.randn(rows, width, dtype=torch.float64)
    a_full = torch.randn(dim, width, dtype=torch.float64)
    b_full = torch.randn(rows, dim, dtype=torch.float64)
    x = torch.randn(3, width, dtype=torch.float64)
    upstream = torch.randn(3, rows, dtype=torch.float64)
    a_ref, b_ref = a_full.clone().requires_grad_(), b_full.clone().requires_grad_()
    expected = base_full + (2.0 if scale is None else scale) * (b_ref @ a_ref)
    (torch.nn.functional.linear(x, expected) * upstream).sum().backward()

    if layout == "column":
        base = base_full.chunk(2, dim=0)[rank]
        a = a_full.chunk(2, dim=0)[rank].clone().requires_grad_()
        b = b_full.chunk(2, dim=0)[rank].clone().requires_grad_()
        expected = expected.chunk(2, dim=0)[rank]
        a_grad, b_grad = a_ref.grad.chunk(2, dim=0)[rank], b_ref.grad.chunk(2, dim=0)[rank]
        upstream = upstream.chunk(2, dim=-1)[rank]
    elif layout == "row":
        base = base_full.chunk(2, dim=1)[rank]
        a = a_full.chunk(2, dim=1)[rank].clone().requires_grad_()
        b = b_full.chunk(2, dim=0)[rank].clone().requires_grad_()
        expected = expected.chunk(2, dim=1)[rank]
        a_grad, b_grad = a_ref.grad.chunk(2, dim=1)[rank], b_ref.grad.chunk(2, dim=0)[rank]
        x = x.chunk(2, dim=-1)[rank]
    else:
        base = base_full
        a, b = a_full.clone().requires_grad_(), b_full.clone().requires_grad_()
        a_grad, b_grad = a_ref.grad, b_ref.grad

    # Exercise the public effective-weight property as well as explicit export scaling.
    if scale is None:
        linear = torch.nn.Linear(base.shape[1], base.shape[0], bias=False, dtype=base.dtype)
        linear.weight = torch.nn.Parameter(base.clone(), requires_grad=False)
        adapter = torch.nn.Module()
        adapter.linear_in = torch.nn.Linear(a.shape[1], a.shape[0], bias=False, dtype=a.dtype)
        adapter.linear_out = torch.nn.Linear(b.shape[1], b.shape[0], bias=False, dtype=b.dtype)
        adapter.linear_in.weight, adapter.linear_out.weight = torch.nn.Parameter(a), torch.nn.Parameter(b)
        adapter.alpha, adapter.dim, adapter.tp_group = 8, dim, tp_group
        wrapped = LoRALinear(linear, adapter)
        a, b = adapter.linear_in.weight, adapter.linear_out.weight

        def merge():
            return wrapped.weight

    else:

        def merge():
            return LoRAMerge().merge(base, b, a, 8, dim, tp_group=tp_group, scale=scale)

    merged = merge()
    torch.testing.assert_close(merged, expected, rtol=0, atol=0)
    (torch.nn.functional.linear(x, merged) * upstream).sum().backward()
    assert a.grad is not None
    assert b.grad is not None
    torch.testing.assert_close(a.grad, a_grad, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(b.grad, b_grad, rtol=1e-12, atol=1e-12)

    with torch.no_grad():
        exported = merge()
    assert not exported.requires_grad
    torch.testing.assert_close(exported, expected, rtol=0, atol=0)


def _distributed_merge_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        for layout in ("column", "row", "replicated"):
            for scale in (None, 0.375):
                _check_merge(rank, dist.group.WORLD, layout, scale)
    finally:
        dist.destroy_process_group()


def _patch_pipeline_state(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_first_stage: bool,
    is_last_stage: bool,
    rank: int,
) -> tuple[object, Mock]:
    pp_group = object()
    embedding_group = object()
    broadcast = Mock()

    monkeypatch.setattr(model_bridge_module, "_get_pp_group", lambda _model: pp_group)
    monkeypatch.setattr(model_bridge_module, "_get_embedding_group", lambda _model: embedding_group)
    monkeypatch.setattr(model_bridge_module, "is_pp_first_stage", lambda _group: is_first_stage)
    monkeypatch.setattr(model_bridge_module, "is_pp_last_stage", lambda _group: is_last_stage)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda _group: [0, 1])
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.distributed, "broadcast", broadcast)

    return embedding_group, broadcast


def test_broadcast_shared_embeddings_uses_first_vpp_chunk_on_first_pp_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SimpleNamespace(share_embeddings_and_output_weights=True, pipeline_model_parallel_size=2)
    word_embeddings = torch.nn.Embedding(2, 3)
    output_layer = torch.nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        output_layer.weight.fill_(-1)

    model_chunks = [
        SimpleNamespace(config=config, embedding=SimpleNamespace(word_embeddings=word_embeddings)),
        SimpleNamespace(config=config, output_layer=output_layer),
    ]
    embedding_group, broadcast = _patch_pipeline_state(
        monkeypatch,
        is_first_stage=True,
        is_last_stage=False,
        rank=0,
    )

    DummyBridge()._broadcast_shared_embeddings(model_chunks)

    broadcast.assert_called_once()
    broadcasted_weight = broadcast.call_args.args[0]
    assert broadcasted_weight.data_ptr() == word_embeddings.weight.data_ptr()
    assert broadcast.call_args.kwargs == {"src": 0, "group": embedding_group}
    torch.testing.assert_close(output_layer.weight, torch.full_like(output_layer.weight, -1))


def test_broadcast_shared_embeddings_uses_last_vpp_chunk_on_last_pp_stage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SimpleNamespace(share_embeddings_and_output_weights=True, pipeline_model_parallel_size=2)
    output_layer = torch.nn.Linear(3, 2, bias=False)
    received_weight = torch.full_like(output_layer.weight, 4)
    model_chunks = [
        SimpleNamespace(config=config),
        SimpleNamespace(config=config, output_layer=output_layer),
    ]
    embedding_group, broadcast = _patch_pipeline_state(
        monkeypatch,
        is_first_stage=False,
        is_last_stage=True,
        rank=1,
    )

    def receive_weight(tensor: torch.Tensor, *, src: int, group: object) -> None:
        assert src == 0
        assert group is embedding_group
        tensor.copy_(received_weight)

    broadcast.side_effect = receive_weight

    DummyBridge()._broadcast_shared_embeddings(model_chunks)

    broadcast.assert_called_once()
    torch.testing.assert_close(output_layer.weight, received_weight)


def test_merge_lora_adapter_weights_merges(monkeypatch):
    bridge = DummyBridge()
    base_weight = torch.zeros(4, 4)
    converted = {"hf.weight": base_weight.clone()}
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.linear_fc1",
        adapter_key=None,
        alpha=4,
        dim=4,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(4), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", torch.eye(4), vp_stage=0),
    )

    updated = bridge._merge_lora_adapter_weights(
        [Mock(config=SimpleNamespace(num_moe_experts=0))],
        converted,
        [adapter_weight],
    )
    expected = base_weight + torch.eye(4)
    torch.testing.assert_close(updated["hf.weight"], expected)


def test_merge_lora_adapter_weights_empty_returns_empty():
    bridge = DummyBridge()
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.linear_fc1",
        adapter_key=None,
        alpha=4,
        dim=4,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(4), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", torch.eye(4), vp_stage=0),
    )

    updated = bridge._merge_lora_adapter_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=0))],
        {},
        [adapter_weight],
    )
    assert updated == {}


def test_merge_single_adapter_weight_matches_loramerge():
    bridge = DummyBridge()
    base = torch.zeros(2, 2)
    linear_in = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    linear_out = torch.tensor([[5.0, 6.0], [7.0, 8.0]])

    merged = bridge._merge_single_adapter_weight(
        base, alpha=2, dim=2, linear_in_weight=linear_in, linear_out_weight=linear_out
    )
    expected = base + 2 / 2 * (linear_out @ linear_in)
    torch.testing.assert_close(merged, expected)


def test_merge_lora_adapter_weights_fused_fc1(monkeypatch):
    bridge = DummyBridge()
    base = torch.zeros(4, 4)
    converted = {
        "decoder.layers.0.mlp.gate_proj.weight": base.clone(),
        "decoder.layers.0.mlp.up_proj.weight": base.clone(),
    }

    linear_out = torch.cat([torch.eye(4), 2 * torch.eye(4)], dim=0)
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.linear_fc1",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(4), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", linear_out, vp_stage=0),
    )

    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_tensor_model_parallel_world_size",
        lambda: 1,
    )

    updated = bridge._merge_lora_adapter_weights(
        [Mock(config=SimpleNamespace(num_moe_experts=0))],
        converted,
        [adapter_weight],
    )
    torch.testing.assert_close(updated["decoder.layers.0.mlp.gate_proj.weight"], torch.eye(4))
    torch.testing.assert_close(updated["decoder.layers.0.mlp.up_proj.weight"], 2 * torch.eye(4))


def test_merge_lora_adapter_weights_fused_fc1_tp_aware(monkeypatch):
    bridge = DummyBridge()
    base = torch.zeros(4, 4)
    converted = {
        "decoder.layers.0.mlp.gate_proj.weight": base.clone(),
        "decoder.layers.0.mlp.up_proj.weight": base.clone(),
    }

    gate0 = torch.arange(0, 8, dtype=base.dtype).reshape(2, 4)
    up0 = torch.arange(100, 108, dtype=base.dtype).reshape(2, 4)
    gate1 = torch.arange(200, 208, dtype=base.dtype).reshape(2, 4)
    up1 = torch.arange(300, 308, dtype=base.dtype).reshape(2, 4)
    linear_out = torch.cat([gate0, up0, gate1, up1], dim=0)
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.linear_fc1",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(4), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", linear_out, vp_stage=0),
    )

    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_tensor_model_parallel_world_size",
        lambda: 2,
    )

    updated = bridge._merge_lora_adapter_weights(
        [Mock(config=SimpleNamespace(num_moe_experts=0))],
        converted,
        [adapter_weight],
    )
    expected_gate = torch.cat([gate0, gate1], dim=0)
    expected_up = torch.cat([up0, up1], dim=0)
    torch.testing.assert_close(updated["decoder.layers.0.mlp.gate_proj.weight"], expected_gate)
    torch.testing.assert_close(updated["decoder.layers.0.mlp.up_proj.weight"], expected_up)


def test_merge_lora_adapter_weights_non_expert_uses_regular_tp(monkeypatch):
    bridge = DummyBridge()
    converted = {"decoder.layers.0.self_attn.q_proj.weight": torch.zeros(288, 2048)}

    linear_in_full = torch.arange(24 * 2048, dtype=torch.float32).reshape(24, 2048)
    linear_out_full = torch.arange(288 * 24, dtype=torch.float32).reshape(288, 24)
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.self_attention.linear_q_proj",
        adapter_key=None,
        alpha=24,
        dim=24,
        linear_in_weight=MegatronWeightTuple("in", linear_in_full, vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", linear_out_full, vp_stage=0),
    )

    updated = bridge._merge_lora_adapter_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=0))],
        converted,
        [adapter_weight],
    )

    expected = linear_out_full @ linear_in_full
    torch.testing.assert_close(updated["decoder.layers.0.self_attn.q_proj.weight"], expected)


def test_merge_lora_adapter_weights_fused_fc1_minimax_w13(monkeypatch):
    bridge = DummyBridge()
    base = torch.zeros(4, 4)
    converted = {
        "model.layers.0.block_sparse_moe.experts.0.w1.weight": base.clone(),
        "model.layers.0.block_sparse_moe.experts.0.w3.weight": base.clone(),
    }

    linear_out = torch.cat([torch.eye(4), 2 * torch.eye(4)], dim=0)
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc1",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(4), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", linear_out, vp_stage=0),
    )

    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_tensor_parallel_world_size",
        lambda: 1,
    )

    updated = bridge._merge_lora_adapter_weights(
        [Mock(config=SimpleNamespace(num_moe_experts=1))],
        converted,
        [adapter_weight],
    )
    torch.testing.assert_close(updated["model.layers.0.block_sparse_moe.experts.0.w1.weight"], torch.eye(4))
    torch.testing.assert_close(updated["model.layers.0.block_sparse_moe.experts.0.w3.weight"], 2 * torch.eye(4))


def test_merge_lora_adapter_weights_qkv_split(monkeypatch):
    bridge = DummyBridge()
    config = SimpleNamespace(
        num_attention_heads=2,
        num_query_groups=1,
        kv_channels=None,
        hidden_size=4,
        attention_output_gate=False,
        num_moe_experts=0,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=2,
        linear_value_head_dim=2,
        kda_two_stage_gates=False,
    )
    megatron_model = [SimpleNamespace(config=config)]
    converted = {
        "q_proj.weight": torch.zeros(4, 4),
        "k_proj.weight": torch.zeros(2, 4),
        "v_proj.weight": torch.zeros(2, 4),
    }

    q_weight = torch.eye(4)
    k_weight = torch.ones(2, 4)
    v_weight = torch.full((2, 4), 2.0)
    linear_out = merge_qkv_weights(config, q_weight, k_weight, v_weight)

    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.self_attention.linear_qkv",
        adapter_key=None,
        alpha=4,
        dim=4,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(4), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", linear_out, vp_stage=0),
    )

    updated = bridge._merge_lora_adapter_weights(megatron_model, converted, [adapter_weight])
    torch.testing.assert_close(updated["q_proj.weight"], q_weight)
    torch.testing.assert_close(updated["k_proj.weight"], k_weight)
    torch.testing.assert_close(updated["v_proj.weight"], v_weight)


@pytest.mark.unit
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("trailing_shape", [(), (4,)])
@pytest.mark.parametrize("value_head_dim", [2, 4])
def test_split_kda_qkv_linear_out_weight(monkeypatch, tp_size, trailing_shape, value_head_dim):
    config = SimpleNamespace(
        kda_two_stage_gates=True,
        linear_num_key_heads=8,
        linear_num_value_heads=8,
        linear_key_head_dim=2,
        linear_value_head_dim=value_head_dim,
    )
    sections = [
        (torch.arange(rows, dtype=torch.float32) + offset)
        .reshape(rows, *([1] * len(trailing_shape)))
        .expand(rows, *trailing_shape)
        .clone()
        for rows, offset in ((16, 1), (16, 101), (8 * value_head_dim, 201))
    ]
    shards = [torch.cat([section.chunk(tp_size, dim=0)[rank] for section in sections]) for rank in range(tp_size)]
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_world_size", lambda: tp_size)
    actual = DummyBridge()._split_qkv_linear_out_weight([SimpleNamespace(config=config)], torch.cat(shards))
    for name, expected in zip(("q_proj", "k_proj", "v_proj"), sections, strict=True):
        torch.testing.assert_close(actual[name], expected, rtol=0, atol=0)


def test_merge_lora_adapter_weights_grouped_expert_missing_expert_idx(monkeypatch):
    bridge = DummyBridge()
    base = torch.zeros(2, 2)
    converted = {"model.layers.0.mlp.experts.down_proj.weight": base.clone()}

    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=2,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", 2 * torch.eye(2), vp_stage=0),
    )

    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 1,
    )

    updated = bridge._merge_lora_adapter_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=2))],
        converted,
        [adapter_weight],
    )

    torch.testing.assert_close(updated["model.layers.0.mlp.experts.down_proj.weight"], 2 * torch.eye(2))


def test_merge_lora_adapter_weights_grouped_expert_gate_up_proj_unfused(monkeypatch):
    bridge = DummyBridge()
    base = torch.zeros(2, 2)
    converted = {"model.language_model.layers.0.mlp.experts.gate_up_proj": base.clone()}

    adapter_weight = AdapterWeight(
        global_base_prefix="language_model.decoder.layers.0.mlp.experts.linear_fc1",
        adapter_key=None,
        alpha=2,
        dim=2,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", 2 * torch.eye(2), vp_stage=0),
    )

    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 1,
    )

    updated = bridge._merge_lora_adapter_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=2))],
        converted,
        [adapter_weight],
    )

    torch.testing.assert_close(updated["model.language_model.layers.0.mlp.experts.gate_up_proj"], 2 * torch.eye(2))


def test_merge_lora_adapter_weights_grouped_expert_per_expert_tensors(monkeypatch):
    bridge = DummyBridge()
    converted = {
        "model.layers.0.mlp.experts.0.down_proj.weight": torch.zeros(2, 2),
        "model.layers.0.mlp.experts.1.down_proj.weight": torch.zeros(2, 2),
    }

    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=2,
        linear_in_weight=MegatronWeightTuple(
            "in",
            torch.stack([torch.eye(2), 2 * torch.eye(2)], dim=0),
            vp_stage=0,
        ),
        linear_out_weight=MegatronWeightTuple(
            "out",
            torch.stack([torch.eye(2), 3 * torch.eye(2)], dim=0),
            vp_stage=0,
        ),
    )

    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 1,
    )

    updated = bridge._merge_lora_adapter_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=2))],
        converted,
        [adapter_weight],
    )

    torch.testing.assert_close(updated["model.layers.0.mlp.experts.0.down_proj.weight"], torch.eye(2))
    torch.testing.assert_close(updated["model.layers.0.mlp.experts.1.down_proj.weight"], 6 * torch.eye(2))


def test_merge_lora_adapter_weights_grouped_expert_fused_fc1_uses_expert_tp(monkeypatch):
    bridge = DummyBridge()
    converted = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(2, 4),
        "model.layers.0.mlp.experts.0.up_proj.weight": torch.zeros(2, 4),
    }

    linear_in_full = torch.arange(32, dtype=torch.float32).reshape(8, 4)
    gate_local = torch.arange(16, 32, dtype=torch.float32).reshape(2, 8)
    up_local = torch.arange(32, 48, dtype=torch.float32).reshape(2, 8)
    linear_out_local = torch.cat([gate_local, up_local], dim=0)

    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc1",
        adapter_key=None,
        alpha=8,
        dim=8,
        linear_in_weight=MegatronWeightTuple(
            "in",
            torch.stack([linear_in_full, linear_in_full + 100], dim=0),
            vp_stage=0,
        ),
        linear_out_weight=MegatronWeightTuple(
            "out",
            torch.stack([linear_out_local, linear_out_local + 100], dim=0),
            vp_stage=0,
        ),
    )

    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 1,
    )

    updated = bridge._merge_lora_adapter_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=2))],
        converted,
        [adapter_weight],
    )

    expected_gate = gate_local @ linear_in_full
    expected_up = up_local @ linear_in_full

    torch.testing.assert_close(updated["model.layers.0.mlp.experts.0.gate_proj.weight"], expected_gate)
    torch.testing.assert_close(updated["model.layers.0.mlp.experts.0.up_proj.weight"], expected_up)


def test_select_expert_adapter_weight_per_expert_gathered_tensor(monkeypatch):
    bridge = DummyBridge()
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 2,
    )

    gathered = [
        torch.stack([torch.full((2, 2), 1.0), torch.full((2, 2), 2.0)], dim=0),
        torch.stack([torch.full((2, 2), 3.0), torch.full((2, 2), 4.0)], dim=0),
    ]

    selected = bridge._select_expert_adapter_weight(
        gathered[0],
        gathered,
        expert_idx=3,
        num_experts=4,
    )
    torch.testing.assert_close(selected, torch.full((2, 2), 4.0))


def _set_expert_parallel(monkeypatch, size):
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: size,
    )


def test_merge_lora_adapter_weights_sequential_expert_takes_each_ep_ranks_adapter(monkeypatch):
    bridge = DummyBridge()
    # Local expert 1 of 2 per rank: global experts 1 (EP rank 0) and 3 (EP rank 1), both gathered here.
    converted = {
        "model.layers.0.mlp.experts.1.down_proj.weight": torch.zeros(2, 2),
        "model.layers.0.mlp.experts.3.down_proj.weight": torch.zeros(2, 2),
    }
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.local_experts.1.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=2,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", torch.eye(2), vp_stage=0),
    )
    _set_expert_parallel(monkeypatch, 2)
    # This rank's adapter, then EP rank 1's.
    monkeypatch.setattr(bridge, "_gather_expert_adapter_weight", lambda weight: [weight, 3 * weight])

    updated = bridge._merge_lora_adapter_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=4))], converted, [adapter_weight]
    )

    torch.testing.assert_close(updated["model.layers.0.mlp.experts.1.down_proj.weight"], torch.eye(2))
    torch.testing.assert_close(updated["model.layers.0.mlp.experts.3.down_proj.weight"], 9 * torch.eye(2))


def test_merge_canonical_adapter_sequential_expert_takes_each_ep_ranks_adapter(monkeypatch):
    bridge = DummyBridge()
    converted = {
        "model.layers.0.mlp.experts.0.gate_proj.weight": torch.zeros(2, 2),
        "model.layers.0.mlp.experts.2.gate_proj.weight": torch.zeros(2, 2),
    }
    adapter_gate = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.local_experts.0.linear_fc1",
        adapter_key="adapter_gate",
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in_gate", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out_gate", torch.ones(2, 2), vp_stage=0),
    )
    _set_expert_parallel(monkeypatch, 2)
    monkeypatch.setattr(bridge, "_gather_expert_adapter_weight", lambda weight: [weight, 2 * weight])

    updated = bridge._merge_canonical_adapter_from_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=4))], converted, [adapter_gate]
    )

    torch.testing.assert_close(updated["model.layers.0.mlp.experts.0.gate_proj.weight"], torch.ones(2, 2))
    torch.testing.assert_close(updated["model.layers.0.mlp.experts.2.gate_proj.weight"], 4 * torch.ones(2, 2))


# ERNIE 4.5 VL's vision pool: Megatron vision expert j is HF expert j + num_moe_experts.
_ERNIE_VISION_EXPERTS = "language_model.decoder.layers.1.mlp.vision_moe_layer.experts.local_experts"


def test_merge_lora_adapter_weights_offset_expert_pool_takes_each_ep_ranks_adapter(monkeypatch):
    bridge = DummyBridge()
    # Vision local expert 1 of 2 per rank: vision experts 1 (EP rank 0) and 3 (EP rank 1), HF experts 5 and 7.
    converted = {
        "model.layers.1.mlp.experts.5.down_proj.weight": torch.zeros(2, 2),
        "model.layers.1.mlp.experts.7.down_proj.weight": torch.zeros(2, 2),
    }
    adapter_weight = AdapterWeight(
        global_base_prefix=f"{_ERNIE_VISION_EXPERTS}.1.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=2,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", torch.eye(2), vp_stage=0),
    )
    _set_expert_parallel(monkeypatch, 2)
    monkeypatch.setattr(bridge, "_gather_expert_adapter_weight", lambda weight: [weight, 3 * weight])

    updated = bridge._merge_lora_adapter_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=4))], converted, [adapter_weight]
    )

    torch.testing.assert_close(updated["model.layers.1.mlp.experts.5.down_proj.weight"], torch.eye(2))
    torch.testing.assert_close(updated["model.layers.1.mlp.experts.7.down_proj.weight"], 9 * torch.eye(2))


def test_merge_canonical_adapter_offset_expert_pool_takes_each_ep_ranks_adapter(monkeypatch):
    bridge = DummyBridge()
    # Vision local expert 0 of 2 per rank: vision experts 0 and 2, HF experts 4 and 6.
    converted = {
        "model.layers.1.mlp.experts.4.gate_proj.weight": torch.zeros(2, 2),
        "model.layers.1.mlp.experts.6.gate_proj.weight": torch.zeros(2, 2),
    }
    adapter_gate = AdapterWeight(
        global_base_prefix=f"{_ERNIE_VISION_EXPERTS}.0.linear_fc1",
        adapter_key="adapter_gate",
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in_gate", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out_gate", torch.ones(2, 2), vp_stage=0),
    )
    _set_expert_parallel(monkeypatch, 2)
    monkeypatch.setattr(bridge, "_gather_expert_adapter_weight", lambda weight: [weight, 2 * weight])

    updated = bridge._merge_canonical_adapter_from_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=4))], converted, [adapter_gate]
    )

    torch.testing.assert_close(updated["model.layers.1.mlp.experts.4.gate_proj.weight"], torch.ones(2, 2))
    torch.testing.assert_close(updated["model.layers.1.mlp.experts.6.gate_proj.weight"], 4 * torch.ones(2, 2))


def test_stream_adapter_weights_sequential_expert_emits_every_ep_ranks_adapter(monkeypatch):
    bridge = DummyBridge()
    prefix = "decoder.layers.0.mlp.experts.local_experts.1.linear_fc2"
    adapter_task = AdapterWeightConversionTask(
        global_base_prefix=prefix,
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_task=WeightConversionTask(
            param_name="local_in", global_param_name=f"{prefix}.adapter.linear_in.weight", mapping=Mock()
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out", global_param_name=f"{prefix}.adapter.linear_out.weight", mapping=Mock()
        ),
    )
    adapter_weight = AdapterWeight(
        global_base_prefix=prefix,
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_weight=MegatronWeightTuple("local_in", torch.full((2, 2), 1.0), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("local_out", torch.full((2, 2), 10.0), vp_stage=0),
    )
    monkeypatch.setattr(bridge, "build_adapter_conversion_tasks", lambda *_args, **_kwargs: {prefix: [adapter_task]})
    monkeypatch.setattr(bridge, "materialize_adapter_weights", lambda *_: [adapter_weight])
    # The HF name follows the Megatron prefix's expert index.
    monkeypatch.setattr(
        bridge,
        "_get_base_hf_param_names_for_adapter",
        lambda _registry, base_prefix, _key, _suffix: [
            f"model.layers.0.mlp.experts.{base_prefix.split('.local_experts.')[1].split('.')[0]}.down_proj.weight"
        ],
    )
    _set_expert_parallel(monkeypatch, 2)
    # Local expert 1 is global expert 1 on EP rank 0 and global expert 3 on EP rank 1.
    monkeypatch.setattr(bridge, "_gather_expert_adapter_weight", lambda weight: [weight, weight + 1])

    weights = {
        w.param_name: w.weight
        for w in bridge.stream_adapter_weights_megatron_to_hf(
            [SimpleNamespace(config=SimpleNamespace(num_moe_experts=4))], cpu=False, show_progress=False
        )
    }

    assert sorted(weights) == [
        "model.layers.0.mlp.experts.1.down_proj.lora_A.weight",
        "model.layers.0.mlp.experts.1.down_proj.lora_B.weight",
        "model.layers.0.mlp.experts.3.down_proj.lora_A.weight",
        "model.layers.0.mlp.experts.3.down_proj.lora_B.weight",
    ]
    torch.testing.assert_close(
        weights["model.layers.0.mlp.experts.1.down_proj.lora_A.weight"], torch.full((2, 2), 1.0)
    )
    torch.testing.assert_close(
        weights["model.layers.0.mlp.experts.1.down_proj.lora_B.weight"], torch.full((2, 2), 10.0)
    )
    torch.testing.assert_close(
        weights["model.layers.0.mlp.experts.3.down_proj.lora_A.weight"], torch.full((2, 2), 2.0)
    )
    torch.testing.assert_close(
        weights["model.layers.0.mlp.experts.3.down_proj.lora_B.weight"], torch.full((2, 2), 11.0)
    )


@pytest.mark.parametrize("ep_size, found", [(2, True), (1, False)])
def test_adapter_tasks_for_base_finds_a_sequential_expert_by_its_local_index(monkeypatch, ep_size, found):
    tasks = {"decoder.layers.0.mlp.experts.local_experts.1.linear_fc1": ["fc1 adapter"]}
    monkeypatch.setattr(model_bridge_module, "_get_ep_group", lambda _models: "ep group")
    monkeypatch.setattr(model_bridge_module, "get_pg_size", lambda _group: ep_size)
    config = SimpleNamespace(num_moe_experts=4)

    def find(prefix):
        return model_bridge_module._adapter_tasks_for_base(tasks, prefix, [Mock()], config)

    # With 2 experts per rank, global expert 3 is local expert 1 of expert-parallel rank 1. The index comes from
    # the global name alone, the only one a pipeline stage that does not own the layer has.
    assert find("decoder.layers.0.mlp.experts.local_experts.3.linear_fc1") == (["fc1 adapter"] if found else None)
    assert find("decoder.layers.0.mlp.experts.local_experts.1.linear_fc1") == ["fc1 adapter"]
    assert find("decoder.layers.0.mlp.linear_fc1") is None


def test_merge_canonical_adapter_from_weights(monkeypatch):
    bridge = DummyBridge()
    converted = {
        "decoder.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2),
        "decoder.layers.0.self_attn.k_proj.weight": torch.zeros(1, 2),
        "decoder.layers.0.self_attn.v_proj.weight": torch.zeros(1, 2),
    }

    adapter_q = AdapterWeight(
        global_base_prefix="decoder.layers.0.self_attn.linear_qkv",
        adapter_key="adapter_q",
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in_q", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out_q", torch.ones(2, 2), vp_stage=0),
    )
    adapter_k = AdapterWeight(
        global_base_prefix="decoder.layers.0.self_attn.linear_qkv",
        adapter_key="adapter_k",
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in_k", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out_k", 2 * torch.ones(1, 2), vp_stage=0),
    )
    adapter_v = AdapterWeight(
        global_base_prefix="decoder.layers.0.self_attn.linear_qkv",
        adapter_key="adapter_v",
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in_v", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out_v", 3 * torch.ones(1, 2), vp_stage=0),
    )

    megatron_model = [SimpleNamespace(config=SimpleNamespace(num_moe_experts=0))]
    updated = bridge._merge_canonical_adapter_from_weights(
        megatron_model,
        converted,
        [adapter_q, adapter_k, adapter_v],
    )
    torch.testing.assert_close(updated["decoder.layers.0.self_attn.q_proj.weight"], torch.ones(2, 2))
    torch.testing.assert_close(updated["decoder.layers.0.self_attn.k_proj.weight"], 2 * torch.ones(1, 2))
    torch.testing.assert_close(updated["decoder.layers.0.self_attn.v_proj.weight"], 3 * torch.ones(1, 2))


def test_merge_partial_canonical_adapter_preserves_unselected_projection():
    bridge = DummyBridge()
    converted = {
        "model.layers.0.self_attn.q_proj.weight": torch.zeros(2, 2),
        "model.layers.0.self_attn.k_proj.weight": torch.zeros(1, 2),
        "model.layers.0.self_attn.v_proj.weight": torch.full((1, 2), 9.0),
    }
    adapter_q = AdapterWeight(
        global_base_prefix="decoder.layers.0.self_attention.linear_qkv",
        adapter_key="adapter_q",
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in_q", torch.tensor([[1.0, 2.0]]), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out_q", torch.ones(2, 1), vp_stage=0),
    )
    adapter_k = AdapterWeight(
        global_base_prefix="decoder.layers.0.self_attention.linear_qkv",
        adapter_key="adapter_k",
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in_k", torch.tensor([[1.0, 2.0]]), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out_k", 2 * torch.ones(1, 1), vp_stage=0),
    )

    updated = bridge._merge_lora_adapter_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=0))],
        converted,
        [adapter_q, adapter_k],
    )

    torch.testing.assert_close(updated["model.layers.0.self_attn.q_proj.weight"], torch.tensor([[1.0, 2.0]] * 2))
    torch.testing.assert_close(updated["model.layers.0.self_attn.k_proj.weight"], torch.tensor([[2.0, 4.0]]))
    torch.testing.assert_close(updated["model.layers.0.self_attn.v_proj.weight"], torch.full((1, 2), 9.0))


def test_merge_single_canonical_adapter_preserves_unselected_projection():
    bridge = DummyBridge()
    converted = {
        "model.layers.0.mlp.gate_proj.weight": torch.full((2, 2), 7.0),
        "model.layers.0.mlp.up_proj.weight": torch.zeros(2, 2),
    }
    adapter_up = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.linear_fc1",
        adapter_key="adapter_up",
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in_up", torch.tensor([[1.0, 2.0]]), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out_up", torch.ones(2, 1), vp_stage=0),
    )

    updated = bridge._merge_lora_adapter_weights(
        [SimpleNamespace(config=SimpleNamespace(num_moe_experts=0))],
        converted,
        [adapter_up],
    )

    torch.testing.assert_close(updated["model.layers.0.mlp.gate_proj.weight"], torch.full((2, 2), 7.0))
    torch.testing.assert_close(updated["model.layers.0.mlp.up_proj.weight"], torch.tensor([[1.0, 2.0]] * 2))


def test_column_parallel_mapping_gathers_3d_expert_adapter_along_tp(monkeypatch):
    mapping = ColumnParallelMapping(
        "decoder.layers.0.mlp.experts.linear_fc1.adapter.linear_out.weight",
        "hf_param",
    )

    monkeypatch.setattr(ColumnParallelMapping, "broadcast_from_pp_rank", lambda self, tensor, cache_key=None: tensor)
    monkeypatch.setattr(ColumnParallelMapping, "tp_size", property(lambda self: 2))
    monkeypatch.setattr(
        ColumnParallelMapping,
        "gather_from_tp_ranks",
        lambda self, tensor: [tensor, 2 * tensor],
    )

    local_weight = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)
    result = mapping.megatron_to_hf(local_weight, None)

    expected = torch.cat([local_weight, 2 * local_weight], dim=0)
    torch.testing.assert_close(result["hf_param"], expected)


def test_row_parallel_mapping_gathers_3d_expert_adapter_along_tp(monkeypatch):
    mapping = RowParallelMapping(
        "decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_in.weight",
        "hf_param",
    )

    monkeypatch.setattr(RowParallelMapping, "broadcast_from_pp_rank", lambda self, tensor, cache_key=None: tensor)
    monkeypatch.setattr(RowParallelMapping, "tp_size", property(lambda self: 2))
    monkeypatch.setattr(
        RowParallelMapping,
        "gather_from_tp_ranks",
        lambda self, tensor: [tensor, 2 * tensor],
    )

    local_weight = torch.arange(8, dtype=torch.float32).reshape(2, 2, 2)
    result = mapping.megatron_to_hf(local_weight, None)

    expected = torch.cat([local_weight, 2 * local_weight], dim=1)
    torch.testing.assert_close(result["hf_param"], expected)


def test_global_param_names_skip_adapter(monkeypatch):
    bridge = DummyBridge()

    class DummyGroup:
        def size(self):
            return 1

        def rank(self):
            return 0

    fake_param = torch.nn.Parameter(torch.zeros(1, 1))

    class FakeModel:
        def __init__(self):
            self.config = SimpleNamespace()

        def named_parameters(self):
            return [
                ("decoder.layers.0.mlp.adapter.linear_in.weight", fake_param),
                ("decoder.layers.0.mlp.linear_fc1.to_wrap.weight", fake_param),
            ]

    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.parallel_state.get_pipeline_model_parallel_group",
        lambda: DummyGroup(),
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.persistent_buffers",
        lambda *_: [],
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge._megatron_local_name_to_global",
        lambda *_args, **_kwargs: _args[2],
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.unwrap_model",
        lambda models: models if isinstance(models, list) else [models],
    )
    monkeypatch.setattr(
        "torch.distributed.all_gather_object",
        lambda output, obj, group=None: output.__setitem__(0, obj),
    )

    names = bridge._megatron_global_param_names_all_pp_ranks([FakeModel()])
    assert names == ["decoder.layers.0.mlp.linear_fc1.to_wrap.weight"]


def test_megatron_global_adapters_info_all_pp_ranks(monkeypatch):
    bridge = DummyBridge()

    class DummyGroup:
        def size(self):
            return 1

        def rank(self):
            return 0

    class FakeAdapter:
        def __init__(self):
            self.linear_in = SimpleNamespace(weight=torch.ones(2, 2))
            self.linear_out = SimpleNamespace(weight=torch.ones(2, 2))
            self.input_is_parallel = True
            self.base_linear_is_parallel = False
            self.alpha = 8
            self.dim = 2

    class FakeModel:
        def __init__(self):
            self.config = SimpleNamespace()
            param = torch.nn.Parameter(torch.zeros(2, 2))
            self._params = [
                ("decoder.layers.0.mlp.linear_fc1.adapter.linear_in.weight", param),
                ("decoder.layers.0.mlp.linear_fc1.adapter.linear_out.weight", param),
            ]

        def named_parameters(self):
            return self._params

        def named_modules(self):
            # No submodules required for this test
            return []

    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.parallel_state.get_pipeline_model_parallel_group",
        lambda: DummyGroup(),
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.parallel_state.get_pipeline_model_parallel_rank",
        lambda: 0,
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.persistent_buffers",
        lambda *_: [],
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.persistent_buffers",
        lambda *_: [],
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge._megatron_local_name_to_global",
        lambda *_args, **_kwargs: _args[2],
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.unwrap_model",
        lambda models: models if isinstance(models, list) else [models],
    )
    monkeypatch.setattr(
        "torch.distributed.all_gather_object",
        lambda output, obj, group=None: output.__setitem__(0, obj),
    )

    adapter = FakeAdapter()
    monkeypatch.setattr(bridge, "_get_adapter_wrap_module", lambda *_: (adapter, None))

    info = bridge._megatron_global_adapters_info_all_pp_ranks([FakeModel()])
    assert len(info) == 1
    (
        global_base_name,
        local_base_prefix,
        input_is_parallel,
        base_linear_is_parallel,
        requires_expert_splits,
        alpha,
        dim,
        pp_rank,
        vp_stage,
    ) = info[0]
    assert global_base_name == "decoder.layers.0.mlp.linear_fc1.adapter"
    assert local_base_prefix == "decoder.layers.0.mlp.linear_fc1"
    assert input_is_parallel is True and base_linear_is_parallel is True
    assert requires_expert_splits is False
    assert alpha == 8 and dim == 2 and pp_rank == 0 and vp_stage == 0


def test_construct_adapters_names():
    bridge = DummyBridge()
    linear_in, linear_out = bridge._construct_adapters_names("decoder.layers.0.mlp.linear_fc1", None)
    assert linear_in == "decoder.layers.0.mlp.linear_fc1.adapter.linear_in.weight"
    assert linear_out == "decoder.layers.0.mlp.linear_fc1.adapter.linear_out.weight"

    linear_in_k, linear_out_k = bridge._construct_adapters_names("decoder.layers.0.attn.q_proj", "adapter_q")
    assert linear_in_k.endswith("adapter_q.linear_in.weight")
    assert linear_out_k.endswith("adapter_q.linear_out.weight")


def test_make_lora_param_name_without_weight_suffix():
    bridge = DummyBridge()
    base_name = "model.layers.0.mlp.experts.down_proj"
    assert bridge._make_lora_param_name(base_name, ".linear_in.weight") == base_name + ".lora_A.weight"
    assert bridge._make_lora_param_name(base_name, ".linear_out.weight") == base_name + ".lora_B.weight"


def test_resolve_hf_adapter_param_name_without_weight_suffix():
    bridge = DummyBridge()
    registry = MegatronMappingRegistry(
        AutoMapping(
            megatron_param="decoder.layers.*.mlp.linear_fc1.weight",
            hf_param="model.layers.*.mlp.experts.gate_up_proj",
        )
    )

    name = bridge._resolve_hf_adapter_param_name(
        registry,
        "decoder.layers.0.mlp.linear_fc1",
        ".linear_in.weight",
        ".weight",
        None,
    )
    assert name == "model.layers.0.mlp.experts.gate_up_proj.lora_A.weight"


def test_build_adapter_conversion_tasks(monkeypatch):
    bridge = DummyBridge()
    bridge.hf_pretrained = SimpleNamespace()
    bridge.hf_config = bridge.hf_pretrained

    adapters_info = [
        (
            "decoder.layers.0.mlp.linear_fc1.adapter",
            "decoder.layers.0.mlp.linear_fc1",
            False,
            False,
            False,
            4,
            8,
            0,
            0,
        )
    ]

    adapter = SimpleNamespace(
        linear_in=SimpleNamespace(weight=torch.ones(2, 2)),
        linear_out=SimpleNamespace(weight=torch.ones(2, 2)),
        alpha=4,
        dim=8,
    )

    monkeypatch.setattr(bridge, "_megatron_global_adapters_info_all_pp_ranks", lambda *_: adapters_info)
    monkeypatch.setattr(bridge, "_get_adapter_wrap_module", lambda *_: (adapter, None))
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.parallel_state.get_pipeline_model_parallel_rank",
        lambda: 0,
    )

    # Provide a minimal mapping so adapter base lookups succeed during task construction.
    registry = MegatronMappingRegistry(
        AutoMapping(
            megatron_param="decoder.layers.*.mlp.linear_fc1.weight",
            hf_param="decoder.layers.*.mlp.linear_fc1.weight",
        )
    )
    monkeypatch.setattr(bridge, "mapping_registry", lambda: registry)

    tasks_by_base = bridge.build_adapter_conversion_tasks([Mock()])
    assert "decoder.layers.0.mlp.linear_fc1" in tasks_by_base
    tasks = tasks_by_base["decoder.layers.0.mlp.linear_fc1"]
    assert len(tasks) == 1
    task = tasks[0]
    assert task.adapter_key is None
    assert task.linear_in_task.param_weight.shape == torch.Size([2, 2])
    assert task.linear_out_task.param_weight.shape == torch.Size([2, 2])


def test_mamba_in_proj_adapter_linear_out_is_gathered_per_component(monkeypatch):
    """lora_B of a TP-sharded Mamba in_proj must follow the base's z|x|B|C|dt layout."""
    bridge = DummyBridge()
    bridge.hf_pretrained = SimpleNamespace()
    bridge.hf_config = bridge.hf_pretrained

    adapters_info = [
        (
            "decoder.layers.0.mixer.in_proj.adapter",
            "decoder.layers.0.mixer.in_proj",
            False,
            True,
            False,
            4,
            8,
            0,
            0,
        )
    ]
    # d_inner=4, d_ssm=2, nheads=4 -> 16 rows; per TP rank (TP=2): z2 x2 B1 C1 dt2 = 8 rows.
    config = SimpleNamespace(mamba_num_heads=4, mamba_head_dim=1, mamba_state_dim=1, mamba_num_groups=2)
    local_linear_out = torch.arange(8, dtype=torch.float32).unsqueeze(1).repeat(1, 2)
    adapter = SimpleNamespace(
        linear_in=SimpleNamespace(weight=torch.ones(2, 3)),
        linear_out=SimpleNamespace(weight=local_linear_out, config=config),
    )

    monkeypatch.setattr(bridge, "_megatron_global_adapters_info_all_pp_ranks", lambda *_: adapters_info)
    monkeypatch.setattr(bridge, "_get_adapter_wrap_module", lambda *_: (adapter, None))
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.parallel_state.get_pipeline_model_parallel_rank",
        lambda: 0,
    )
    registry = MegatronMappingRegistry(
        MambaInProjMapping(
            megatron_param="decoder.layers.*.mixer.in_proj.weight",
            hf_param="backbone.layers.*.mixer.in_proj.weight",
        )
    )
    monkeypatch.setattr(bridge, "mapping_registry", lambda: registry)

    # Fake TP=2: rank 1 holds the same local layout as rank 0, offset by 100.
    monkeypatch.setattr(MegatronParamMapping, "tp_size", property(lambda self: 2))
    monkeypatch.setattr(MegatronParamMapping, "broadcast_from_pp_rank", lambda self, tensor, cache_key=None: tensor)
    monkeypatch.setattr(MegatronParamMapping, "broadcast_obj_from_pp_rank", lambda self, obj, cache_key=None: obj)
    monkeypatch.setattr(MegatronParamMapping, "gather_from_tp_ranks", lambda self, tensor: [tensor, tensor + 100])

    tasks = bridge.build_adapter_conversion_tasks([Mock()])["decoder.layers.0.mixer.in_proj"]
    linear_out = bridge.materialize_adapter_weights(tasks)[0].linear_out_weight.weight

    rank0_components = torch.split(local_linear_out, [2, 2, 1, 1, 2], dim=0)
    expected = torch.cat([torch.cat([c, c + 100], dim=0) for c in rank0_components], dim=0)
    torch.testing.assert_close(linear_out, expected)


def test_build_adapter_conversion_tasks_excludes_base_prefix_before_mapping(monkeypatch):
    bridge = DummyBridge()
    bridge.hf_pretrained = SimpleNamespace()
    bridge.hf_config = bridge.hf_pretrained

    adapters_info = [
        (
            "mtp.layers.0.mtp_model_layer.layers.0.self_attention.linear_proj.adapter",
            "mtp.layers.0.mtp_model_layer.layers.0.self_attention.linear_proj",
            False,
            False,
            False,
            4,
            8,
            0,
            0,
        )
    ]

    monkeypatch.setattr(bridge, "_megatron_global_adapters_info_all_pp_ranks", lambda *_: adapters_info)
    monkeypatch.setattr(bridge, "mapping_registry", lambda: MegatronMappingRegistry())

    tasks_by_base = bridge.build_adapter_conversion_tasks(
        [Mock()],
        exclude_adapter_base_prefixes=("mtp.layers",),
    )

    assert tasks_by_base == {}


def test_materialize_adapter_weights(monkeypatch):
    bridge = DummyBridge()

    class DummyMapping:
        def __init__(self, payload):
            self.payload = payload

        def megatron_to_hf(self, weight, module):
            return {"hf": self.payload}

    adapter_tasks = [
        AdapterWeightConversionTask(
            global_base_prefix="decoder.layers.0.mlp.linear_fc1",
            adapter_key=None,
            alpha=2,
            dim=4,
            linear_in_task=WeightConversionTask(
                param_name="in_name",
                global_param_name="in_name",
                mapping=DummyMapping(torch.ones(2, 2)),
                megatron_module=None,
                param_weight=None,
            ),
            linear_out_task=WeightConversionTask(
                param_name="out_name",
                global_param_name="out_name",
                mapping=DummyMapping(2 * torch.ones(2, 2)),
                megatron_module=None,
                param_weight=None,
            ),
        )
    ]

    materials = bridge.materialize_adapter_weights(adapter_tasks)
    assert len(materials) == 1
    assert torch.all(materials[0].linear_in_weight.weight == torch.ones(2, 2))
    assert torch.all(materials[0].linear_out_weight.weight == 2 * torch.ones(2, 2))


def test_materialize_adapter_weights_grouped_expert_fc1_uses_expert_tp_axis(monkeypatch):
    bridge = DummyBridge()

    linear_in_mapping = ColumnParallelMapping(
        "decoder.layers.0.mlp.experts.linear_fc1.adapter.linear_in.weight",
        "hf.in",
    )
    linear_out_mapping = ColumnParallelMapping(
        "decoder.layers.0.mlp.experts.linear_fc1.adapter.linear_out.weight",
        "hf.out",
    )

    monkeypatch.setattr(
        ColumnParallelMapping,
        "broadcast_from_pp_rank",
        lambda self, tensor, cache_key=None: tensor,
    )
    monkeypatch.setattr(ColumnParallelMapping, "maybe_dequantize", lambda self, tensor: tensor)
    monkeypatch.setattr(ColumnParallelMapping, "tp_size", property(lambda self: 2))
    monkeypatch.setattr(
        ColumnParallelMapping,
        "gather_from_tp_ranks",
        lambda self, tensor: [tensor, tensor + 100],
    )

    linear_in_local = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    linear_out_local = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2)
    adapter_tasks = [
        AdapterWeightConversionTask(
            global_base_prefix="decoder.layers.0.mlp.experts.linear_fc1",
            adapter_key=None,
            alpha=2,
            dim=4,
            linear_in_task=WeightConversionTask(
                param_name="in_name",
                global_param_name="decoder.layers.0.mlp.experts.linear_fc1.adapter.linear_in.weight",
                mapping=linear_in_mapping,
                megatron_module=None,
                param_weight=linear_in_local,
            ),
            linear_out_task=WeightConversionTask(
                param_name="out_name",
                global_param_name="decoder.layers.0.mlp.experts.linear_fc1.adapter.linear_out.weight",
                mapping=linear_out_mapping,
                megatron_module=None,
                param_weight=linear_out_local,
            ),
            requires_expert_splits=True,
        )
    ]

    materials = bridge.materialize_adapter_weights(adapter_tasks)

    torch.testing.assert_close(
        materials[0].linear_in_weight.weight,
        torch.cat([linear_in_local, linear_in_local + 100], dim=1),
    )
    torch.testing.assert_close(
        materials[0].linear_out_weight.weight,
        torch.cat([linear_out_local, linear_out_local + 100], dim=1),
    )


def test_materialize_adapter_weights_grouped_expert_fc2_uses_expert_tp_axis(monkeypatch):
    bridge = DummyBridge()

    linear_in_mapping = RowParallelMapping(
        "decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_in.weight",
        "hf.in",
    )
    linear_out_mapping = ColumnParallelMapping(
        "decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_out.weight",
        "hf.out",
    )

    monkeypatch.setattr(
        RowParallelMapping,
        "broadcast_from_pp_rank",
        lambda self, tensor, cache_key=None: tensor,
    )
    monkeypatch.setattr(RowParallelMapping, "maybe_dequantize", lambda self, tensor: tensor)
    monkeypatch.setattr(RowParallelMapping, "tp_size", property(lambda self: 2))
    monkeypatch.setattr(
        RowParallelMapping,
        "gather_from_tp_ranks",
        lambda self, tensor: [tensor, tensor + 100],
    )
    monkeypatch.setattr(
        ColumnParallelMapping,
        "broadcast_from_pp_rank",
        lambda self, tensor, cache_key=None: tensor,
    )
    monkeypatch.setattr(ColumnParallelMapping, "maybe_dequantize", lambda self, tensor: tensor)
    monkeypatch.setattr(ColumnParallelMapping, "tp_size", property(lambda self: 2))
    monkeypatch.setattr(
        ColumnParallelMapping,
        "gather_from_tp_ranks",
        lambda self, tensor: [tensor, tensor + 100],
    )

    linear_in_local = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    linear_out_local = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2)
    adapter_tasks = [
        AdapterWeightConversionTask(
            global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
            adapter_key=None,
            alpha=2,
            dim=4,
            linear_in_task=WeightConversionTask(
                param_name="in_name",
                global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_in.weight",
                mapping=linear_in_mapping,
                megatron_module=None,
                param_weight=linear_in_local,
            ),
            linear_out_task=WeightConversionTask(
                param_name="out_name",
                global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_out.weight",
                mapping=linear_out_mapping,
                megatron_module=None,
                param_weight=linear_out_local,
            ),
            requires_expert_splits=True,
        )
    ]

    materials = bridge.materialize_adapter_weights(adapter_tasks)

    torch.testing.assert_close(
        materials[0].linear_in_weight.weight,
        torch.cat([linear_in_local, linear_in_local + 100], dim=2),
    )
    torch.testing.assert_close(
        materials[0].linear_out_weight.weight,
        torch.cat([linear_out_local, linear_out_local + 100], dim=1),
    )


def test_materialize_adapter_weights_shared_expert_adapter_uses_regular_mapping(monkeypatch):
    bridge = DummyBridge()

    linear_in_mapping = Mock()
    linear_in_mapping.megatron_to_hf.return_value = {"hf.in": torch.ones(2, 3)}
    linear_out_mapping = Mock()
    linear_out_mapping.megatron_to_hf.return_value = {"hf.out": 2 * torch.ones(4, 2)}

    adapter_tasks = [
        AdapterWeightConversionTask(
            global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
            adapter_key=None,
            alpha=2,
            dim=4,
            linear_in_task=WeightConversionTask(
                param_name="in_name",
                global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_in.weight",
                mapping=linear_in_mapping,
                megatron_module=None,
                param_weight=torch.zeros(2, 3),
            ),
            linear_out_task=WeightConversionTask(
                param_name="out_name",
                global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_out.weight",
                mapping=linear_out_mapping,
                megatron_module=None,
                param_weight=torch.zeros(4, 2),
            ),
        )
    ]

    materialize_grouped = Mock(
        side_effect=AssertionError("shared expert adapters should not use grouped materialization")
    )
    monkeypatch.setattr(bridge, "_materialize_grouped_expert_adapter_tensor", materialize_grouped)

    materials = bridge.materialize_adapter_weights(adapter_tasks)

    linear_in_mapping.megatron_to_hf.assert_called_once()
    linear_out_mapping.megatron_to_hf.assert_called_once()
    materialize_grouped.assert_not_called()
    torch.testing.assert_close(materials[0].linear_in_weight.weight, torch.ones(2, 3))
    torch.testing.assert_close(materials[0].linear_out_weight.weight, 2 * torch.ones(4, 2))


def test_stream_adapter_weights_megatron_to_hf(monkeypatch):
    bridge = DummyBridge()
    bridge.hf_pretrained = SimpleNamespace()
    bridge.hf_config = bridge.hf_pretrained

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="decoder.layers.0.mlp.linear_fc1",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="decoder.layers.0.mlp.linear_fc1.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="decoder.layers.0.mlp.linear_fc1.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )

    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.linear_fc1",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_weight=MegatronWeightTuple("local_in", torch.ones(2, 2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("local_out", 2 * torch.ones(2, 2), vp_stage=0),
    )

    monkeypatch.setattr(
        bridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"decoder.layers.0.mlp.linear_fc1": [adapter_task]},
    )
    monkeypatch.setattr(
        bridge,
        "materialize_adapter_weights",
        lambda *_: [adapter_weight],
    )

    # Provide a base HF weight name so stream_adapter_weights_megatron_to_hf can
    # translate it into lora_A/lora_B names.
    monkeypatch.setattr(
        bridge,
        "_get_base_hf_param_names_for_adapter",
        lambda *_args, **_kwargs: ["model.layers.0.mlp.linear_fc1.weight"],
    )

    megatron_model = [SimpleNamespace(config=SimpleNamespace(num_moe_experts=0))]
    weights = list(
        bridge.stream_adapter_weights_megatron_to_hf(
            megatron_model,
            cpu=False,
            show_progress=False,
        )
    )
    assert len(weights) == 2
    assert weights[0].param_name.endswith("lora_A.weight")
    assert weights[1].param_name.endswith("lora_B.weight")
    torch.testing.assert_close(weights[0].weight, torch.ones(2, 2))
    torch.testing.assert_close(weights[1].weight, 2 * torch.ones(2, 2))


def test_stream_adapter_weights_megatron_to_hf_with_megatron_names(monkeypatch):
    bridge = DummyBridge()
    bridge.hf_pretrained = SimpleNamespace()
    bridge.hf_config = bridge.hf_pretrained

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="decoder.layers.0.mlp.linear_fc1",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="decoder.layers.0.mlp.linear_fc1.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="decoder.layers.0.mlp.linear_fc1.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.linear_fc1",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_weight=MegatronWeightTuple(
            "decoder.layers.0.mlp.linear_fc1.adapter.linear_in.weight", torch.ones(2, 2), vp_stage=0
        ),
        linear_out_weight=MegatronWeightTuple(
            "decoder.layers.0.mlp.linear_fc1.adapter.linear_out.weight", 2 * torch.ones(2, 2), vp_stage=0
        ),
    )
    monkeypatch.setattr(
        bridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"decoder.layers.0.mlp.linear_fc1": [adapter_task]},
    )
    monkeypatch.setattr(bridge, "materialize_adapter_weights", lambda *_: [adapter_weight])
    monkeypatch.setattr(
        bridge,
        "_get_base_hf_param_names_for_adapter",
        lambda *_args, **_kwargs: ["model.layers.0.mlp.linear_fc1.weight"],
    )
    megatron_model = [SimpleNamespace(config=SimpleNamespace(num_moe_experts=0))]

    plain = list(bridge.stream_adapter_weights_megatron_to_hf(megatron_model, cpu=False, show_progress=False))
    assert [type(w) for w in plain] == [HFWeightTuple, HFWeightTuple]

    sourced = list(
        bridge.stream_adapter_weights_megatron_to_hf(
            megatron_model, cpu=False, show_progress=False, with_megatron_names=True
        )
    )
    assert [type(w) for w in sourced] == [HFSourcedWeightTuple, HFSourcedWeightTuple]
    assert sourced[0].param_name.endswith("lora_A.weight")
    assert sourced[0].megatron_param_names == ("decoder.layers.0.mlp.linear_fc1.adapter.linear_in.weight",)
    assert sourced[0].megatron_param_name == "decoder.layers.0.mlp.linear_fc1.adapter.linear_in.weight"
    assert sourced[1].param_name.endswith("lora_B.weight")
    assert sourced[1].megatron_param_names == ("decoder.layers.0.mlp.linear_fc1.adapter.linear_out.weight",)
    assert sourced[1].megatron_param_name == "decoder.layers.0.mlp.linear_fc1.adapter.linear_out.weight"
    torch.testing.assert_close(sourced[0].weight, torch.ones(2, 2))
    torch.testing.assert_close(sourced[1].weight, 2 * torch.ones(2, 2))


def test_stream_adapter_weights_megatron_to_hf_qkv(monkeypatch):
    bridge = DummyBridge()
    bridge.hf_pretrained = SimpleNamespace()
    bridge.hf_config = bridge.hf_pretrained

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="decoder.layers.0.self_attn.linear_qkv",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="decoder.layers.0.self_attn.linear_qkv.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="decoder.layers.0.self_attn.linear_qkv.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )

    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.self_attn.linear_qkv",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_weight=MegatronWeightTuple("local_in", torch.ones(2, 2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("local_out", torch.ones(6, 2), vp_stage=0),
    )

    monkeypatch.setattr(
        bridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"decoder.layers.0.self_attn.linear_qkv": [adapter_task]},
    )
    monkeypatch.setattr(bridge, "materialize_adapter_weights", lambda *_: [adapter_weight])
    monkeypatch.setattr(
        bridge,
        "_get_base_hf_param_names_for_adapter",
        lambda *_: [
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.0.self_attn.k_proj.weight",
            "model.layers.0.self_attn.v_proj.weight",
        ],
    )

    qkv_slices = {
        "q_proj": torch.full((2, 2), 1.0),
        "k_proj": torch.full((2, 2), 2.0),
        "v_proj": torch.full((2, 2), 3.0),
    }
    monkeypatch.setattr(bridge, "_split_qkv_linear_out_weight", lambda *_: qkv_slices)

    weights = list(
        bridge.stream_adapter_weights_megatron_to_hf(
            [SimpleNamespace(config=SimpleNamespace(num_moe_experts=0))],
            cpu=False,
            show_progress=False,
        )
    )

    assert len(weights) == 6
    names = [w.param_name for w in weights]
    assert names[0].endswith("q_proj.lora_A.weight")
    assert names[1].endswith("q_proj.lora_B.weight")
    assert names[2].endswith("k_proj.lora_A.weight")
    assert names[3].endswith("k_proj.lora_B.weight")
    assert names[4].endswith("v_proj.lora_A.weight")
    assert names[5].endswith("v_proj.lora_B.weight")

    torch.testing.assert_close(weights[0].weight, torch.ones(2, 2))
    torch.testing.assert_close(weights[1].weight, qkv_slices["q_proj"])
    torch.testing.assert_close(weights[3].weight, qkv_slices["k_proj"])


@pytest.mark.unit
@pytest.mark.parametrize("tp_size", [1, 2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("value_head_dim", [2, 4])
def test_stream_kda_adapter_weights_preserves_tp_projection_order(monkeypatch, tp_size, dtype, value_head_dim):
    from megatron.bridge.models.glm5next.glm53flash_bridge import _ColumnParallelConcatMapping

    bridge = DummyBridge()
    prefix = "decoder.layers.0.self_attention.in_proj"
    hf_prefix = "model.layers.0.self_attn"
    projection_names = ("q_proj", "k_proj", "v_proj")
    config = SimpleNamespace(
        num_moe_experts=0,
        kda_two_stage_gates=True,
        linear_num_key_heads=8,
        linear_num_value_heads=8,
        linear_key_head_dim=2,
        linear_value_head_dim=value_head_dim,
    )
    linear_in = torch.eye(8, dtype=dtype)
    sections = [
        (torch.arange(rows * 8).reshape(rows, 8) + offset).to(dtype)
        for rows, offset in ((16, 1), (16, 129), (8 * value_head_dim, 257))
    ]
    in_shards = list(linear_in.chunk(tp_size, dim=0))
    out_shards = [torch.cat([section.chunk(tp_size, dim=0)[rank] for section in sections]) for rank in range(tp_size)]
    adapter = SimpleNamespace(
        linear_in=SimpleNamespace(weight=in_shards[0]),
        linear_out=SimpleNamespace(weight=out_shards[0]),
    )
    registry = MegatronMappingRegistry(
        _ColumnParallelConcatMapping(f"{prefix}.weight", [f"{hf_prefix}.{name}.weight" for name in projection_names])
    )
    monkeypatch.setattr(bridge, "mapping_registry", lambda: registry)
    monkeypatch.setattr(
        bridge,
        "_megatron_global_adapters_info_all_pp_ranks",
        lambda *_: [(f"{prefix}.adapter", prefix, False, True, False, 8, 8, 0, 0)],
    )
    monkeypatch.setattr(bridge, "_get_adapter_wrap_module", lambda *_: (adapter, None))
    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parallel_state, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(MegatronParamMapping, "tp_size", PropertyMock(return_value=tp_size))
    monkeypatch.setattr(
        MegatronParamMapping,
        "gather_from_tp_ranks",
        lambda mapping, _: in_shards if mapping.megatron_param.endswith("linear_in.weight") else out_shards,
    )
    models = [SimpleNamespace(config=config)]

    # Keep task construction, ColumnParallelMapping, materialization and streaming real;
    # mock only discovery and collectives, not the layout conversion under test.
    tasks = bridge.build_adapter_conversion_tasks(models)[prefix]
    assert isinstance(tasks[0].linear_out_task.mapping, ColumnParallelMapping)
    materialized = bridge.materialize_adapter_weights(tasks)[0]
    torch.testing.assert_close(materialized.linear_out_weight.weight, torch.cat(out_shards), rtol=0, atol=0)
    exported = {
        weight.param_name: weight.weight
        for weight in bridge.stream_adapter_weights_megatron_to_hf(models, cpu=True, show_progress=False)
    }

    assert len(exported) == 6
    for projection, expected in zip(projection_names, sections, strict=True):
        actual_in = exported[f"{hf_prefix}.{projection}.lora_A.weight"]
        actual_out = exported[f"{hf_prefix}.{projection}.lora_B.weight"]
        torch.testing.assert_close(actual_in, linear_in, rtol=0, atol=0)
        torch.testing.assert_close(actual_out, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            actual_out.float() @ actual_in.float(), expected.float() @ linear_in.float(), rtol=0, atol=0
        )

    merged = bridge._merge_lora_adapter_weights(
        models,
        {
            f"{hf_prefix}.{name}.weight": torch.zeros_like(section)
            for name, section in zip(projection_names, sections, strict=True)
        },
        [materialized],
    )
    for projection, expected in zip(projection_names, sections, strict=True):
        torch.testing.assert_close(merged[f"{hf_prefix}.{projection}.weight"], expected, rtol=0, atol=0)


def test_stream_adapter_weights_megatron_to_hf_fused_fc1(monkeypatch):
    bridge = DummyBridge()
    bridge.hf_pretrained = SimpleNamespace()
    bridge.hf_config = bridge.hf_pretrained

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="decoder.layers.0.mlp.linear_fc1",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="decoder.layers.0.mlp.linear_fc1.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="decoder.layers.0.mlp.linear_fc1.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )

    # Megatron stores fused FC1 as [gate; up] along dim=0. Streaming should split B
    # and duplicate A for gate_proj and up_proj.
    linear_out = torch.cat([torch.full((2, 2), 1.0), torch.full((2, 2), 2.0)], dim=0)
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.linear_fc1",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_weight=MegatronWeightTuple("local_in", torch.ones(2, 2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("local_out", linear_out, vp_stage=0),
    )

    monkeypatch.setattr(
        bridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"decoder.layers.0.mlp.linear_fc1": [adapter_task]},
    )
    monkeypatch.setattr(bridge, "materialize_adapter_weights", lambda *_: [adapter_weight])
    monkeypatch.setattr(
        bridge,
        "_get_base_hf_param_names_for_adapter",
        lambda *_: [
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.mlp.up_proj.weight",
        ],
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_tensor_model_parallel_world_size",
        lambda: 1,
    )

    weights = list(
        bridge.stream_adapter_weights_megatron_to_hf(
            [SimpleNamespace(config=SimpleNamespace(num_moe_experts=0))],
            cpu=False,
            show_progress=False,
        )
    )

    assert len(weights) == 4
    names = [w.param_name for w in weights]
    assert names[0].endswith("gate_proj.lora_A.weight")
    assert names[1].endswith("gate_proj.lora_B.weight")
    assert names[2].endswith("up_proj.lora_A.weight")
    assert names[3].endswith("up_proj.lora_B.weight")

    torch.testing.assert_close(weights[0].weight, torch.ones(2, 2))
    torch.testing.assert_close(weights[1].weight, torch.full((2, 2), 1.0))
    torch.testing.assert_close(weights[2].weight, torch.ones(2, 2))
    torch.testing.assert_close(weights[3].weight, torch.full((2, 2), 2.0))


def test_stream_adapter_weights_megatron_to_hf_fused_fc1_minimax_w13(monkeypatch):
    bridge = DummyBridge()

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc1",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc1.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc1.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )

    linear_out = torch.cat([torch.full((2, 2), 1.0), torch.full((2, 2), 2.0)], dim=0)
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc1",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_weight=MegatronWeightTuple("local_in", torch.ones(2, 2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("local_out", linear_out, vp_stage=0),
    )

    monkeypatch.setattr(
        bridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"decoder.layers.0.mlp.experts.linear_fc1": [adapter_task]},
    )
    monkeypatch.setattr(bridge, "materialize_adapter_weights", lambda *_: [adapter_weight])
    monkeypatch.setattr(
        bridge,
        "_get_base_hf_param_names_for_adapter",
        lambda *_: [
            "model.layers.0.block_sparse_moe.experts.0.w1.weight",
            "model.layers.0.block_sparse_moe.experts.0.w3.weight",
        ],
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 1,
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_tensor_parallel_world_size",
        lambda: 1,
    )

    weights = list(
        bridge.stream_adapter_weights_megatron_to_hf(
            [SimpleNamespace(config=SimpleNamespace(num_moe_experts=1))],
            cpu=False,
            show_progress=False,
        )
    )

    assert len(weights) == 4
    names = [w.param_name for w in weights]
    assert names[0].endswith("w1.lora_A.weight")
    assert names[1].endswith("w1.lora_B.weight")
    assert names[2].endswith("w3.lora_A.weight")
    assert names[3].endswith("w3.lora_B.weight")

    torch.testing.assert_close(weights[0].weight, torch.ones(2, 2))
    torch.testing.assert_close(weights[1].weight, torch.full((2, 2), 1.0))
    torch.testing.assert_close(weights[2].weight, torch.ones(2, 2))
    torch.testing.assert_close(weights[3].weight, torch.full((2, 2), 2.0))


def test_stream_adapter_weights_megatron_to_hf_packed_expert_stacks(monkeypatch):
    bridge = DummyBridge()

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )

    linear_in = torch.stack(
        [torch.full((2, 2), 1.0), torch.full((2, 2), 2.0)],
        dim=0,
    )
    linear_out = torch.stack(
        [torch.full((2, 2), 3.0), torch.full((2, 2), 4.0)],
        dim=0,
    )
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_weight=MegatronWeightTuple("local_in", linear_in, vp_stage=0),
        linear_out_weight=MegatronWeightTuple("local_out", linear_out, vp_stage=0),
    )

    monkeypatch.setattr(
        bridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"decoder.layers.0.mlp.experts.linear_fc2": [adapter_task]},
    )
    monkeypatch.setattr(bridge, "materialize_adapter_weights", lambda *_: [adapter_weight])
    monkeypatch.setattr(
        bridge,
        "_get_base_hf_param_names_for_adapter",
        lambda *_args, **_kwargs: ["model.layers.0.mlp.experts.down_proj"],
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 1,
    )

    weights = list(
        bridge.stream_adapter_weights_megatron_to_hf(
            [SimpleNamespace(config=SimpleNamespace(num_moe_experts=2))],
            cpu=False,
            show_progress=False,
        )
    )

    assert len(weights) == 2
    assert weights[0].param_name.endswith("down_proj.lora_A.weight")
    assert weights[1].param_name.endswith("down_proj.lora_B.weight")
    torch.testing.assert_close(weights[0].weight, linear_in)
    torch.testing.assert_close(weights[1].weight, linear_out)


def test_stream_adapter_weights_megatron_to_hf_grouped_expert_exports_per_expert_names(monkeypatch):
    bridge = DummyBridge()

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )

    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_weight=MegatronWeightTuple("local_in", torch.ones(2, 2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("local_out", 3 * torch.ones(2, 2), vp_stage=0),
    )

    monkeypatch.setattr(
        bridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"decoder.layers.0.mlp.experts.linear_fc2": [adapter_task]},
    )
    monkeypatch.setattr(bridge, "materialize_adapter_weights", lambda *_: [adapter_weight])
    monkeypatch.setattr(
        bridge,
        "_get_base_hf_param_names_for_adapter",
        lambda *_args, **_kwargs: ["model.layers.0.mlp.experts.0.down_proj.weight"],
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 1,
    )

    weights = list(
        bridge.stream_adapter_weights_megatron_to_hf(
            [SimpleNamespace(config=SimpleNamespace(num_moe_experts=1))],
            cpu=False,
            show_progress=False,
        )
    )

    assert len(weights) == 2
    assert weights[0].param_name.endswith("down_proj.lora_A.weight")
    assert weights[1].param_name.endswith("down_proj.lora_B.weight")
    assert weights[0].param_name == "model.layers.0.mlp.experts.0.down_proj.lora_A.weight"
    assert weights[1].param_name == "model.layers.0.mlp.experts.0.down_proj.lora_B.weight"


def test_stream_adapter_weights_megatron_to_hf_shared_outer_fc1_gate_up(monkeypatch):
    # Shared-outer FC1 (SGLang PR #21466): linear_in (lora_A) is a single 2D matrix
    # shared across experts, while linear_out (lora_B) is a per-expert 3D pack of the
    # fused gate/up projection. The shared side is emitted once under an
    # expert-agnostic name; the per-expert side is split into gate/up per expert.
    bridge = DummyBridge()

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc1",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc1.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc1.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )

    # Shared lora_A: [rank=2, hidden=3]. Per-expert lora_B: [num_experts=2, 2*inter=4, rank=2],
    # gate = first 2 rows, up = last 2 rows, with distinct values per expert/projection.
    shared_lora_a = torch.ones(2, 3)
    expert0_lora_b = torch.cat([torch.full((2, 2), 10.0), torch.full((2, 2), 20.0)], dim=0)
    expert1_lora_b = torch.cat([torch.full((2, 2), 30.0), torch.full((2, 2), 40.0)], dim=0)
    per_expert_lora_b = torch.stack([expert0_lora_b, expert1_lora_b], dim=0)

    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc1",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_weight=MegatronWeightTuple("local_in", shared_lora_a, vp_stage=0),
        linear_out_weight=MegatronWeightTuple("local_out", per_expert_lora_b, vp_stage=0),
    )

    def fake_base_names(_registry, _prefix, _adapter_key, base_suffix):
        # base_suffix is ".weight0"/".weight1"/...; reflect the expert index into the
        # HF names so the per-expert side keeps experts.<idx> and the shared side strips it.
        idx = base_suffix[len(".weight") :]
        return [
            f"model.layers.0.mlp.experts.{idx}.gate_proj.weight",
            f"model.layers.0.mlp.experts.{idx}.up_proj.weight",
        ]

    monkeypatch.setattr(
        bridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"decoder.layers.0.mlp.experts.linear_fc1": [adapter_task]},
    )
    monkeypatch.setattr(bridge, "materialize_adapter_weights", lambda *_: [adapter_weight])
    monkeypatch.setattr(bridge, "_get_base_hf_param_names_for_adapter", fake_base_names)
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 1,
    )

    weights = list(
        bridge.stream_adapter_weights_megatron_to_hf(
            [SimpleNamespace(config=SimpleNamespace(num_moe_experts=2))],
            cpu=False,
            show_progress=False,
        )
    )

    # Shared lora_A emitted once per fused projection under the expert-agnostic name,
    # then per-expert lora_B split into gate/up for each expert.
    assert [w.param_name for w in weights] == [
        "model.layers.0.mlp.experts.gate_proj.lora_A.weight",
        "model.layers.0.mlp.experts.up_proj.lora_A.weight",
        "model.layers.0.mlp.experts.0.gate_proj.lora_B.weight",
        "model.layers.0.mlp.experts.0.up_proj.lora_B.weight",
        "model.layers.0.mlp.experts.1.gate_proj.lora_B.weight",
        "model.layers.0.mlp.experts.1.up_proj.lora_B.weight",
    ]

    # Shared side is unsqueezed to [1, ...] and identical for gate and up.
    assert weights[0].weight.shape == (1, 2, 3)
    torch.testing.assert_close(weights[0].weight, shared_lora_a.unsqueeze(0))
    torch.testing.assert_close(weights[1].weight, shared_lora_a.unsqueeze(0))
    # Per-expert side carries each expert's gate/up halves.
    torch.testing.assert_close(weights[2].weight, torch.full((2, 2), 10.0))
    torch.testing.assert_close(weights[3].weight, torch.full((2, 2), 20.0))
    torch.testing.assert_close(weights[4].weight, torch.full((2, 2), 30.0))
    torch.testing.assert_close(weights[5].weight, torch.full((2, 2), 40.0))


def test_stream_adapter_weights_megatron_to_hf_shared_outer_fc2_down(monkeypatch):
    # Shared-outer FC2 is the mirror of FC1: linear_in (lora_A) is the per-expert 3D
    # pack and linear_out (lora_B) is the shared 2D matrix. down_proj is not fused, so
    # the per-expert side emits one weight per expert and the shared side emits once.
    bridge = DummyBridge()

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )

    # Per-expert lora_A: [num_experts=2, rank=2, inter=3]. Shared lora_B: [hidden=3, rank=2].
    per_expert_lora_a = torch.stack([torch.full((2, 3), 5.0), torch.full((2, 3), 6.0)], dim=0)
    shared_lora_b = torch.full((3, 2), 7.0)

    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=4,
        linear_in_weight=MegatronWeightTuple("local_in", per_expert_lora_a, vp_stage=0),
        linear_out_weight=MegatronWeightTuple("local_out", shared_lora_b, vp_stage=0),
    )

    def fake_base_names(_registry, _prefix, _adapter_key, base_suffix):
        idx = base_suffix[len(".weight") :]
        return [f"model.layers.0.mlp.experts.{idx}.down_proj.weight"]

    monkeypatch.setattr(
        bridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"decoder.layers.0.mlp.experts.linear_fc2": [adapter_task]},
    )
    monkeypatch.setattr(bridge, "materialize_adapter_weights", lambda *_: [adapter_weight])
    monkeypatch.setattr(bridge, "_get_base_hf_param_names_for_adapter", fake_base_names)
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_expert_model_parallel_world_size",
        lambda: 1,
    )

    weights = list(
        bridge.stream_adapter_weights_megatron_to_hf(
            [SimpleNamespace(config=SimpleNamespace(num_moe_experts=2))],
            cpu=False,
            show_progress=False,
        )
    )

    # Per-expert lora_A emitted once per expert (experts.<idx>), then the shared lora_B
    # emitted once under the expert-agnostic name.
    assert [w.param_name for w in weights] == [
        "model.layers.0.mlp.experts.0.down_proj.lora_A.weight",
        "model.layers.0.mlp.experts.1.down_proj.lora_A.weight",
        "model.layers.0.mlp.experts.down_proj.lora_B.weight",
    ]

    torch.testing.assert_close(weights[0].weight, torch.full((2, 3), 5.0))
    torch.testing.assert_close(weights[1].weight, torch.full((2, 3), 6.0))
    # Shared side is unsqueezed to [1, hidden, rank].
    assert weights[2].weight.shape == (1, 3, 2)
    torch.testing.assert_close(weights[2].weight, shared_lora_b.unsqueeze(0))


def test_split_gdn_in_proj_linear_out_weight_roundtrip(monkeypatch):
    bridge = DummyBridge()
    config = SimpleNamespace(
        hidden_size=4,
        linear_key_head_dim=1,
        linear_num_key_heads=2,
        linear_value_head_dim=1,
        linear_num_value_heads=2,
    )

    qkv = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    z = torch.full((2, 4), 100.0)
    b = torch.full((2, 4), 200.0)
    a = torch.full((2, 4), 300.0)

    qkvz, ba = _fuse_gdn_separate_to_grouped(config, qkv, z, b, a)
    linear_out = merge_gdn_linear_weights(config, qkvz, ba, tp_size=1)

    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_tensor_model_parallel_world_size",
        lambda: 1,
    )

    split = bridge._split_gdn_in_proj_linear_out_weight(
        [SimpleNamespace(config=config)],
        linear_out,
    )

    torch.testing.assert_close(split["in_proj_qkv"], qkv)
    torch.testing.assert_close(split["in_proj_z"], z)
    torch.testing.assert_close(split["in_proj_b"], b)
    torch.testing.assert_close(split["in_proj_a"], a)


def test_get_fused_adapter_linear_out_slices_gdn_mapping(monkeypatch):
    bridge = DummyBridge()
    base_hf_weight_names = [
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.linear_attn.in_proj_z.weight",
        "model.layers.0.linear_attn.in_proj_b.weight",
        "model.layers.0.linear_attn.in_proj_a.weight",
    ]
    gdn_slices = {
        "in_proj_qkv": torch.full((6, 2), 1.0),
        "in_proj_z": torch.full((2, 2), 2.0),
        "in_proj_b": torch.full((2, 2), 3.0),
        "in_proj_a": torch.full((2, 2), 4.0),
    }

    monkeypatch.setattr(
        bridge,
        "_split_gdn_in_proj_linear_out_weight",
        lambda *_args, **_kwargs: gdn_slices,
    )

    per_base = bridge._get_fused_adapter_linear_out_slices(
        [SimpleNamespace(config=SimpleNamespace())],
        base_hf_weight_names,
        torch.zeros(1, 1),
        is_expert=False,
    )

    assert per_base is not None
    torch.testing.assert_close(per_base["model.layers.0.linear_attn.in_proj_qkv.weight"], gdn_slices["in_proj_qkv"])
    torch.testing.assert_close(per_base["model.layers.0.linear_attn.in_proj_z.weight"], gdn_slices["in_proj_z"])
    torch.testing.assert_close(per_base["model.layers.0.linear_attn.in_proj_b.weight"], gdn_slices["in_proj_b"])
    torch.testing.assert_close(per_base["model.layers.0.linear_attn.in_proj_a.weight"], gdn_slices["in_proj_a"])
    assert bridge._infer_gdn_in_proj_projection_from_name("foo.bar.in_proj_z.weight") == "in_proj_z"
    assert bridge._infer_gdn_in_proj_projection_from_name("foo.bar.unknown.weight") is None


def test_merge_lora_adapter_weights_gdn_in_proj_split(monkeypatch):
    bridge = DummyBridge()
    config = SimpleNamespace(
        hidden_size=4,
        linear_key_head_dim=1,
        linear_num_key_heads=2,
        linear_value_head_dim=1,
        linear_num_value_heads=2,
        num_moe_experts=0,
    )
    megatron_model = [SimpleNamespace(config=config)]

    qkv_delta = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    z_delta = torch.full((2, 4), 10.0)
    b_delta = torch.full((2, 4), 20.0)
    a_delta = torch.full((2, 4), 30.0)

    base_qkv = torch.full((6, 4), -1.0)
    base_z = torch.full((2, 4), -2.0)
    base_b = torch.full((2, 4), -3.0)
    base_a = torch.full((2, 4), -4.0)
    converted = {
        "model.layers.0.linear_attn.in_proj_qkv.weight": base_qkv.clone(),
        "model.layers.0.linear_attn.in_proj_z.weight": base_z.clone(),
        "model.layers.0.linear_attn.in_proj_b.weight": base_b.clone(),
        "model.layers.0.linear_attn.in_proj_a.weight": base_a.clone(),
    }

    qkvz, ba = _fuse_gdn_separate_to_grouped(config, qkv_delta, z_delta, b_delta, a_delta)
    linear_out = merge_gdn_linear_weights(config, qkvz, ba, tp_size=1)
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.self_attention.linear_qkv",
        adapter_key=None,
        alpha=4,
        dim=4,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(4), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", linear_out, vp_stage=0),
    )

    monkeypatch.setattr(
        "megatron.bridge.models.conversion.peft_bridge.parallel_state.get_tensor_model_parallel_world_size",
        lambda: 1,
    )

    updated = bridge._merge_lora_adapter_weights(megatron_model, converted, [adapter_weight])

    torch.testing.assert_close(
        updated["model.layers.0.linear_attn.in_proj_qkv.weight"],
        base_qkv + qkv_delta,
    )
    torch.testing.assert_close(
        updated["model.layers.0.linear_attn.in_proj_z.weight"],
        base_z + z_delta,
    )
    torch.testing.assert_close(
        updated["model.layers.0.linear_attn.in_proj_b.weight"],
        base_b + b_delta,
    )
    torch.testing.assert_close(
        updated["model.layers.0.linear_attn.in_proj_a.weight"],
        base_a + a_delta,
    )


def _stream_weights_with_merge_disabled(monkeypatch, converted_name: str):
    bridge = DummyBridge()

    class DummyMapping:
        def megatron_to_hf(self, weight, module):
            return {converted_name: torch.ones(1)}

    task = WeightConversionTask(
        param_name="decoder.layers.0.mlp.linear_fc1.to_wrap.weight",
        global_param_name="decoder.layers.0.mlp.linear_fc1.to_wrap.weight",
        mapping=DummyMapping(),
        pp_rank=0,
        vp_stage=0,
        megatron_module=None,
        param_weight=torch.ones(1),
    )

    monkeypatch.setattr(
        DummyBridge,
        "_with_progress_tracking",
        lambda self, tasks, *_args, **_kwargs: tasks,
    )
    monkeypatch.setattr(
        DummyBridge,
        "maybe_modify_converted_hf_weight",
        lambda self, *_args, **_kwargs: _args[1],
    )
    monkeypatch.setattr(
        DummyBridge,
        "_share_embeddings_and_output_weights",
        lambda self, *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.unwrap_model",
        lambda *_args, **_kwargs: [SimpleNamespace(config=SimpleNamespace(pipeline_model_parallel_size=1))],
    )

    def _raise_on_build(*_args, **_kwargs):
        raise AssertionError("Adapter tasks should not be built when merge_adapter_weights=False")

    monkeypatch.setattr(DummyBridge, "build_adapter_conversion_tasks", _raise_on_build)

    weights = list(
        bridge.stream_weights_megatron_to_hf(
            [Mock()],
            SimpleNamespace(),
            cpu=False,
            show_progress=False,
            conversion_tasks=[task],
            merge_adapter_weights=False,
        )
    )

    return weights


def _patch_stream_weights_megatron_to_hf_basics(monkeypatch, *, num_moe_experts: int = 0):
    monkeypatch.setattr(
        DummyBridge,
        "_with_progress_tracking",
        lambda self, tasks, *_args, **_kwargs: tasks,
    )
    monkeypatch.setattr(
        DummyBridge,
        "_share_embeddings_and_output_weights",
        lambda self, *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.unwrap_model",
        lambda *_args, **_kwargs: [
            SimpleNamespace(config=SimpleNamespace(num_moe_experts=num_moe_experts, pipeline_model_parallel_size=1))
        ],
    )


@pytest.mark.parametrize("cpu", [False, True])
def test_stream_weights_megatron_to_hf_detaches_standard_export_tensors(monkeypatch, cpu):
    bridge = DummyBridge()
    source_tensor = torch.ones(1, requires_grad=True)

    class DummyMapping:
        def megatron_to_hf(self, weight, module):
            return {"hf.weight": weight}

    task = WeightConversionTask(
        param_name="decoder.layers.0.mlp.linear_fc1.weight",
        global_param_name="decoder.layers.0.mlp.linear_fc1.weight",
        mapping=DummyMapping(),
        pp_rank=0,
        vp_stage=0,
        megatron_module=None,
        param_weight=source_tensor,
    )

    _patch_stream_weights_megatron_to_hf_basics(monkeypatch)
    monkeypatch.setattr(
        DummyBridge,
        "maybe_modify_converted_hf_weight",
        lambda self, *_args, **_kwargs: _args[1],
    )

    weights = list(
        bridge.stream_weights_megatron_to_hf(
            [Mock()],
            SimpleNamespace(),
            cpu=cpu,
            show_progress=False,
            conversion_tasks=[task],
            merge_adapter_weights=False,
        )
    )

    assert len(weights) == 1
    assert weights[0].param_name == "hf.weight"
    assert weights[0].weight.requires_grad is False
    assert weights[0].weight.grad_fn is None


@pytest.mark.parametrize("cpu", [False, True])
def test_stream_weights_megatron_to_hf_detaches_grouped_export_tensors(monkeypatch, cpu):
    bridge = DummyBridge()
    grouped_tensor = torch.ones(1, 1, requires_grad=True)

    class GroupedMapping:
        is_grouped_export = True
        group_key = "hf.grouped"

        def megatron_to_hf(self, weight, module):
            return {self.group_key: weight}

    task = WeightConversionTask(
        param_name="decoder.layers.0.mlp.experts.linear_fc2.weight0",
        global_param_name="decoder.layers.0.mlp.experts.linear_fc2.weight0",
        mapping=GroupedMapping(),
        pp_rank=0,
        vp_stage=0,
        megatron_module=None,
        param_weight=grouped_tensor,
    )

    _patch_stream_weights_megatron_to_hf_basics(monkeypatch, num_moe_experts=1)
    monkeypatch.setattr(
        DummyBridge,
        "_accumulate_grouped_export",
        lambda *_args, **_kwargs: {"hf.grouped": grouped_tensor},
    )

    weights = list(
        bridge.stream_weights_megatron_to_hf(
            [Mock()],
            SimpleNamespace(),
            cpu=cpu,
            show_progress=False,
            conversion_tasks=[task],
            merge_adapter_weights=False,
        )
    )

    assert len(weights) == 1
    assert weights[0].param_name == "hf.grouped"
    assert weights[0].weight.requires_grad is False
    assert weights[0].weight.grad_fn is None


@pytest.mark.parametrize(
    ("converted_name", "expected_name"),
    [
        ("hf.weight", "hf.base_layer.weight"),
        ("hf.tensor", "hf.base_layer.tensor"),
        ("hf", "hf.base_layer"),
    ],
)
def test_stream_weights_megatron_to_hf_skips_merge_when_disabled(monkeypatch, converted_name, expected_name):
    weights = _stream_weights_with_merge_disabled(monkeypatch, converted_name)

    assert len(weights) == 1
    assert weights[0].param_name == expected_name


def test_stream_weights_megatron_to_hf_merges_grouped_expert_adapters(monkeypatch):
    bridge = DummyBridge()

    class GroupedMapping:
        is_grouped_export = True
        group_key = "hf.experts.down_proj"
        ep_size = 1

        def megatron_to_hf(self, weight, module):
            return {self.group_key: torch.zeros(2, 2)}

    task = WeightConversionTask(
        param_name="decoder.layers.0.mlp.experts.linear_fc2.to_wrap.weight0",
        global_param_name="decoder.layers.0.mlp.experts.linear_fc2.to_wrap.weight0",
        mapping=GroupedMapping(),
        pp_rank=0,
        vp_stage=0,
        megatron_module=None,
        param_weight=torch.ones(1),
    )

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=2,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=2,
        dim=2,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", torch.eye(2), vp_stage=0),
    )

    monkeypatch.setattr(
        DummyBridge,
        "_with_progress_tracking",
        lambda self, tasks, *_args, **_kwargs: tasks,
    )
    monkeypatch.setattr(
        DummyBridge,
        "_share_embeddings_and_output_weights",
        lambda self, *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        DummyBridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"decoder.layers.0.mlp.experts.linear_fc2": [adapter_task]},
    )
    monkeypatch.setattr(DummyBridge, "materialize_adapter_weights", lambda *_args, **_kwargs: [adapter_weight])
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.unwrap_model",
        lambda *_args, **_kwargs: [SimpleNamespace(config=SimpleNamespace(num_moe_experts=1))],
    )

    weights = list(
        bridge.stream_weights_megatron_to_hf(
            [Mock()],
            SimpleNamespace(),
            cpu=False,
            show_progress=False,
            conversion_tasks=[task],
            merge_adapter_weights=True,
        )
    )

    assert len(weights) == 1
    assert weights[0].param_name == "hf.experts.down_proj"
    torch.testing.assert_close(weights[0].weight, torch.eye(2).unsqueeze(0))


def test_stream_weights_megatron_to_hf_merges_grouped_expert_adapters_before_transpose(monkeypatch):
    bridge = DummyBridge()

    class GroupedMapping:
        is_grouped_export = True
        group_key = "hf.experts.down_proj"
        ep_size = 1
        transpose_on_export = True

        def megatron_to_hf(self, weight, module):
            return {self.group_key: torch.zeros(2, 3)}

    task = WeightConversionTask(
        param_name="decoder.layers.0.mlp.experts.linear_fc2.to_wrap.weight0",
        global_param_name="decoder.layers.0.mlp.experts.linear_fc2.to_wrap.weight0",
        mapping=GroupedMapping(),
        pp_rank=0,
        vp_stage=0,
        megatron_module=None,
        param_weight=torch.ones(1),
    )

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="decoder.layers.0.mlp.experts.linear_fc2.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in", torch.tensor([[3.0, 4.0, 5.0]]), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", torch.tensor([[1.0], [2.0]]), vp_stage=0),
    )

    monkeypatch.setattr(
        DummyBridge,
        "_with_progress_tracking",
        lambda self, tasks, *_args, **_kwargs: tasks,
    )
    monkeypatch.setattr(
        DummyBridge,
        "_share_embeddings_and_output_weights",
        lambda self, *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        DummyBridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"decoder.layers.0.mlp.experts.linear_fc2": [adapter_task]},
    )
    monkeypatch.setattr(DummyBridge, "materialize_adapter_weights", lambda *_args, **_kwargs: [adapter_weight])
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.unwrap_model",
        lambda *_args, **_kwargs: [SimpleNamespace(config=SimpleNamespace(num_moe_experts=1))],
    )

    weights = list(
        bridge.stream_weights_megatron_to_hf(
            [Mock()],
            SimpleNamespace(),
            cpu=False,
            show_progress=False,
            conversion_tasks=[task],
            merge_adapter_weights=True,
        )
    )

    expected = torch.tensor([[[3.0, 6.0], [4.0, 8.0], [5.0, 10.0]]])

    assert len(weights) == 1
    assert weights[0].param_name == "hf.experts.down_proj"
    torch.testing.assert_close(weights[0].weight, expected)


def test_merge_grouped_export_adapter_weights_uses_global_expert_idx(monkeypatch):
    bridge = DummyBridge()

    task = WeightConversionTask(
        param_name="decoder.layers.0.mlp.experts.linear_fc2.to_wrap.weight0",
        global_param_name="decoder.layers.0.mlp.experts.linear_fc2.to_wrap.weight1",
        mapping=Mock(),
    )

    converted = {"hf.experts.down_proj": torch.zeros(1, 1)}
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc2",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in", torch.ones(1, 1), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", torch.ones(1, 1), vp_stage=0),
    )

    monkeypatch.setattr(DummyBridge, "_gather_expert_adapter_weight", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        DummyBridge,
        "_select_expert_adapter_weight",
        lambda self, weight, gathered, expert_idx, num_moe_experts: torch.full_like(weight, float(expert_idx)),
    )
    monkeypatch.setattr(
        DummyBridge,
        "_merge_single_adapter_weight",
        lambda self, base_weight, alpha, dim, linear_in_weight, linear_out_weight: linear_out_weight,
    )

    updated = bridge._merge_grouped_export_adapter_weights(
        task,
        converted,
        [adapter_weight],
        num_moe_experts=2,
    )

    torch.testing.assert_close(updated["hf.experts.down_proj"], torch.tensor([[1.0]]))


def test_merge_grouped_export_adapter_weights_raises_for_canonical_adapters():
    bridge = DummyBridge()

    task = WeightConversionTask(
        param_name="decoder.layers.0.mlp.experts.linear_fc1.to_wrap.weight0",
        global_param_name="decoder.layers.0.mlp.experts.linear_fc1.to_wrap.weight0",
        mapping=Mock(),
    )
    converted = {"hf.experts.gate_up_proj": torch.zeros(2, 2)}
    adapter_weight = AdapterWeight(
        global_base_prefix="decoder.layers.0.mlp.experts.linear_fc1",
        adapter_key="adapter_gate",
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", torch.eye(2), vp_stage=0),
    )

    with pytest.raises(ValueError, match="Unsupported adapter configuration for grouped export weight merging"):
        bridge._merge_grouped_export_adapter_weights(
            task,
            converted,
            [adapter_weight],
            num_moe_experts=1,
        )


def test_stream_weights_megatron_to_hf_merges_shared_expert_fc1_adapters(monkeypatch):
    bridge = DummyBridge()

    class SharedExpertFc1Mapping:
        def megatron_to_hf(self, weight, module):
            return {
                "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.zeros(2, 2),
                "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": torch.zeros(2, 2),
            }

    task = WeightConversionTask(
        param_name="language_model.decoder.layers.0.mlp.shared_experts.linear_fc1.to_wrap.weight",
        global_param_name="language_model.decoder.layers.0.mlp.shared_experts.linear_fc1.to_wrap.weight",
        mapping=SharedExpertFc1Mapping(),
        pp_rank=0,
        vp_stage=0,
        megatron_module=None,
        param_weight=torch.ones(1),
    )

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="language_model.decoder.layers.0.mlp.shared_experts.linear_fc1",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="language_model.decoder.layers.0.mlp.shared_experts.linear_fc1.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="language_model.decoder.layers.0.mlp.shared_experts.linear_fc1.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )
    adapter_weight = AdapterWeight(
        global_base_prefix="language_model.decoder.layers.0.mlp.shared_experts.linear_fc1",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", torch.cat([torch.eye(2), 2 * torch.eye(2)], dim=0), vp_stage=0),
    )

    monkeypatch.setattr(
        DummyBridge,
        "_with_progress_tracking",
        lambda self, tasks, *_args, **_kwargs: tasks,
    )
    monkeypatch.setattr(
        DummyBridge,
        "_share_embeddings_and_output_weights",
        lambda self, *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        DummyBridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"language_model.decoder.layers.0.mlp.shared_experts.linear_fc1": [adapter_task]},
    )
    monkeypatch.setattr(DummyBridge, "materialize_adapter_weights", lambda *_args, **_kwargs: [adapter_weight])
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.unwrap_model",
        lambda *_args, **_kwargs: [SimpleNamespace(config=SimpleNamespace(num_moe_experts=1))],
    )

    weights = list(
        bridge.stream_weights_megatron_to_hf(
            [Mock()],
            SimpleNamespace(),
            cpu=False,
            show_progress=False,
            conversion_tasks=[task],
            merge_adapter_weights=True,
        )
    )

    assert len(weights) == 2
    assert weights[0].param_name == "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"
    torch.testing.assert_close(weights[0].weight, torch.eye(2))
    assert weights[1].param_name == "model.language_model.layers.0.mlp.shared_expert.up_proj.weight"
    torch.testing.assert_close(weights[1].weight, 2 * torch.eye(2))


def test_stream_weights_megatron_to_hf_merges_shared_expert_fc2_adapters(monkeypatch):
    bridge = DummyBridge()

    class SharedExpertFc2Mapping:
        def megatron_to_hf(self, weight, module):
            return {"model.language_model.layers.0.mlp.shared_expert.down_proj.weight": torch.zeros(2, 2)}

    task = WeightConversionTask(
        param_name="language_model.decoder.layers.0.mlp.shared_experts.linear_fc2.to_wrap.weight",
        global_param_name="language_model.decoder.layers.0.mlp.shared_experts.linear_fc2.to_wrap.weight",
        mapping=SharedExpertFc2Mapping(),
        pp_rank=0,
        vp_stage=0,
        megatron_module=None,
        param_weight=torch.ones(1),
    )

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="language_model.decoder.layers.0.mlp.shared_experts.linear_fc2",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="language_model.decoder.layers.0.mlp.shared_experts.linear_fc2.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="language_model.decoder.layers.0.mlp.shared_experts.linear_fc2.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )
    adapter_weight = AdapterWeight(
        global_base_prefix="language_model.decoder.layers.0.mlp.shared_experts.linear_fc2",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in", torch.eye(2), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", 3 * torch.eye(2), vp_stage=0),
    )

    monkeypatch.setattr(
        DummyBridge,
        "_with_progress_tracking",
        lambda self, tasks, *_args, **_kwargs: tasks,
    )
    monkeypatch.setattr(
        DummyBridge,
        "_share_embeddings_and_output_weights",
        lambda self, *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        DummyBridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"language_model.decoder.layers.0.mlp.shared_experts.linear_fc2": [adapter_task]},
    )
    monkeypatch.setattr(DummyBridge, "materialize_adapter_weights", lambda *_args, **_kwargs: [adapter_weight])
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.unwrap_model",
        lambda *_args, **_kwargs: [SimpleNamespace(config=SimpleNamespace(num_moe_experts=1))],
    )

    weights = list(
        bridge.stream_weights_megatron_to_hf(
            [Mock()],
            SimpleNamespace(),
            cpu=False,
            show_progress=False,
            conversion_tasks=[task],
            merge_adapter_weights=True,
        )
    )

    assert len(weights) == 1
    assert weights[0].param_name == "model.language_model.layers.0.mlp.shared_expert.down_proj.weight"
    torch.testing.assert_close(weights[0].weight, 3 * torch.eye(2))


def test_stream_weights_megatron_to_hf_merges_router_adapters(monkeypatch):
    bridge = DummyBridge()

    class RouterMapping:
        def megatron_to_hf(self, weight, module):
            return {"model.language_model.layers.0.mlp.gate.weight": torch.zeros(2, 3)}

    task = WeightConversionTask(
        param_name="language_model.decoder.layers.0.mlp.router.to_wrap.weight",
        global_param_name="language_model.decoder.layers.0.mlp.router.to_wrap.weight",
        mapping=RouterMapping(),
        pp_rank=0,
        vp_stage=0,
        megatron_module=None,
        param_weight=torch.ones(1),
    )

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="language_model.decoder.layers.0.mlp.router",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="language_model.decoder.layers.0.mlp.router.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="language_model.decoder.layers.0.mlp.router.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )
    adapter_weight = AdapterWeight(
        global_base_prefix="language_model.decoder.layers.0.mlp.router",
        adapter_key=None,
        alpha=1,
        dim=1,
        linear_in_weight=MegatronWeightTuple("in", torch.tensor([[1.0, 2.0, 3.0]]), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", torch.tensor([[1.0], [2.0]]), vp_stage=0),
    )

    monkeypatch.setattr(
        DummyBridge,
        "_with_progress_tracking",
        lambda self, tasks, *_args, **_kwargs: tasks,
    )
    monkeypatch.setattr(
        DummyBridge,
        "_share_embeddings_and_output_weights",
        lambda self, *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        DummyBridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"language_model.decoder.layers.0.mlp.router": [adapter_task]},
    )
    monkeypatch.setattr(DummyBridge, "materialize_adapter_weights", lambda *_args, **_kwargs: [adapter_weight])
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.unwrap_model",
        lambda *_args, **_kwargs: [SimpleNamespace(config=SimpleNamespace(num_moe_experts=1))],
    )

    weights = list(
        bridge.stream_weights_megatron_to_hf(
            [Mock()],
            SimpleNamespace(),
            cpu=False,
            show_progress=False,
            conversion_tasks=[task],
            merge_adapter_weights=True,
        )
    )

    expected = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])

    assert len(weights) == 1
    assert weights[0].param_name == "model.language_model.layers.0.mlp.gate.weight"
    torch.testing.assert_close(weights[0].weight, expected)


def test_stream_weights_megatron_to_hf_merges_lora_before_quantization(monkeypatch):
    """LoRA delta must be merged into the bf16 base *before* ``maybe_modify`` quantizes.

    If quantization runs first, the packed weight's shape no longer matches the LoRA
    delta and the merge is silently skipped, so vLLM receives un-merged weights.
    This test installs a ``maybe_modify`` that "quantizes" by recording the shape it
    received and padding a sentinel column, then asserts the recorded shape is the
    merged (base + delta) shape, not the raw base shape.
    """
    bridge = DummyBridge()

    base_weight = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    class QuantizingMapping:
        def megatron_to_hf(self, weight, module):
            return {"model.layers.0.mlp.fc1.weight": base_weight.clone()}

    task = WeightConversionTask(
        param_name="language_model.decoder.layers.0.mlp.fc1.to_wrap.weight",
        global_param_name="language_model.decoder.layers.0.mlp.fc1.to_wrap.weight",
        mapping=QuantizingMapping(),
        pp_rank=0,
        vp_stage=0,
        megatron_module=None,
        param_weight=torch.ones(1),
    )

    adapter_task = AdapterWeightConversionTask(
        global_base_prefix="language_model.decoder.layers.0.mlp.fc1",
        adapter_key=None,
        alpha=2,
        dim=2,
        linear_in_task=WeightConversionTask(
            param_name="local_in",
            global_param_name="language_model.decoder.layers.0.mlp.fc1.adapter.linear_in.weight",
            mapping=Mock(),
        ),
        linear_out_task=WeightConversionTask(
            param_name="local_out",
            global_param_name="language_model.decoder.layers.0.mlp.fc1.adapter.linear_out.weight",
            mapping=Mock(),
        ),
    )
    # delta = (alpha/dim=1) * linear_out @ linear_in = eye(2) @ in = in
    # merged = base + in = [[2,4,6],[8,10,12]]
    adapter_weight = AdapterWeight(
        global_base_prefix="language_model.decoder.layers.0.mlp.fc1",
        adapter_key=None,
        alpha=2,
        dim=2,
        linear_in_weight=MegatronWeightTuple("in", torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), vp_stage=0),
        linear_out_weight=MegatronWeightTuple("out", torch.eye(2), vp_stage=0),
    )

    # Record what maybe_modify receives: if merge ran first, the weight is the
    # merged tensor (base + delta); if quantize ran first, it's the raw base.
    seen_by_maybe_modify: dict[str, torch.Tensor] = {}

    def fake_maybe_modify(self, task, converted_weights_dict, hf_state_dict):
        for name, tensor in converted_weights_dict.items():
            seen_by_maybe_modify[name] = tensor.clone()
        # Simulate "quantization" by tagging the tensor so we can tell it passed through.
        return {name: t.clone() for name, t in converted_weights_dict.items()}

    monkeypatch.setattr(DummyBridge, "maybe_modify_converted_hf_weight", fake_maybe_modify)
    monkeypatch.setattr(
        DummyBridge,
        "_with_progress_tracking",
        lambda self, tasks, *_args, **_kwargs: tasks,
    )
    monkeypatch.setattr(
        DummyBridge,
        "_share_embeddings_and_output_weights",
        lambda self, *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        DummyBridge,
        "build_adapter_conversion_tasks",
        lambda *_args, **_kwargs: {"language_model.decoder.layers.0.mlp.fc1": [adapter_task]},
    )
    monkeypatch.setattr(DummyBridge, "materialize_adapter_weights", lambda *_args, **_kwargs: [adapter_weight])
    monkeypatch.setattr(
        "megatron.bridge.models.conversion.model_bridge.unwrap_model",
        lambda *_args, **_kwargs: [SimpleNamespace(config=SimpleNamespace(num_moe_experts=1))],
    )

    weights = list(
        bridge.stream_weights_megatron_to_hf(
            [Mock()],
            SimpleNamespace(),
            cpu=False,
            show_progress=False,
            conversion_tasks=[task],
            merge_adapter_weights=True,
        )
    )

    # maybe_modify must have received the MERGED weight (base + delta), not the raw base.
    merged_expected = base_weight + torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    received = seen_by_maybe_modify["model.layers.0.mlp.fc1.weight"]
    torch.testing.assert_close(received, merged_expected)
    # And the final exported weight carries the merged values through the fake quantize.
    torch.testing.assert_close(weights[0].weight, merged_expected)


def test_column_parallel_mapping_skips_ep_gather_for_adapters(monkeypatch):
    mapping = ColumnParallelMapping(
        "decoder.layers.0.mlp.experts.linear_fc1.adapter.linear_in.weight",
        "hf_param",
    )

    # Avoid distributed calls
    monkeypatch.setattr(ColumnParallelMapping, "broadcast_from_pp_rank", lambda self, tensor, cache_key=None: tensor)
    monkeypatch.setattr(ColumnParallelMapping, "gather_from_tp_ranks", lambda self, tensor: [tensor])
    monkeypatch.setattr(ColumnParallelMapping, "tp_size", property(lambda self: 1))

    def _raise(*args, **kwargs):
        raise AssertionError("gather_from_ep_ranks should not be called for adapters")

    monkeypatch.setattr(ColumnParallelMapping, "gather_from_ep_ranks", _raise)

    result = mapping.megatron_to_hf(torch.ones(2, 2), None)
    torch.testing.assert_close(result["hf_param"], torch.ones(2, 2))


@pytest.mark.unit
def test_tp_merge_forward_and_backward(tmp_path: Path):
    """Real TP2 collectives must sum all ranks' contributions to the gathered adapter."""
    mp.spawn(_distributed_merge_worker, args=(str(tmp_path / "rendezvous"),), nprocs=2, join=True)


@pytest.mark.unit
@pytest.mark.parametrize("scale", [None, 0.375])
def test_single_rank_merge_forward_and_backward(scale):
    _check_merge(0, None, "replicated", scale)
