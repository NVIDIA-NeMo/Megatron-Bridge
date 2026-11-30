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
# WITHOUT WARRANTIES OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""SwiGLU fc1 checkpoint layout: contiguous -> load (interleave) -> save (de-interleave) -> contiguous."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from megatron.core.dist_checkpointing.mapping import ShardedTensor
from megatron.core.transformer.mlp import apply_swiglu_sharded_factory

from megatron.bridge.training.checkpointing import (
    _apply_glu_interleave_to_tensor_data,
    _get_model_glu_interleave_sizes,
    _interleave_glu_tensor,
    _process_state_dict_for_glu_interleaving,
    _process_state_dict_for_model_glu_interleaving,
    _validate_glu_optimizer_layout,
)


_CKPT_MOD = "megatron.bridge.training.checkpointing"

MOE_FC1_KEY = "decoder.layers.0.mlp.experts.linear_fc1.weight0"
MOE_FC1_BIAS_KEY = "decoder.layers.0.mlp.experts.linear_fc1.bias0"
DENSE_FC1_KEY = "decoder.layers.0.mlp.linear_fc1.weight"
DENSE_FC1_BIAS_KEY = "decoder.layers.0.mlp.linear_fc1.bias"
SHARED_FC1_KEY = "decoder.layers.0.mlp.shared_experts.linear_fc1.weight"
SHARED_FC1_BIAS_KEY = "decoder.layers.0.mlp.shared_experts.linear_fc1.bias"


@pytest.mark.parametrize(("bias", "singleton_local_shards"), [(False, False), (True, True)])
def test_real_mcore_factory_saves_canonical_rows_without_mutating_model(
    bias, singleton_local_shards, patch_print_rank_0
):
    key = MOE_FC1_BIAS_KEY if bias else MOE_FC1_KEY
    gate = torch.arange(6 if bias else 18).reshape((6,) if bias else (6, 3)).float()
    up = gate + 100
    logical = torch.cat((gate, up))
    physical = torch.cat((gate[:2], up[:2], gate[2:4], up[2:4], gate[4:], up[4:]))
    original = ShardedTensor.from_rank_offsets(key, physical)
    factory = apply_swiglu_sharded_factory(original, (), singleton_local_shards=singleton_local_shards)

    saved = _process_state_dict_for_glu_interleaving({key: factory}, 2, interleave=False)[key]
    assert saved is not factory
    assert saved.build_fn is factory.build_fn
    assert saved.merge_fn is factory.merge_fn
    assert factory.data is physical
    assert torch.equal(saved.data, logical)
    built = saved.build()
    assert torch.equal(built[0].data, gate)
    assert torch.equal(built[1].data, up)
    merged = saved.merge_fn([shard.data for shard in built])
    loaded = _process_state_dict_for_glu_interleaving({key: merged}, 2, interleave=True)[key]
    assert torch.equal(loaded, physical)


def test_checkpoint_sizes_ignore_non_glu_interleave_tuning_value():
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            gated_linear_unit=False,
            moe_mlp_glu_interleave_size=2,
            moe_shared_expert_glu_interleave_size=2,
        )
    )
    assert _get_model_glu_interleave_sizes([], cfg) == (None, None)


def test_checkpoint_dequantizes_before_reordering_rows(monkeypatch):
    physical = torch.tensor([0, 1, 100, 101, 2, 3, 102, 103, 4, 5, 104, 105], dtype=torch.bfloat16)

    class QuantizedFC1:
        dtype = torch.bfloat16

        def dequantize(self, *, dtype):
            assert dtype == self.dtype
            return physical

    monkeypatch.setattr(f"{_CKPT_MOD}.HAVE_TE_FP8_TENSOR_CLASS", True)
    monkeypatch.setattr(f"{_CKPT_MOD}.FP8_TENSOR_CLASS", QuantizedFC1)
    result = _apply_glu_interleave_to_tensor_data(QuantizedFC1(), 2, interleave=False)
    assert torch.equal(result, torch.tensor([0, 1, 2, 3, 4, 5, 100, 101, 102, 103, 104, 105], dtype=torch.bfloat16))


@pytest.fixture
def patch_print_rank_0():
    with patch(f"{_CKPT_MOD}.print_rank_0"):
        yield


# ---------------------------------------------------------------------------
# Lightweight DTensor fakes for the Megatron-FSDP code path.
# Simulates single-rank sharding where the local shard IS the full tensor.
# ---------------------------------------------------------------------------


class _ChunkMeta:
    """Mimics chunk metadata returned by DTensor internals."""

    __slots__ = ("offsets", "sizes")

    def __init__(self, offsets: tuple[int, ...], sizes: tuple[int, ...]):
        self.offsets = offsets
        self.sizes = sizes


class _FakeInnerTensor:
    """Stand-in for ``DTensor._local_tensor`` with ``__create_chunk_list__``."""

    def __init__(self, data: torch.Tensor):
        self._data = data

    def __create_chunk_list__(self):
        return [
            _ChunkMeta(
                # Trivial global DTensor chunk metadata, i.e. zero offsets.
                offsets=tuple(0 for _ in self._data.shape),
                sizes=tuple(self._data.shape),
            )
        ]


class _FakeDTensor:
    """Single-rank DTensor stub (local shard == full tensor)."""

    def __init__(self, data: torch.Tensor):
        self._local_tensor = _FakeInnerTensor(data)
        self.device_mesh = None
        self.placements = None
        self._shape = data.shape
        self._stride = data.stride()

    @property
    def shape(self):
        return self._shape

    def stride(self):
        return self._stride

    @staticmethod
    def from_local(local_tensor, *, device_mesh, placements, shape, stride):
        return _FakeDTensor(local_tensor)


def _mock_gather(dtensor):
    """Single-rank gather: local shard is the full tensor."""
    return SimpleNamespace(_local_tensor=dtensor._local_tensor._data)


class TestCheckpointLoadSaveRoundTrip:
    """Contiguous checkpoint layout -> load (interleave) -> save (de-interleave) matches original tensors."""

    def test_get_model_glu_interleave_sizes_uses_shared_model_config(self, monkeypatch):
        """Shared expert GLU interleave size is config-driven, independent from routed/dense size."""
        monkeypatch.delenv("USE_GROUPED_GEMM_FOR_SHARED_EXPERT", raising=False)
        cfg = SimpleNamespace(
            model=SimpleNamespace(
                gated_linear_unit=True,
                moe_mlp_glu_interleave_size=8,
                moe_shared_expert_glu_interleave_size=16,
                use_grouped_gemm_for_shared_expert=True,
            )
        )

        assert _get_model_glu_interleave_sizes([], cfg) == (8, 16)

    @pytest.mark.parametrize("interleave_size", [4, 8])
    def test_moe_state_dict_round_trip_recover_contiguous(self, interleave_size, patch_print_rank_0):
        """MoE fc1 weight + bias + unrelated tensor: full round-trip recovers originals."""
        w = torch.randn(2 * interleave_size * 4, 16)
        b = torch.randn(2 * interleave_size * 2)
        passthrough = torch.randn(3, 7)
        original = {
            MOE_FC1_KEY: w.clone(),
            MOE_FC1_BIAS_KEY: b.clone(),
            "decoder.layers.0.mlp.linear_fc2.weight": passthrough.clone(),
        }
        after_load = _process_state_dict_for_glu_interleaving(
            {k: v.clone() for k, v in original.items()}, interleave_size, interleave=True
        )
        after_save = _process_state_dict_for_glu_interleaving(after_load, interleave_size, interleave=False)
        assert torch.equal(after_save[MOE_FC1_KEY], original[MOE_FC1_KEY])
        assert torch.equal(after_save[MOE_FC1_BIAS_KEY], original[MOE_FC1_BIAS_KEY])
        assert torch.equal(
            after_save["decoder.layers.0.mlp.linear_fc2.weight"],
            original["decoder.layers.0.mlp.linear_fc2.weight"],
        )

    @pytest.mark.parametrize("interleave_size", [4, 8])
    def test_dense_state_dict_round_trip_with_fusion_env(self, interleave_size, monkeypatch, patch_print_rank_0):
        """Dense fc1 participates only with USE_ACT_FUSION_FOR_DENSE=1; round-trip recovers contiguous tensors."""
        monkeypatch.setenv("USE_ACT_FUSION_FOR_DENSE", "1")
        w = torch.randn(2 * interleave_size * 3, 8)
        b = torch.randn(2 * interleave_size * 5)
        original = {
            DENSE_FC1_KEY: w.clone(),
            DENSE_FC1_BIAS_KEY: b.clone(),
        }
        after_load = _process_state_dict_for_glu_interleaving(
            {k: v.clone() for k, v in original.items()}, interleave_size, interleave=True
        )
        after_save = _process_state_dict_for_glu_interleaving(after_load, interleave_size, interleave=False)
        assert torch.equal(after_save[DENSE_FC1_KEY], original[DENSE_FC1_KEY])
        assert torch.equal(after_save[DENSE_FC1_BIAS_KEY], original[DENSE_FC1_BIAS_KEY])

    def test_shared_expert_state_dict_round_trip_recover_contiguous(self, patch_print_rank_0):
        """Shared expert fc1 uses its own interleave size and leaves routed/dense tensors untouched."""
        shared_interleave_size = 32
        routed_interleave_size = 8
        shared_w = torch.randn(2 * shared_interleave_size * 2, 16)
        shared_b = torch.randn(2 * shared_interleave_size * 2)
        routed_w = torch.randn(2 * routed_interleave_size * 2, 16)
        dense_w = torch.randn(2 * shared_interleave_size * 2, 16)
        original = {
            SHARED_FC1_KEY: shared_w.clone(),
            SHARED_FC1_BIAS_KEY: shared_b.clone(),
            MOE_FC1_KEY: routed_w.clone(),
            DENSE_FC1_KEY: dense_w.clone(),
        }
        after_load = _process_state_dict_for_model_glu_interleaving(
            {k: v.clone() for k, v in original.items()},
            routed_interleave_size=None,
            shared_interleave_size=shared_interleave_size,
            interleave=True,
        )
        assert not torch.equal(after_load[SHARED_FC1_KEY], original[SHARED_FC1_KEY])
        assert torch.equal(after_load[MOE_FC1_KEY], original[MOE_FC1_KEY])
        assert torch.equal(after_load[DENSE_FC1_KEY], original[DENSE_FC1_KEY])

        after_save = _process_state_dict_for_model_glu_interleaving(
            after_load,
            routed_interleave_size=None,
            shared_interleave_size=shared_interleave_size,
            interleave=False,
        )
        assert torch.equal(after_save[SHARED_FC1_KEY], original[SHARED_FC1_KEY])
        assert torch.equal(after_save[SHARED_FC1_BIAS_KEY], original[SHARED_FC1_BIAS_KEY])
        assert torch.equal(after_save[MOE_FC1_KEY], original[MOE_FC1_KEY])
        assert torch.equal(after_save[DENSE_FC1_KEY], original[DENSE_FC1_KEY])

    def test_shared_expert_load_uses_configured_interleave_size(self, patch_print_rank_0):
        """Loading the same checkpoint swizzles shared expert fc1 only when shared interleaving is configured."""
        shared_interleave_size = 32
        shared_w = torch.arange(2 * shared_interleave_size * 2 * 3, dtype=torch.float32).reshape(
            2 * shared_interleave_size * 2, 3
        )
        shared_b = torch.arange(2 * shared_interleave_size * 2, dtype=torch.float32)
        checkpoint_state = {
            SHARED_FC1_KEY: shared_w.clone(),
            SHARED_FC1_BIAS_KEY: shared_b.clone(),
        }

        non_swizzled = _process_state_dict_for_model_glu_interleaving(
            {k: v.clone() for k, v in checkpoint_state.items()},
            routed_interleave_size=None,
            shared_interleave_size=None,
            interleave=True,
        )
        swizzled = _process_state_dict_for_model_glu_interleaving(
            {k: v.clone() for k, v in checkpoint_state.items()},
            routed_interleave_size=None,
            shared_interleave_size=shared_interleave_size,
            interleave=True,
        )

        assert torch.equal(non_swizzled[SHARED_FC1_KEY], shared_w)
        assert torch.equal(non_swizzled[SHARED_FC1_BIAS_KEY], shared_b)
        assert torch.equal(
            swizzled[SHARED_FC1_KEY],
            _interleave_glu_tensor(shared_w, shared_interleave_size),
        )
        assert torch.equal(
            swizzled[SHARED_FC1_BIAS_KEY],
            _interleave_glu_tensor(shared_b, shared_interleave_size),
        )

    def test_model_glu_interleaving_round_trip_with_different_routed_and_shared_sizes(
        self, monkeypatch, patch_print_rank_0
    ):
        """Routed/dense and shared fc1 tensors use independent interleave sizes in the two-pass path."""
        monkeypatch.setenv("USE_ACT_FUSION_FOR_DENSE", "1")
        routed_interleave_size = 8
        shared_interleave_size = 32
        routed_w = torch.arange(2 * routed_interleave_size * 2 * 3, dtype=torch.float32).reshape(
            2 * routed_interleave_size * 2, 3
        )
        routed_b = torch.arange(2 * routed_interleave_size * 2, dtype=torch.float32)
        dense_w = torch.arange(2 * routed_interleave_size * 3 * 5, dtype=torch.float32).reshape(
            2 * routed_interleave_size * 3, 5
        )
        dense_b = torch.arange(2 * routed_interleave_size * 3, dtype=torch.float32)
        shared_w = torch.arange(2 * shared_interleave_size * 2 * 7, dtype=torch.float32).reshape(
            2 * shared_interleave_size * 2, 7
        )
        shared_b = torch.arange(2 * shared_interleave_size * 2, dtype=torch.float32)
        passthrough = torch.arange(11, dtype=torch.float32)
        original = {
            MOE_FC1_KEY: routed_w.clone(),
            MOE_FC1_BIAS_KEY: routed_b.clone(),
            DENSE_FC1_KEY: dense_w.clone(),
            DENSE_FC1_BIAS_KEY: dense_b.clone(),
            SHARED_FC1_KEY: shared_w.clone(),
            SHARED_FC1_BIAS_KEY: shared_b.clone(),
            "decoder.layers.0.mlp.linear_fc2.weight": passthrough.clone(),
        }

        with patch(
            f"{_CKPT_MOD}._process_state_dict_for_glu_interleaving",
            wraps=_process_state_dict_for_glu_interleaving,
        ) as mock_process:
            after_load = _process_state_dict_for_model_glu_interleaving(
                {k: v.clone() for k, v in original.items()},
                routed_interleave_size=routed_interleave_size,
                shared_interleave_size=shared_interleave_size,
                interleave=True,
            )

        assert mock_process.call_count == 2
        assert mock_process.call_args_list[0].args[1] == routed_interleave_size
        assert mock_process.call_args_list[0].kwargs["include_routed_experts"] is True
        assert mock_process.call_args_list[0].kwargs["include_shared_experts"] is False
        assert mock_process.call_args_list[0].kwargs["include_dense"] is True
        assert mock_process.call_args_list[1].args[1] == shared_interleave_size
        assert mock_process.call_args_list[1].kwargs["include_routed_experts"] is False
        assert mock_process.call_args_list[1].kwargs["include_shared_experts"] is True
        assert mock_process.call_args_list[1].kwargs["include_dense"] is False

        assert torch.equal(
            after_load[MOE_FC1_KEY], _interleave_glu_tensor(original[MOE_FC1_KEY], routed_interleave_size)
        )
        assert torch.equal(
            after_load[MOE_FC1_BIAS_KEY],
            _interleave_glu_tensor(original[MOE_FC1_BIAS_KEY], routed_interleave_size),
        )
        assert torch.equal(
            after_load[DENSE_FC1_KEY],
            _interleave_glu_tensor(original[DENSE_FC1_KEY], routed_interleave_size),
        )
        assert torch.equal(
            after_load[DENSE_FC1_BIAS_KEY],
            _interleave_glu_tensor(original[DENSE_FC1_BIAS_KEY], routed_interleave_size),
        )
        assert torch.equal(
            after_load[SHARED_FC1_KEY],
            _interleave_glu_tensor(original[SHARED_FC1_KEY], shared_interleave_size),
        )
        assert torch.equal(
            after_load[SHARED_FC1_BIAS_KEY],
            _interleave_glu_tensor(original[SHARED_FC1_BIAS_KEY], shared_interleave_size),
        )
        assert torch.equal(after_load["decoder.layers.0.mlp.linear_fc2.weight"], passthrough)

        after_save = _process_state_dict_for_model_glu_interleaving(
            after_load,
            routed_interleave_size=routed_interleave_size,
            shared_interleave_size=shared_interleave_size,
            interleave=False,
        )
        for key, value in original.items():
            assert torch.equal(after_save[key], value)

    def test_model_glu_interleaving_round_trip_with_equal_routed_and_shared_sizes(
        self, monkeypatch, patch_print_rank_0
    ):
        """Equal routed/shared interleave sizes use the one-pass fast path."""
        monkeypatch.setenv("USE_ACT_FUSION_FOR_DENSE", "1")
        interleave_size = 8
        routed_w = torch.arange(2 * interleave_size * 2 * 3, dtype=torch.float32).reshape(2 * interleave_size * 2, 3)
        routed_b = torch.arange(2 * interleave_size * 2, dtype=torch.float32)
        dense_w = torch.arange(2 * interleave_size * 3 * 5, dtype=torch.float32).reshape(2 * interleave_size * 3, 5)
        dense_b = torch.arange(2 * interleave_size * 3, dtype=torch.float32)
        shared_w = torch.arange(2 * interleave_size * 4 * 7, dtype=torch.float32).reshape(2 * interleave_size * 4, 7)
        shared_b = torch.arange(2 * interleave_size * 4, dtype=torch.float32)
        original = {
            MOE_FC1_KEY: routed_w.clone(),
            MOE_FC1_BIAS_KEY: routed_b.clone(),
            DENSE_FC1_KEY: dense_w.clone(),
            DENSE_FC1_BIAS_KEY: dense_b.clone(),
            SHARED_FC1_KEY: shared_w.clone(),
            SHARED_FC1_BIAS_KEY: shared_b.clone(),
        }

        with patch(
            f"{_CKPT_MOD}._process_state_dict_for_glu_interleaving",
            wraps=_process_state_dict_for_glu_interleaving,
        ) as mock_process:
            after_load = _process_state_dict_for_model_glu_interleaving(
                {k: v.clone() for k, v in original.items()},
                routed_interleave_size=interleave_size,
                shared_interleave_size=interleave_size,
                interleave=True,
            )

        assert mock_process.call_count == 1
        assert mock_process.call_args.args[1] == interleave_size
        assert mock_process.call_args.kwargs["include_routed_experts"] is True
        assert mock_process.call_args.kwargs["include_shared_experts"] is True
        assert mock_process.call_args.kwargs["include_dense"] is True

        for key, value in original.items():
            assert torch.equal(after_load[key], _interleave_glu_tensor(value, interleave_size))

        after_save = _process_state_dict_for_model_glu_interleaving(
            after_load,
            routed_interleave_size=interleave_size,
            shared_interleave_size=interleave_size,
            interleave=False,
        )
        for key, value in original.items():
            assert torch.equal(after_save[key], value)


class TestMegatronFSDPCheckpointRoundTrip:
    """
    Megatron-FSDP DTensor path: contiguous → interleave → de-interleave recovers originals.

    NOTE(@cspades): These do NOT test DTensor or Megatron-FSDP un-even sharded gather.
    This only tests the non-distributed logic in _process_state_dict_for_glu_interleaving.
    """

    @pytest.fixture(autouse=True)
    def _fsdp_mocks(self, patch_print_rank_0):
        with (
            patch(f"{_CKPT_MOD}.preprocess_state_dict_for_uneven_dtensor", side_effect=lambda d: d),
            patch(f"{_CKPT_MOD}.gather_uneven_dtensor_to_full_tensor", side_effect=_mock_gather),
            patch(f"{_CKPT_MOD}.DTensor", _FakeDTensor),
        ):
            yield

    @pytest.mark.parametrize("interleave_size", [4, 8])
    def test_moe_fsdp_round_trip_recovers_contiguous(self, interleave_size):
        """MoE fc1 weight + bias + passthrough: FSDP DTensor round-trip recovers contiguous originals."""
        w = torch.randn(2 * interleave_size * 4, 16)
        b = torch.randn(2 * interleave_size * 2)
        passthrough = torch.randn(3, 7)
        original_w, original_b, original_pt = w.clone(), b.clone(), passthrough.clone()

        state = {
            MOE_FC1_KEY: _FakeDTensor(w),
            MOE_FC1_BIAS_KEY: _FakeDTensor(b),
            "decoder.layers.0.mlp.linear_fc2.weight": passthrough,
        }

        after_load = _process_state_dict_for_glu_interleaving(
            state,
            interleave_size,
            interleave=True,
            use_megatron_fsdp=True,
        )
        assert not torch.equal(after_load[MOE_FC1_KEY]._local_tensor._data, original_w)

        after_save = _process_state_dict_for_glu_interleaving(
            after_load,
            interleave_size,
            interleave=False,
            use_megatron_fsdp=True,
        )
        assert torch.equal(after_save[MOE_FC1_KEY]._local_tensor._data, original_w)
        assert torch.equal(after_save[MOE_FC1_BIAS_KEY]._local_tensor._data, original_b)
        assert torch.equal(
            after_save["decoder.layers.0.mlp.linear_fc2.weight"],
            original_pt,
        )

    @pytest.mark.parametrize("interleave_size", [4, 8])
    def test_dense_fsdp_round_trip_with_fusion_env(self, interleave_size, monkeypatch):
        """Dense fc1 with USE_ACT_FUSION_FOR_DENSE=1: FSDP DTensor round-trip recovers contiguous tensors."""
        monkeypatch.setenv("USE_ACT_FUSION_FOR_DENSE", "1")
        w = torch.randn(2 * interleave_size * 3, 8)
        b = torch.randn(2 * interleave_size * 5)
        original_w, original_b = w.clone(), b.clone()

        state = {
            DENSE_FC1_KEY: _FakeDTensor(w),
            DENSE_FC1_BIAS_KEY: _FakeDTensor(b),
        }

        after_load = _process_state_dict_for_glu_interleaving(
            state,
            interleave_size,
            interleave=True,
            use_megatron_fsdp=True,
        )
        after_save = _process_state_dict_for_glu_interleaving(
            after_load,
            interleave_size,
            interleave=False,
            use_megatron_fsdp=True,
        )
        assert torch.equal(after_save[DENSE_FC1_KEY]._local_tensor._data, original_w)
        assert torch.equal(after_save[DENSE_FC1_BIAS_KEY]._local_tensor._data, original_b)


@pytest.mark.unit
@pytest.mark.parametrize("leaf", ["weight", "bias", "to_wrap.weight", "to_wrap.bias"])
@pytest.mark.parametrize("interleave", [False, True])
def test_sequential_expert_checkpoint_keeps_contiguous_rows(leaf, interleave, patch_print_rank_0):
    key = f"decoder.layers.0.mlp.experts.local_experts.0.linear_fc1.{leaf}"
    weight = torch.arange(192, dtype=torch.bfloat16)
    state_dict = {key: weight}
    processed = _process_state_dict_for_glu_interleaving(state_dict, 32, interleave=interleave)
    assert processed[key] is weight


def _glu_run_config(*, routed=None, shared=None, tp=1, etp=None, grouped_shared=True, grouped=True):
    return {
        "gated_linear_unit": True,
        "moe_grouped_gemm": grouped,
        "moe_mlp_glu_interleave_size": routed,
        "moe_shared_expert_glu_interleave_size": shared,
        "use_grouped_gemm_for_shared_expert": grouped_shared,
        "tensor_model_parallel_size": tp,
        "expert_tensor_parallel_size": etp,
    }


def _validate_optimizer_layout(saved, current):
    _validate_glu_optimizer_layout(saved, [], SimpleNamespace(model=SimpleNamespace(**current)))


@pytest.mark.unit
class TestGluOptimizerLayoutGuard:
    """Optimizer state keeps the saved runtime FC1 row layout, so a layout change must not restore it."""

    @pytest.mark.parametrize(
        ("saved", "current", "kind"),
        [
            ({"routed": 32}, {"routed": None}, "routed expert"),
            ({"routed": None}, {"routed": 32}, "routed expert"),
            ({"routed": 32}, {"routed": 16}, "routed expert"),
            ({"shared": 32}, {"shared": None}, "shared expert"),
        ],
    )
    def test_interleave_change_rejects_optimizer_restore(self, saved, current, kind):
        with pytest.raises(ValueError, match=f"Cannot restore {kind} GLU optimizer state"):
            _validate_optimizer_layout(_glu_run_config(**saved), _glu_run_config(**current))

    @pytest.mark.parametrize("size", [None, 32])
    def test_matching_layout_restores_optimizer(self, size):
        config = _glu_run_config(routed=size, shared=size, tp=2, etp=1)
        _validate_optimizer_layout(config, dict(config))

    @pytest.mark.parametrize(
        ("saved", "current", "kind"),
        [
            ({"routed": 32, "etp": 1}, {"routed": 32, "etp": 2}, "routed expert"),
            ({"routed": 32, "tp": 2}, {"routed": 32, "tp": 1}, "routed expert"),
            ({"shared": 32, "tp": 1}, {"shared": 32, "tp": 2}, "shared expert"),
        ],
    )
    def test_interleaved_layout_rejects_repartitioned_optimizer(self, saved, current, kind):
        # Without an explicit expert TP, routed rows are partitioned by TP.
        with pytest.raises(ValueError, match=f"Cannot restore {kind} GLU optimizer state"):
            _validate_optimizer_layout(_glu_run_config(**saved), _glu_run_config(**current))

    @pytest.mark.parametrize(
        ("saved", "current"),
        [
            ({"routed": 4}, {"routed": 4}),
            ({"routed": 4}, {"routed": None}),
            ({"routed": None}, {"routed": 4}),
            ({"routed": 4}, {"routed": 16}),
            ({"routed": 32, "etp": 1}, {"routed": 32, "etp": 2}),
        ],
    )
    def test_sequential_experts_ignore_unused_interleave_setting(self, saved, current):
        # SequentialMLP keeps contiguous gate/up rows whatever the grouped-expert setting says.
        _validate_optimizer_layout(_glu_run_config(**saved, grouped=False), _glu_run_config(**current, grouped=False))

    def test_switching_interleaved_grouped_experts_to_sequential_rejects(self):
        with pytest.raises(ValueError, match="Cannot restore routed expert GLU optimizer state"):
            _validate_optimizer_layout(_glu_run_config(routed=32), _glu_run_config(routed=32, grouped=False))

    def test_switching_contiguous_grouped_experts_to_sequential_restores(self):
        _validate_optimizer_layout(_glu_run_config(routed=None), _glu_run_config(routed=32, grouped=False))

    def test_saved_config_without_grouped_gemm_field_is_treated_as_grouped(self):
        # MCore defaults moe_grouped_gemm to True, so a run config that omits it used grouped experts.
        saved = _glu_run_config(routed=32)
        del saved["moe_grouped_gemm"]
        with pytest.raises(ValueError, match="Cannot restore routed expert GLU optimizer state"):
            _validate_optimizer_layout(saved, _glu_run_config(routed=None))

    def test_contiguous_layout_adds_no_repartitioning_restriction(self):
        _validate_optimizer_layout(_glu_run_config(tp=1, etp=1), _glu_run_config(tp=2, etp=2))

    def test_inactive_shared_interleave_setting_is_ignored(self):
        saved = _glu_run_config(shared=32, grouped_shared=False)
        _validate_optimizer_layout(saved, _glu_run_config(shared=None, grouped_shared=False))

    def test_dense_layout_follows_fusion_env(self, monkeypatch):
        monkeypatch.setenv("USE_ACT_FUSION_FOR_DENSE", "1")
        with pytest.raises(ValueError, match="Cannot restore dense GLU optimizer state"):
            _validate_optimizer_layout(
                _glu_run_config(routed=32, tp=1, etp=1), _glu_run_config(routed=32, tp=2, etp=1)
            )

    def test_nested_transformer_run_config_is_read(self):
        saved = {"transformer": _glu_run_config(routed=32)}
        with pytest.raises(ValueError, match="Cannot restore routed expert GLU optimizer state"):
            _validate_optimizer_layout(saved, _glu_run_config(routed=None))

    def test_run_config_without_glu_fields_is_not_checked(self):
        # Local checkpoints and legacy Megatron-LM args only record parallel sizes.
        _validate_optimizer_layout({"tensor_model_parallel_size": 1}, _glu_run_config(routed=32))
