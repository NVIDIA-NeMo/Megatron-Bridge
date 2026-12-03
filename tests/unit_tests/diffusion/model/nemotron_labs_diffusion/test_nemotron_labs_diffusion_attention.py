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

"""Unit tests for NemotronLabsDiffusionAttention and its helper functions."""

import math
import types
from unittest.mock import MagicMock, patch

import pytest
import torch
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.transformer_config import TransformerConfig

from megatron.bridge.diffusion.models.common.nemotron_labs_diffusion_attention import (
    Ministral3RotaryEmbedding,
    PaddedBlockMaskCache,
    _get_llama_4_attn_scale,
    apply_rotary_pos_emb,
    repeat_kv,
    rotate_half,
)


pytestmark = [pytest.mark.unit]

# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------


def _make_config(
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 8,
    seq_len: int = 16,
    block_size: int = 4,
    apply_llama4: bool = True,
    apply_qk_scaling: bool = False,
) -> TransformerConfig:
    """Build a minimal TransformerConfig for NemotronLabsDiffusionAttention."""
    from megatron.bridge.diffusion.models.nemotron_labs_diffusion.nemotron_labs_diffusion_provider import (
        NemotronLabsDiffusionModelProvider,
    )

    cfg = NemotronLabsDiffusionModelProvider(
        num_layers=1,
        hidden_size=num_heads * head_dim,
        num_attention_heads=num_heads,
        num_query_groups=num_kv_heads,
        kv_channels=head_dim,
        context_parallel_size=1,
        tensor_model_parallel_size=1,
        use_cpu_initialization=True,
        seq_length=seq_len,
        block_size=block_size,
        apply_llama4_style_query_key_layer_scaling=apply_llama4,
        llama4_scaling_beta=0.1 if apply_llama4 else None,
        yarn_original_max_position_embeddings=seq_len,
        sequence_parallel=False,
        apply_query_key_layer_scaling=apply_qk_scaling,
        attention_dropout=0.0,
        rotary_base=10000.0,
    )
    return cfg


def _make_pg_collection() -> MagicMock:
    mock_tp_pg = MagicMock()
    mock_tp_pg.size.return_value = 1
    pg_collection = MagicMock()
    pg_collection.tp = mock_tp_pg
    return pg_collection


def _make_attention(
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 8,
    seq_len: int = 16,
    block_size: int = 4,
    layer_number: int = 1,
    apply_llama4: bool = True,
    apply_qk_scaling: bool = False,
    block_mask_cache: PaddedBlockMaskCache | None = None,
):
    """Instantiate NemotronLabsDiffusionAttention with compute_block_mask mocked."""
    cfg = _make_config(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        block_size=block_size,
        apply_llama4=apply_llama4,
        apply_qk_scaling=apply_qk_scaling,
    )
    from megatron.bridge.diffusion.models.common.nemotron_labs_diffusion_attention import (
        NemotronLabsDiffusionAttention,
    )

    with patch(
        "megatron.bridge.diffusion.models.common.nemotron_labs_diffusion_attention.compute_block_mask",
        return_value=MagicMock(),
    ):
        return NemotronLabsDiffusionAttention(
            cfg,
            layer_number,
            AttnMaskType.causal,
            "self",
            pg_collection=_make_pg_collection(),
            block_mask_cache=block_mask_cache,
        )


# ---------------------------------------------------------------------------
# TestRotateHalf
# ---------------------------------------------------------------------------


class TestRotateHalf:
    def test_shape_preserved(self):
        x = torch.randn(3, 4, 8)
        assert rotate_half(x).shape == x.shape

    def test_negation_of_second_half(self):
        x = torch.randn(2, 8)
        out = rotate_half(x)
        assert torch.allclose(out[..., : x.shape[-1] // 2], -x[..., x.shape[-1] // 2 :])

    def test_first_half_is_second_input_half(self):
        x = torch.randn(2, 8)
        out = rotate_half(x)
        assert torch.allclose(out[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2])

    def test_odd_last_dim_rounds_down(self):
        """With last dim=5, floor(5/2)=2: x1 has 2 elements, x2 has 3."""
        x = torch.randn(2, 5)
        out = rotate_half(x)
        assert out.shape == x.shape
        assert torch.allclose(out[..., :3], -x[..., 2:])
        assert torch.allclose(out[..., 3:], x[..., :2])


# ---------------------------------------------------------------------------
# TestApplyRotaryPosEmb
# ---------------------------------------------------------------------------


class TestApplyRotaryPosEmb:
    def test_output_shapes(self):
        q = torch.randn(2, 4, 8, 16)
        k = torch.randn(2, 4, 8, 16)
        cos = torch.randn(2, 8, 16)
        sin = torch.randn(2, 8, 16)
        q_e, k_e = apply_rotary_pos_emb(q, k, cos, sin)
        assert q_e.shape == q.shape
        assert k_e.shape == k.shape

    def test_identity_with_zero_sin(self):
        """When cos=1 and sin=0, embedding should be identity."""
        q = torch.randn(2, 4, 8, 16)
        k = torch.randn(2, 4, 8, 16)
        cos = torch.ones(2, 8, 16)
        sin = torch.zeros(2, 8, 16)
        q_e, k_e = apply_rotary_pos_emb(q, k, cos, sin)
        assert torch.allclose(q_e, q, atol=1e-6)
        assert torch.allclose(k_e, k, atol=1e-6)

    def test_unsqueeze_dim_zero(self):
        q = torch.randn(2, 4, 8, 16)
        k = torch.randn(2, 4, 8, 16)
        cos = torch.ones(4, 8, 16)
        sin = torch.zeros(4, 8, 16)
        q_e, k_e = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=0)
        assert q_e.shape == q.shape
        assert torch.allclose(q_e, q, atol=1e-6)

    def test_q_and_k_transformed_independently(self):
        """Modifying k should not affect q_embed."""
        q = torch.randn(1, 4, 8, 16)
        k1 = torch.randn(1, 4, 8, 16)
        k2 = torch.randn(1, 4, 8, 16)
        cos = torch.randn(1, 8, 16)
        sin = torch.randn(1, 8, 16)
        q_e1, _ = apply_rotary_pos_emb(q, k1, cos, sin)
        q_e2, _ = apply_rotary_pos_emb(q, k2, cos, sin)
        assert torch.allclose(q_e1, q_e2)


# ---------------------------------------------------------------------------
# TestRepeatKv
# ---------------------------------------------------------------------------


class TestRepeatKv:
    def test_n_rep_1_returns_same_tensor(self):
        x = torch.randn(2, 4, 8, 16)
        out = repeat_kv(x, 1)
        assert out is x

    def test_output_shape_with_n_rep(self):
        batch, num_kv_heads, slen, head_dim = 2, 2, 8, 16
        x = torch.randn(batch, num_kv_heads, slen, head_dim)
        n_rep = 4
        out = repeat_kv(x, n_rep)
        assert out.shape == (batch, num_kv_heads * n_rep, slen, head_dim)

    def test_values_repeated(self):
        """Each KV head value should appear n_rep times consecutively."""
        batch, num_kv_heads, slen, head_dim = 1, 2, 4, 8
        x = torch.randn(batch, num_kv_heads, slen, head_dim)
        n_rep = 3
        out = repeat_kv(x, n_rep)
        for h in range(num_kv_heads):
            for r in range(n_rep):
                assert torch.allclose(out[:, h * n_rep + r, :, :], x[:, h, :, :])


# ---------------------------------------------------------------------------
# TestGetLlama4AttnScale
# ---------------------------------------------------------------------------


class TestGetLlama4AttnScale:
    def test_scale_at_position_zero_is_one(self):
        pos = torch.tensor([0.0])
        out = _get_llama_4_attn_scale(pos, beta=0.5, max_position_embeddings=8)
        assert torch.allclose(out, torch.ones_like(out), atol=1e-6)

    def test_scale_increases_with_position(self):
        pos_low = torch.tensor([4.0])
        pos_high = torch.tensor([16.0])
        out_low = _get_llama_4_attn_scale(pos_low, beta=0.1, max_position_embeddings=8)
        out_high = _get_llama_4_attn_scale(pos_high, beta=0.1, max_position_embeddings=8)
        assert out_high.item() > out_low.item()

    def test_output_shape(self):
        """Output should have an extra trailing dimension of size 1."""
        pos = torch.arange(4, dtype=torch.float)
        out = _get_llama_4_attn_scale(pos, beta=0.1, max_position_embeddings=8)
        assert out.shape[-1] == 1
        assert out.shape[:-1] == pos.shape


# ---------------------------------------------------------------------------
# TestMinistral3RotaryEmbedding
# ---------------------------------------------------------------------------


class TestMinistral3RotaryEmbedding:
    def _make_hf_config(self, seq_len: int = 16, num_heads: int = 4, head_dim: int = 8):
        return types.SimpleNamespace(
            max_position_embeddings=seq_len,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            num_attention_heads=num_heads,
            hidden_size=num_heads * head_dim,
        )

    def test_forward_output_shapes(self):
        hf_cfg = self._make_hf_config(seq_len=16, num_heads=4, head_dim=8)
        rope = Ministral3RotaryEmbedding(hf_cfg)
        x = torch.randn(2, 4, 16, 8)  # [b, np, sq, hn]
        position_ids = torch.arange(16).unsqueeze(0)  # [1, sq]
        cos, sin = rope(x, position_ids)
        assert cos.shape == (1, 16, 8)
        assert sin.shape == (1, 16, 8)

    def test_forward_cos_sin_dtype_matches_input(self):
        hf_cfg = self._make_hf_config()
        rope = Ministral3RotaryEmbedding(hf_cfg)
        x = torch.randn(1, 4, 16, 8).to(torch.float32)
        pos = torch.arange(16).unsqueeze(0)
        cos, sin = rope(x, pos)
        assert cos.dtype == x.dtype
        assert sin.dtype == x.dtype

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_model_dtype_cast_preserves_rotary_frequencies(self, dtype, device):
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA is unavailable")
        rope = Ministral3RotaryEmbedding(self._make_hf_config(seq_len=32768, head_dim=64), device=device)
        position_ids = torch.tensor([[0, 1, 127, 1023, 4095, 16383]], device=device)
        x = torch.empty(1, 4, position_ids.shape[1], 64, dtype=dtype, device=device)
        expected_cos, expected_sin = rope(x, position_ids)

        # Simulate casting the complete model, including its registered buffers.
        rope.to(dtype=dtype)
        assert rope.inv_freq.dtype == dtype
        actual_cos, actual_sin = rope(x, position_ids)

        torch.testing.assert_close(actual_cos, expected_cos, rtol=0, atol=0)
        torch.testing.assert_close(actual_sin, expected_sin, rtol=0, atol=0)

    def test_default_rope_type_initializes(self):
        hf_cfg = self._make_hf_config()
        rope = Ministral3RotaryEmbedding(hf_cfg)
        assert rope.rope_type == "default"
        assert rope.inv_freq is not None


# ---------------------------------------------------------------------------
# TestNemotronLabsDiffusionAttentionInit
# ---------------------------------------------------------------------------


class TestLazyDiffusionMask:
    def test_ar_forward_backward_never_builds_diffusion_mask(self):
        from megatron.bridge.diffusion.models.common import nemotron_labs_diffusion_attention as module

        with patch.object(module, "compute_block_mask", side_effect=AssertionError("unused diffusion mask")):
            attn = module.NemotronLabsDiffusionAttention(
                _make_config(seq_len=49152),
                1,
                AttnMaskType.causal,
                "self",
                pg_collection=_make_pg_collection(),
            )
            attn.set_inference_mode(True)
            attn.set_inference_params(causal=True, cache_enabled=False)
            q = torch.randn(8, 1, 4, 8, requires_grad=True)
            k = torch.randn(8, 1, 2, 8, requires_grad=True)
            v = torch.randn(8, 1, 2, 8, requires_grad=True)
            attn(q, k, v).square().mean().backward()
            assert attn.mask is None
            for tensor in (q, k, v):
                assert tensor.grad is not None and torch.isfinite(tensor.grad).all()

    def test_diffusion_forward_builds_mask_once(self):
        from megatron.bridge.diffusion.models.common import nemotron_labs_diffusion_attention as module

        attn = _make_attention(apply_llama4=False)
        attn.config.sequence_parallel = True
        q = torch.randn(16, 1, 4, 8)
        k = torch.randn(16, 1, 2, 8)
        v = torch.randn(16, 1, 2, 8)
        sentinel = object()
        with (
            patch.object(module, "compute_block_mask", return_value=sentinel) as build,
            patch.object(module, "fused_flex_attention", side_effect=lambda q, k, v, **kw: q) as forward,
        ):
            attn(q, k, v)
            attn(q, k, v)
        build.assert_called_once_with(4, 8, device=q.device)
        assert attn.mask is sentinel
        assert all(call.kwargs["block_mask"] is sentinel for call in forward.call_args_list)


class TestNemotronLabsDiffusionAttentionInit:
    def test_softmax_scale_computed_correctly(self):
        head_dim = 8
        attn = _make_attention(head_dim=head_dim)
        assert abs(attn.softmax_scale - 1.0 / math.sqrt(head_dim)) < 1e-6

    def test_layer_scaling_divides_softmax_scale(self):
        head_dim = 8
        layer_number = 3
        attn = _make_attention(head_dim=head_dim, layer_number=layer_number, apply_qk_scaling=True)
        expected = (1.0 / math.sqrt(head_dim)) / layer_number
        assert abs(attn.softmax_scale - expected) < 1e-6

    def test_inference_mode_defaults(self):
        attn = _make_attention()
        assert attn._inference_mode is False
        assert attn._cache_enabled is False
        assert attn._kv_cache_k is None
        assert attn._kv_cache_v is None
        assert attn._kv_cache_seq_len == 0

    def test_set_inference_mode_true(self):
        attn = _make_attention()
        attn.set_inference_mode(True)
        assert attn._inference_mode is True

    def test_set_inference_mode_false_clears_cache(self):
        attn = _make_attention()
        attn.set_inference_mode(True)
        attn.set_inference_params(causal=True, cache_enabled=True)
        # Simulate a cached state
        attn._kv_cache_k = torch.randn(2, 2, 4, 8)
        attn._kv_cache_v = torch.randn(2, 2, 4, 8)
        attn._kv_cache_seq_len = 4

        attn.set_inference_mode(False)
        assert attn._kv_cache_k is None
        assert attn._kv_cache_v is None
        assert attn._kv_cache_seq_len == 0

    def test_set_inference_params(self):
        attn = _make_attention()
        attn.set_inference_params(causal=False, cache_enabled=True)
        assert attn._inference_causal is False
        assert attn._cache_enabled is True

    def test_clear_kv_cache(self):
        attn = _make_attention()
        attn._kv_cache_k = torch.randn(2, 2, 4, 8)
        attn._kv_cache_v = torch.randn(2, 2, 4, 8)
        attn._kv_cache_seq_len = 4
        attn.clear_kv_cache()
        assert attn._kv_cache_k is None
        assert attn._kv_cache_v is None
        assert attn._kv_cache_seq_len == 0


# ---------------------------------------------------------------------------
# TestNemotronLabsDiffusionAttentionInferenceForward
# ---------------------------------------------------------------------------


class TestNemotronLabsDiffusionAttentionInferenceForward:
    """Tests for NemotronLabsDiffusionAttention._inference_forward via forward()."""

    NUM_HEADS = 4
    NUM_KV_HEADS = 2
    HEAD_DIM = 8
    SEQ_LEN = 16
    BATCH = 2

    def _attn(self, **kw):
        defaults = dict(
            num_heads=self.NUM_HEADS,
            num_kv_heads=self.NUM_KV_HEADS,
            head_dim=self.HEAD_DIM,
            seq_len=self.SEQ_LEN,
        )
        defaults.update(kw)
        attn = _make_attention(**defaults)
        attn.set_inference_mode(True)
        return attn

    def _qkv(self, sq: int = None):
        sq = sq or self.SEQ_LEN
        q = torch.randn(sq, self.BATCH, self.NUM_HEADS, self.HEAD_DIM)
        k = torch.randn(sq, self.BATCH, self.NUM_KV_HEADS, self.HEAD_DIM)
        v = torch.randn(sq, self.BATCH, self.NUM_KV_HEADS, self.HEAD_DIM)
        return q, k, v

    def test_inference_forward_output_shape(self):
        attn = self._attn()
        attn.set_inference_params(causal=True, cache_enabled=False)
        q, k, v = self._qkv()
        out = attn(q, k, v)
        hidden_size_per_partition = self.NUM_HEADS * self.HEAD_DIM
        assert out.shape == (self.SEQ_LEN, self.BATCH, hidden_size_per_partition)

    def test_inference_causal_prefill_no_cache(self):
        """Causal prefill with sq==sk uses SDPA built-in causal (no explicit mask)."""
        attn = self._attn()
        attn.set_inference_params(causal=True, cache_enabled=False)
        q, k, v = self._qkv()
        out = attn(q, k, v)
        assert out.shape[0] == self.SEQ_LEN

    def test_inference_bidirectional_no_mask(self):
        attn = self._attn()
        attn.set_inference_params(causal=False, cache_enabled=False)
        q, k, v = self._qkv()
        out = attn(q, k, v)
        assert out.shape == (self.SEQ_LEN, self.BATCH, self.NUM_HEADS * self.HEAD_DIM)

    def test_inference_cache_stores_kv(self):
        attn = self._attn()
        attn.set_inference_params(causal=True, cache_enabled=True)
        q, k, v = self._qkv()
        attn(q, k, v)
        assert attn._kv_cache_k is not None
        assert attn._kv_cache_v is not None
        assert attn._kv_cache_seq_len == self.SEQ_LEN

    def test_inference_cache_grows_on_decode(self):
        attn = self._attn()
        attn.set_inference_params(causal=True, cache_enabled=True)
        q, k, v = self._qkv()
        attn(q, k, v)
        assert attn._kv_cache_seq_len == self.SEQ_LEN

        q2, k2, v2 = self._qkv(sq=1)
        attn(q2, k2, v2)
        assert attn._kv_cache_seq_len == self.SEQ_LEN + 1

    def test_inference_causal_decode_with_cache(self):
        """Decode step (sq < sk) builds an explicit causal mask."""
        attn = self._attn()
        attn.set_inference_params(causal=True, cache_enabled=True)
        q, k, v = self._qkv()
        attn(q, k, v)

        q2, k2, v2 = self._qkv(sq=1)
        out2 = attn(q2, k2, v2)
        assert out2.shape == (1, self.BATCH, self.NUM_HEADS * self.HEAD_DIM)

    def test_clear_kv_cache_resets_state(self):
        attn = self._attn()
        attn.set_inference_params(causal=True, cache_enabled=True)
        q, k, v = self._qkv()
        attn(q, k, v)
        assert attn._kv_cache_k is not None

        attn.clear_kv_cache()
        assert attn._kv_cache_k is None
        assert attn._kv_cache_v is None
        assert attn._kv_cache_seq_len == 0


# ---------------------------------------------------------------------------
# Additional coverage: bidirectional mask, llama4 disabled, non-default RoPE
# ---------------------------------------------------------------------------


class TestLlama4ScalingDisabled:
    def test_beta_is_none_when_flag_off(self):
        attn = _make_attention(apply_llama4=False)
        assert attn.beta is None
        assert attn.max_position_embeddings is None

    def test_beta_set_when_flag_on(self):
        attn = _make_attention(apply_llama4=True)
        assert attn.beta == 0.1
        assert attn.max_position_embeddings == 16  # SEQ_LEN default


class TestRotaryEmbeddingNonDefault:
    """Exercises the non-default rope_type branch (YARN init path)."""

    def test_linear_rope_type_initializes(self):
        from megatron.bridge.diffusion.models.common.nemotron_labs_diffusion_attention import (
            Ministral3RotaryEmbedding,
        )

        hf_cfg = types.SimpleNamespace(
            max_position_embeddings=16,
            rope_parameters={
                "rope_type": "linear",
                "rope_theta": 10000.0,
                "factor": 1.0,
            },
            num_attention_heads=4,
            hidden_size=32,
            standardize_rope_params=lambda: None,  # HF stub
        )
        rope = Ministral3RotaryEmbedding(hf_cfg)
        assert rope.rope_type == "linear"
        assert rope.inv_freq is not None
        # The non-default path should set rope_theta and rope_scaling on the config
        assert hasattr(hf_cfg, "rope_theta")
        assert hf_cfg.rope_theta == 10000.0
        assert hasattr(hf_cfg, "rope_scaling")
        # rope_scaling must not contain rope_type itself
        assert "rope_type" not in hf_cfg.rope_scaling

    def test_linear_rope_forward_runs(self):
        from megatron.bridge.diffusion.models.common.nemotron_labs_diffusion_attention import (
            Ministral3RotaryEmbedding,
        )

        hf_cfg = types.SimpleNamespace(
            max_position_embeddings=16,
            rope_parameters={
                "rope_type": "linear",
                "rope_theta": 10000.0,
                "factor": 1.0,
            },
            num_attention_heads=4,
            hidden_size=32,
            standardize_rope_params=lambda: None,  # HF stub
        )
        rope = Ministral3RotaryEmbedding(hf_cfg)
        x = torch.randn(1, 4, 16, 8)
        pos = torch.arange(16).unsqueeze(0)
        cos, sin = rope(x, pos)
        assert cos.shape == (1, 16, 8)
        assert sin.shape == (1, 16, 8)


def test_text_only_provider_scatters_sequence_parallel_embeddings() -> None:
    config = _make_config()
    config.tensor_model_parallel_size = 2
    config.sequence_parallel = True
    assert config.scatter_embedding_sequence_parallel is True


class TestUnpackedContextParallelAttention:
    @pytest.mark.parametrize("rank", range(8))
    def test_global_rope_positions_and_sbhd_batch(self, rank):
        attn = _make_attention(seq_len=128)
        attn.cp_size = 8
        attn._ar_core_attention_kwargs["pg_collection"].cp.rank.return_value = rank
        attn.set_inference_mode(True)
        attn.set_inference_params(causal=True, cache_enabled=False)
        q, k, v = torch.randn(16, 2, 4, 8), torch.randn(16, 2, 2, 8), torch.randn(16, 2, 2, 8)
        core = MagicMock(return_value=torch.zeros(16, 2, 32))
        with (
            patch.object(attn, "_get_ar_core_attention", return_value=core),
            patch.object(attn.rope_embedding_module, "forward", wraps=attn.rope_embedding_module.forward) as rope,
        ):
            out = attn(q, k, v)
        expected = torch.cat(
            (torch.arange(rank * 8, (rank + 1) * 8), torch.arange((15 - rank) * 8, (16 - rank) * 8))
        ).unsqueeze(0)
        torch.testing.assert_close(rope.call_args_list[0].args[1], expected)
        assert core.call_args.args[0].shape == q.shape
        assert core.call_args.args[1].shape == k.shape
        torch.testing.assert_close(core.call_args.args[2], v)
        assert core.call_args.kwargs["attention_mask"] is None
        assert "packed_seq_params" not in core.call_args.kwargs
        assert out.shape == (16, 2, 32)

    @pytest.mark.parametrize("causal,cache", [(False, False), (True, True)])
    def test_rejects_unsupported_cp_modes(self, causal, cache):
        attn = _make_attention()
        attn.cp_size = 8
        attn.set_inference_mode(True)
        attn.set_inference_params(causal=causal, cache_enabled=cache)
        with pytest.raises(ValueError, match="Unpacked CP attention requires"):
            attn(torch.randn(16, 2, 4, 8), torch.randn(16, 2, 2, 8), torch.randn(16, 2, 2, 8))
