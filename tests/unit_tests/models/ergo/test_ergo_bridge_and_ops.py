# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive CPU + SM100 GPU unit tests for Ergo-1 Megatron-Bridge integration."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.module import Float16Module
from safetensors.torch import load_file, save_file

from megatron.bridge import AutoBridge
from megatron.bridge.models.conversion.param_mapping import split_qkv_weights
from megatron.bridge.models.ergo import (
    ErgoBridge,
    ErgoHFConfig,
    ErgoModelBuilder,
    ErgoModelConfig,
    ErgoModelProvider,
    ErgoTransformerConfig,
    build_ergo_cos_sin_cache,
    dequant_mxfp8_to_bf16,
    ergo_r3_routing_replay_context,
    expert_rmsnorm_scale,
    expert_rmsnorm_weighted_sum,
    mxfp8_e4m3_quantize_dequantize,
    mxfp8_e4m3_quantize_torch,
    qk_norm_nope,
    qk_norm_rope_split,
    residual_norm,
    rms_norm_to_dtype,
    validate_ergo_config,
)
from megatron.bridge.models.ergo.ergo_ops import (
    _get_flashinfer_mxfp8_quantize,
    expert_rmsnorm_scale_torch,
    expert_rmsnorm_weighted_sum_torch,
    qk_norm_rope_split_torch,
    residual_norm_torch,
)
from megatron.bridge.models.hf_pretrained.state import SafeTensorsStateSource
from megatron.bridge.peft.lora import LoRA
from megatron.bridge.recipes.ergo.gb200.ergo import ergo_peft_64gpu_gb200_bf16_config


# ---------------------------------------------------------------------------
# Helpers: synthetic 5-layer Ergo checkpoint & single-GPU Megatron init
# ---------------------------------------------------------------------------


def _make_tiny_ergo_hf_config() -> ErgoHFConfig:
    return ErgoHFConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=64,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=2048,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-12,
        global_attention_every_n_layers=4,
        local_attention_window=512,
        num_experts=16,
        num_experts_per_tok=4,
        num_dense_blocks=1,
        first_dense_intermediate_size=256,
        moe_intermediate_size=64,
        shared_intermediate_size=128,
        moe_routed_scaling_factor=2.8284271247461903,
        moe_routing_method="sigmoid_topk",
        moe_load_balance_strategy="deepseek",
        moe_expert_output_rms_norm=True,
        tie_word_embeddings=False,
        architectures=["ErgoForCausalLM"],
        torch_dtype="bfloat16",
    )


def _create_synthetic_ergo_ckpt(ckpt_dir: Path, cfg: ErgoHFConfig, slab_size: int = 8) -> dict[str, torch.Tensor]:
    """Create a multi-shard synthetic 5L Ergo checkpoint with ``ergo_export_manifest.json``."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device="cpu").manual_seed(2026)

    def _bf16(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    def _fp32(*shape: int, scale: float = 0.25, shift: float = 1.0) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale + shift).to(torch.float32)

    H = cfg.hidden_size
    V = cfg.vocab_size
    QKV = (cfg.num_attention_heads + 2 * cfg.num_key_value_heads) * cfg.head_dim
    E = cfg.num_experts
    I_dense = cfg.first_dense_intermediate_size
    I_moe = cfg.moe_intermediate_size
    I_sh = cfg.shared_intermediate_size

    tensors: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": _fp32(V, H, scale=0.05, shift=0.0),
        "norm.weight": _fp32(H),
        "output.weight": _bf16(V, H),
    }

    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}"
        tensors[f"{p}.attention_norm.weight"] = _fp32(H)
        tensors[f"{p}.attention.wqkv.weight"] = _bf16(QKV, H)
        tensors[f"{p}.attention.q_norm.weight"] = _fp32(cfg.head_dim)
        tensors[f"{p}.attention.k_norm.weight"] = _fp32(cfg.head_dim)
        tensors[f"{p}.attention.wo.weight"] = _bf16(H, H)
        tensors[f"{p}.post_attention_norm.weight"] = _fp32(H)
        tensors[f"{p}.post_attention_residual.scale"] = _fp32(H, scale=0.5, shift=0.0)
        tensors[f"{p}.ffn_norm.weight"] = _fp32(H)
        tensors[f"{p}.post_ffn_norm.weight"] = _fp32(H)
        tensors[f"{p}.post_ffn_residual.scale"] = _fp32(H, scale=0.5, shift=0.0)

        if not cfg.is_moe_layer(i):
            tensors[f"{p}.feed_forward.up.weight"] = _bf16(I_dense, H)
            tensors[f"{p}.feed_forward.down.weight"] = _bf16(H, I_dense)
        else:
            tensors[f"{p}.feed_forward.gate_kernel"] = _bf16(H, E)
            tensors[f"{p}.feed_forward.router_bias"] = _fp32(E, scale=0.1, shift=0.0)
            # Deliberately asymmetric square matrices so missing transpose is guaranteed to fail!
            sh_up = _bf16(H, I_sh)
            sh_up[0, 1] = torch.tensor(0.75, dtype=torch.bfloat16)
            sh_up[1, 0] = torch.tensor(-0.25, dtype=torch.bfloat16)
            sh_dn = _bf16(I_sh, H)
            sh_dn[0, 1] = torch.tensor(-0.5, dtype=torch.bfloat16)
            sh_dn[1, 0] = torch.tensor(0.375, dtype=torch.bfloat16)
            tensors[f"{p}.feed_forward.shared_up_proj"] = sh_up
            tensors[f"{p}.feed_forward.shared_down_proj"] = sh_dn
            tensors[f"{p}.feed_forward.shared_expert_output_norm.scale"] = _fp32(H)
            tensors[f"{p}.feed_forward.expert_output_norm.scale"] = _fp32(E, H)
            for s in range(0, E, slab_size):
                tensors[f"{p}.feed_forward.up_proj[{s}:{s + slab_size}]"] = _bf16(slab_size, H, I_moe)
                tensors[f"{p}.feed_forward.down_proj[{s}:{s + slab_size}]"] = _bf16(slab_size, I_moe, H)

    cfg.save_pretrained(ckpt_dir)

    # Save one tensor per shard matching real Ergo export format + ergo_export_manifest.json
    shards_meta = []
    total = len(tensors)
    for idx, (name, tensor) in enumerate(tensors.items(), start=1):
        fname = f"model-{idx:05d}-of-{total:05d}.safetensors"
        save_file({name: tensor.contiguous()}, ckpt_dir / fname)
        shards_meta.append(
            {
                "shard": fname,
                "tensor": name,
                "dtype": "F32" if tensor.dtype == torch.float32 else "BF16",
                "shape": list(tensor.shape),
            }
        )

    manifest = {
        "format": "ergo_safetensors",
        "format_version": 1,
        "source_layers": list(range(cfg.num_hidden_layers)),
        "shards": shards_meta,
    }
    (ckpt_dir / "ergo_export_manifest.json").write_text(json.dumps(manifest, indent=2))
    return tensors


@pytest.fixture(scope="module")
def single_rank_megatron():
    """Initialize 1-rank torch.distributed + Megatron model parallel state on CUDA."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for Megatron GPTModel build & Triton tests")

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29561")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("LOCAL_RANK", "0")

    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", rank=0, world_size=1)
    torch.cuda.set_device(0)
    if not parallel_state.model_parallel_is_initialized():
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
        )
    model_parallel_cuda_manual_seed(1234)
    yield ProcessGroupCollection.use_mpu_process_groups()


def _assert_vjp_close(name: str, grad_triton: torch.Tensor, grad_ref: torch.Tensor) -> None:
    gt = grad_triton.float().reshape(-1)
    gr = grad_ref.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(gt.unsqueeze(0), gr.unsqueeze(0)).item()
    norm_t = gt.norm().item()
    norm_r = gr.norm().item()
    norm_ratio = norm_t / max(norm_r, 1e-12)
    rel_l2 = (gt - gr).norm().item() / max(norm_r, 1e-6)
    max_abs = (gt - gr).abs().max().item()
    assert cos >= 0.999, f"{name}: cosine={cos:.6f} < 0.999"
    assert 0.99 <= norm_ratio <= 1.01, f"{name}: norm_ratio={norm_ratio:.6f} outside [0.99, 1.01]"
    assert rel_l2 <= 1.0e-2, f"{name}: rel_l2={rel_l2:.6f} > 1e-2"
    assert max_abs <= 3.2e-2, f"{name}: max_abs={max_abs:.6f} > 3.2e-2"


# ---------------------------------------------------------------------------
# 1. CPU Tests: Config, Manifest, Validation, Recipe
# ---------------------------------------------------------------------------


def test_ergo_config_bidirectional_and_serialization(tmp_path: Path):
    cfg = _make_tiny_ergo_hf_config()
    _create_synthetic_ergo_ckpt(tmp_path, cfg, slab_size=8)

    # SafeTensorsStateSource reads ergo_export_manifest.json when model.safetensors.index.json is absent
    assert not (tmp_path / "model.safetensors.index.json").exists()
    SafeTensorsStateSource._cached_get_key_to_filename_map.cache_clear()
    key_map = SafeTensorsStateSource._cached_get_key_to_filename_map(tmp_path)
    assert key_map is not None
    assert "tok_embeddings.weight" in key_map
    assert "layers.1.feed_forward.up_proj[0:8]" in key_map
    assert "layers.4.feed_forward.down_proj[8:16]" in key_map

    bridge = AutoBridge.from_hf_pretrained(str(tmp_path))
    model_cfg = bridge.get_model_config()
    assert isinstance(model_cfg, ErgoModelConfig)
    assert model_cfg.num_layers == 5
    assert model_cfg.window_size == (511, 0)
    assert model_cfg.window_attn_skip_freq == [1, 1, 1, 0, 1]
    assert model_cfg.no_rope_freq == [0, 0, 0, 1, 0]
    assert model_cfg.moe_layer_freq == [0, 1, 1, 1, 1]
    assert model_cfg.ffn_hidden_size == 256
    assert model_cfg.moe_ffn_hidden_size == 64
    assert model_cfg.moe_shared_expert_intermediate_size == 128
    assert model_cfg.gated_linear_unit is False
    assert model_cfg.layernorm_epsilon == 1e-12

    # Config serialization round-trip
    as_dict = model_cfg.as_dict()
    restored = ErgoModelConfig.from_dict(as_dict)
    assert restored.num_layers == model_cfg.num_layers
    assert tuple(restored.window_size) == (511, 0)
    assert restored.moe_layer_freq == [0, 1, 1, 1, 1]

    # Inverse megatron_to_hf_config round-trip
    exported_hf = ErgoBridge.megatron_to_hf_config(model_cfg)
    assert exported_hf["model_type"] == "ergo"
    assert exported_hf["architectures"] == ["ErgoForCausalLM"]
    assert exported_hf["num_hidden_layers"] == 5
    assert exported_hf["local_attention_window"] == 512
    assert exported_hf["global_attention_every_n_layers"] == 4
    assert exported_hf["first_dense_intermediate_size"] == 256
    assert exported_hf["moe_intermediate_size"] == 64
    assert exported_hf["shared_intermediate_size"] == 128
    assert exported_hf["num_experts"] == 16
    assert exported_hf["num_experts_per_tok"] == 4

    # Legacy provider compatibility
    provider = bridge.to_megatron_provider(load_weights=False)
    assert isinstance(provider, ErgoModelProvider)
    assert provider.window_size == (511, 0)


def test_ergo_config_validation_guards():
    with pytest.raises(ValueError, match="gated_linear_unit"):
        validate_ergo_config(
            ErgoTransformerConfig(
                num_layers=2, hidden_size=64, num_attention_heads=2, gated_linear_unit=True
            )
        )
    with pytest.raises(ValueError, match="moe_shared_expert_overlap"):
        validate_ergo_config(
            ErgoTransformerConfig(
                num_layers=2, hidden_size=64, num_attention_heads=2, gated_linear_unit=False, moe_shared_expert_overlap=True
            )
        )


def test_ergo_gb200_peft_recipe(tmp_path: Path):
    cfg = _make_tiny_ergo_hf_config()
    _create_synthetic_ergo_ckpt(tmp_path, cfg, slab_size=8)
    recipe = ergo_peft_64gpu_gb200_bf16_config(str(tmp_path))
    assert recipe.model.tensor_model_parallel_size == 4
    assert recipe.model.expert_model_parallel_size == 64
    assert recipe.model.expert_tensor_parallel_size == 1
    assert recipe.model.ergo_static_mxfp8_expert_dq is True
    assert isinstance(recipe.peft, LoRA)
    assert recipe.peft.dim == 32
    assert recipe.peft.alpha == 64
    assert recipe.peft.dropout == 0.0
    assert recipe.peft.experts_shared_outer_loras is True
    assert recipe.env_vars["WANDB_MODE"] == "disabled"
    assert recipe.env_vars["NCCL_NVLS_ENABLE"] == "0"
    assert recipe.env_vars["NCCL_CUMEM_ENABLE"] == "1"
    assert recipe.env_vars["NCCL_MNNVL_ENABLE"] == "1"


# ---------------------------------------------------------------------------
# 2. GPU Tests: Triton Forward + Custom Backward VJP & SM100 MXFP8 Parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton/SM100 tests")
def test_mxfp8_e4m3_quantize_dequantize_sm100_bitwise_parity():
    torch.manual_seed(7)
    x = (torch.randn(128, 256, device="cuda", dtype=torch.float32) * 3.5).to(torch.bfloat16)
    dq_fast = mxfp8_e4m3_quantize_dequantize(x)
    x_q, x_s = mxfp8_e4m3_quantize_torch(x)
    dq_ref = dequant_mxfp8_to_bf16(x_q, x_s)

    assert dq_fast.dtype == torch.bfloat16
    assert dq_fast.shape == x.shape
    # On SM100 with FlashInfer CuTe-DSL, verify exact bitwise equality with IEEE-754 torch reference
    assert torch.equal(dq_fast, dq_ref), (
        f"MXFP8 DQ mismatch (flashinfer={_get_flashinfer_mxfp8_quantize() is not None}): "
        f"max_abs={(dq_fast.float() - dq_ref.float()).abs().max().item()}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton ops tests")
def test_triton_qk_norm_rope_and_nope_fwd_bwd_vjp():
    torch.manual_seed(11)
    S, B, Hq, Hkv, D = 19, 3, 8, 2, 128
    eps = 1e-12
    q_base = (torch.randn(S, B, Hq, D, device="cuda", dtype=torch.float32) * 0.8).to(torch.bfloat16)
    k_base = (torch.randn(S, B, Hkv, D, device="cuda", dtype=torch.float32) * 0.8).to(torch.bfloat16)
    qw_base = torch.randn(D, device="cuda", dtype=torch.float32) * 0.3 + 1.0
    kw_base = torch.randn(D, device="cuda", dtype=torch.float32) * 0.3 + 1.0
    pos = torch.arange(S, device="cuda", dtype=torch.int64).unsqueeze(1).expand(S, B).reshape(-1)
    cos_sin = build_ergo_cos_sin_cache(64, D, rope_theta=1_000_000.0, device="cuda")

    dq_out = torch.randn_like(q_base)
    dk_out = torch.randn_like(k_base)

    # Triton path
    q1 = q_base.clone().requires_grad_(True)
    k1 = k_base.clone().requires_grad_(True)
    qw1 = qw_base.clone().requires_grad_(True)
    kw1 = kw_base.clone().requires_grad_(True)
    qo_t, ko_t = qk_norm_rope_split(q1, k1, pos, qw1, kw1, eps, cos_sin, use_torch_ref=False)
    torch.autograd.backward((qo_t, ko_t), (dq_out, dk_out))

    # Torch FP32 autograd reference path
    q2 = q_base.clone().requires_grad_(True)
    k2 = k_base.clone().requires_grad_(True)
    qw2 = qw_base.clone().requires_grad_(True)
    kw2 = kw_base.clone().requires_grad_(True)
    qo_r, ko_r = qk_norm_rope_split_torch(q2, k2, pos, qw2, kw2, eps, cos_sin)
    torch.autograd.backward((qo_r, ko_r), (dq_out, dk_out))

    assert (qo_t.float() - qo_r.float()).abs().max().item() <= 1.6e-2
    assert (ko_t.float() - ko_r.float()).abs().max().item() <= 1.6e-2
    _assert_vjp_close("qk_norm_rope.dq", q1.grad, q2.grad)
    _assert_vjp_close("qk_norm_rope.dk", k1.grad, k2.grad)
    _assert_vjp_close("qk_norm_rope.dqw", qw1.grad, qw2.grad)
    _assert_vjp_close("qk_norm_rope.dkw", kw1.grad, kw2.grad)

    # NoPE path (rms_norm_to_dtype)
    q3 = q_base.clone().requires_grad_(True)
    k3 = k_base.clone().requires_grad_(True)
    qw3 = qw_base.clone().requires_grad_(True)
    kw3 = kw_base.clone().requires_grad_(True)
    qo_nt, ko_nt = qk_norm_nope(q3, k3, qw3, kw3, eps, use_torch_ref=False)
    torch.autograd.backward((qo_nt, ko_nt), (dq_out, dk_out))

    q4 = q_base.clone().requires_grad_(True)
    k4 = k_base.clone().requires_grad_(True)
    qw4 = qw_base.clone().requires_grad_(True)
    kw4 = kw_base.clone().requires_grad_(True)
    qo_nr, ko_nr = qk_norm_nope(q4, k4, qw4, kw4, eps, use_torch_ref=True)
    torch.autograd.backward((qo_nr, ko_nr), (dq_out, dk_out))

    assert (qo_nt.float() - qo_nr.float()).abs().max().item() <= 1.6e-2
    _assert_vjp_close("qk_norm_nope.dq", q3.grad, q4.grad)
    _assert_vjp_close("qk_norm_nope.dqw", qw3.grad, qw4.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton ops tests")
def test_triton_expert_rmsnorm_scale_and_weighted_sum_fwd_bwd_vjp():
    torch.manual_seed(23)
    E, H = 8, 256
    tpe = [3, 0, 5, 2, 4, 1, 6, 3]
    total_rows = sum(tpe)
    eps = 1e-12

    rows_base = (torch.randn(total_rows, H, device="cuda", dtype=torch.float32) * 0.7).to(torch.bfloat16)
    scales_base = torch.randn(E, H, device="cuda", dtype=torch.float32) * 0.2 + 1.0
    probs_base = torch.rand(total_rows, device="cuda", dtype=torch.float32) * 2.5 + 0.1
    dout = torch.randn(total_rows, H, device="cuda", dtype=torch.float32)

    r1 = rows_base.clone().requires_grad_(True)
    s1 = scales_base.clone().requires_grad_(True)
    p1 = probs_base.clone().requires_grad_(True)
    y_t = expert_rmsnorm_scale(r1, tpe, s1, p1, eps, out_dtype=torch.float32, use_torch_ref=False)
    y_t.backward(dout)

    r2 = rows_base.clone().requires_grad_(True)
    s2 = scales_base.clone().requires_grad_(True)
    p2 = probs_base.clone().requires_grad_(True)
    y_r = expert_rmsnorm_scale_torch(r2, tpe, s2, p2, eps, out_dtype=torch.float32)
    y_r.backward(dout)

    assert (y_t - y_r).abs().max().item() <= 3.2e-2
    _assert_vjp_close("expert_rmsnorm_scale.drows", r1.grad, r2.grad)
    _assert_vjp_close("expert_rmsnorm_scale.dscales", s1.grad, s2.grad)
    _assert_vjp_close("expert_rmsnorm_scale.dprobs", p1.grad, p2.grad)

    # Route-major expert_rmsnorm_weighted_sum
    num_tokens, top_k = 6, 4
    perm_idx = torch.arange(num_tokens * top_k, device="cuda", dtype=torch.int32).view(num_tokens, top_k)
    topk_ids = torch.randint(0, E, (num_tokens, top_k), device="cuda", dtype=torch.int32)
    weights_base = torch.rand(num_tokens, top_k, device="cuda", dtype=torch.float32) * 2.0 + 0.1
    dout_ws = torch.randn(num_tokens, H, device="cuda", dtype=torch.bfloat16)

    r3 = rows_base.clone().requires_grad_(True)
    s3 = scales_base.clone().requires_grad_(True)
    w3 = weights_base.clone().requires_grad_(True)
    out_t = expert_rmsnorm_weighted_sum(r3, perm_idx, topk_ids, None, w3, s3, eps, use_torch_ref=False)
    out_t.backward(dout_ws)

    r4 = rows_base.clone().requires_grad_(True)
    s4 = scales_base.clone().requires_grad_(True)
    w4 = weights_base.clone().requires_grad_(True)
    out_r = expert_rmsnorm_weighted_sum_torch(r4, perm_idx, topk_ids, None, w4, s4, eps)
    out_r.backward(dout_ws)

    assert (out_t.float() - out_r.float()).abs().max().item() <= 3.2e-2
    _assert_vjp_close("expert_rmsnorm_weighted_sum.drows", r3.grad, r4.grad)
    _assert_vjp_close("expert_rmsnorm_weighted_sum.dscales", s3.grad, s4.grad)
    _assert_vjp_close("expert_rmsnorm_weighted_sum.dweights", w3.grad, w4.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton ops tests")
@pytest.mark.parametrize("with_shared", [False, True])
def test_triton_residual_norm_fwd_bwd_vjp(with_shared: bool):
    torch.manual_seed(31 + int(with_shared))
    T, H = 24, 256
    eps = 1e-12

    branch_base = (torch.randn(T, H, device="cuda", dtype=torch.float32) * 0.7).to(torch.bfloat16)
    res_base = torch.randn(T, H, device="cuda", dtype=torch.float32) * 0.9
    post_w_base = torch.randn(H, device="cuda", dtype=torch.float32) * 0.25 + 1.0
    # Cover negative, small positive, >1.0, and >=20.0 regimes of residual_scale_param
    scale_base = torch.linspace(-4.0, 22.0, H, device="cuda", dtype=torch.float32)
    next_w_base = torch.randn(H, device="cuda", dtype=torch.float32) * 0.25 + 1.0
    shared_base = (torch.randn(T, H, device="cuda", dtype=torch.float32) * 0.6).to(torch.bfloat16) if with_shared else None
    sh_scale_base = (torch.randn(H, device="cuda", dtype=torch.float32) * 0.2 + 1.0) if with_shared else None

    dres_out = torch.randn(T, H, device="cuda", dtype=torch.float32)
    dnext_in = torch.randn(T, H, device="cuda", dtype=torch.bfloat16)

    b1 = branch_base.clone().requires_grad_(True)
    r1 = res_base.clone().requires_grad_(True)
    pw1 = post_w_base.clone().requires_grad_(True)
    sc1 = scale_base.clone().requires_grad_(True)
    nw1 = next_w_base.clone().requires_grad_(True)
    sh1 = shared_base.clone().requires_grad_(True) if with_shared else None
    shs1 = sh_scale_base.clone().requires_grad_(True) if with_shared else None
    ro_t, ni_t = residual_norm(b1, r1, pw1, sc1, nw1, eps, shared=sh1, shared_scale=shs1, use_torch_ref=False)
    torch.autograd.backward((ro_t, ni_t), (dres_out, dnext_in))

    b2 = branch_base.clone().requires_grad_(True)
    r2 = res_base.clone().requires_grad_(True)
    pw2 = post_w_base.clone().requires_grad_(True)
    sc2 = scale_base.clone().requires_grad_(True)
    nw2 = next_w_base.clone().requires_grad_(True)
    sh2 = shared_base.clone().requires_grad_(True) if with_shared else None
    shs2 = sh_scale_base.clone().requires_grad_(True) if with_shared else None
    ro_r, ni_r = residual_norm_torch(b2, r2, pw2, sc2, nw2, eps, shared=sh2, shared_scale=shs2)
    torch.autograd.backward((ro_r, ni_r), (dres_out, dnext_in))

    assert (ro_t - ro_r).abs().max().item() <= 1.6e-2
    assert (ni_t.float() - ni_r.float()).abs().max().item() <= 1.6e-2
    _assert_vjp_close("residual_norm.dbranch", b1.grad, b2.grad)
    _assert_vjp_close("residual_norm.dres_in", r1.grad, r2.grad)
    _assert_vjp_close("residual_norm.dpost_w", pw1.grad, pw2.grad)
    _assert_vjp_close("residual_norm.dscale", sc1.grad, sc2.grad)
    _assert_vjp_close("residual_norm.dnext_w", nw1.grad, nw2.grad)
    if with_shared:
        _assert_vjp_close("residual_norm.dshared", sh1.grad, sh2.grad)
        _assert_vjp_close("residual_norm.dshared_scale", shs1.grad, shs2.grad)


# ---------------------------------------------------------------------------
# 3. GPU Tests: 5L Bitwise Round-Trip, FP32 Preservation, Static MXFP8 DQ
# ---------------------------------------------------------------------------


def test_ergo_5l_bitwise_roundtrip_fp32_preservation_and_mxfp8_dq(tmp_path: Path, single_rank_megatron):
    ckpt_dir = tmp_path / "ergo_5l_src"
    export_dir = tmp_path / "ergo_5l_dst"
    cfg = _make_tiny_ergo_hf_config()
    orig_tensors = _create_synthetic_ergo_ckpt(ckpt_dir, cfg, slab_size=8)

    SafeTensorsStateSource._cached_get_key_to_filename_map.cache_clear()
    bridge = AutoBridge.from_hf_pretrained(str(ckpt_dir))
    model_cfg = bridge.get_model_config()
    model_cfg.bf16 = True
    model_cfg.params_dtype = torch.bfloat16
    model_cfg.ergo_static_mxfp8_expert_dq = False
    model_cfg.finalize()

    # Build with ErgoModelBuilder and wrap with Float16Module (BF16) to prove keep_in_fp32 survives!
    raw_model = ErgoModelBuilder(model_cfg).build_model(single_rank_megatron)
    wrapped = Float16Module(raw_model.config, raw_model)
    bridge.load_hf_weights([wrapped], str(ckpt_dir))

    # 1) Verify every special FP32 parameter kept torch.float32 dtype under Float16Module
    fp32_checked = 0
    for name, param in raw_model.named_parameters():
        must_be_fp32 = (
            name == "embedding.word_embeddings.weight"
            or name == "decoder.final_layernorm.weight"
            or name.endswith(
                (
                    ".input_layernorm.weight",
                    ".q_layernorm.weight",
                    ".k_layernorm.weight",
                    ".post_attention_norm.weight",
                    ".post_attention_residual.scale",
                    ".pre_mlp_layernorm.weight",
                    ".post_ffn_norm.weight",
                    ".post_ffn_residual.scale",
                    ".router.weight",
                    ".router.expert_bias",
                    ".shared_expert_output_norm_scale",
                    ".expert_output_norm_scale",
                )
            )
        )
        if must_be_fp32:
            assert param.dtype == torch.float32, f"Expected FP32 for {name}, got {param.dtype}"
            fp32_checked += 1
    # 2 global FP32 params (tok_embeddings + final_layernorm; output_layer is BF16) +
    # 5 layers * 8 per-layer FP32 params + 4 MoE layers * 4 per-MoE FP32 params = 58
    assert fp32_checked == 2 + 5 * 8 + 4 * 4
    assert raw_model.output_layer.weight.dtype == torch.bfloat16

    # 2) Verify square shared_up_proj and shared_down_proj were actually transposed on load!
    layer1_shared = raw_model.decoder.layers[1].mlp.shared_experts
    assert torch.equal(
        layer1_shared.linear_fc1.weight.detach().cpu(),
        orig_tensors["layers.1.feed_forward.shared_up_proj"].t().contiguous(),
    )
    assert torch.equal(
        layer1_shared.linear_fc2.weight.detach().cpu(),
        orig_tensors["layers.1.feed_forward.shared_down_proj"].t().contiguous(),
    )

    # 3) Export back to HF format preserving FP32 dtypes (weight_dtype=None) and verify 100% bitwise match
    exported_dict: dict[str, torch.Tensor] = {}
    for hf_weight in bridge.export_hf_weights([wrapped], cpu=True, show_progress=False, weight_dtype=None):
        exported_dict[hf_weight.param_name] = hf_weight.weight

    assert set(exported_dict.keys()) == set(orig_tensors.keys()), (
        f"Key mismatch: missing={set(orig_tensors) - set(exported_dict)}, "
        f"extra={set(exported_dict) - set(orig_tensors)}"
    )
    for key, orig in orig_tensors.items():
        got = exported_dict[key]
        assert got.dtype == orig.dtype, f"{key}: dtype {got.dtype} != {orig.dtype}"
        assert got.shape == orig.shape, f"{key}: shape {got.shape} != {orig.shape}"
        assert torch.equal(got, orig), f"{key}: bitwise round-trip mismatch!"

    # 4) Verify save_generator writes reloadable ergo_export_manifest.json + shards
    saved_files = bridge.hf_pretrained.state.source.save_generator(
        exported_dict.items(), export_dir, strict=True
    )
    assert "ergo_export_manifest.json" in saved_files
    assert (export_dir / "ergo_export_manifest.json").exists()
    SafeTensorsStateSource._cached_get_key_to_filename_map.cache_clear()
    reloaded_map = SafeTensorsStateSource._cached_get_key_to_filename_map(export_dir)
    assert reloaded_map is not None and set(reloaded_map.keys()) == set(orig_tensors.keys())
    reloaded_slab = load_file(export_dir / reloaded_map["layers.1.feed_forward.up_proj[0:8]"])[
        "layers.1.feed_forward.up_proj[0:8]"
    ]
    assert torch.equal(reloaded_slab, orig_tensors["layers.1.feed_forward.up_proj[0:8]"])

    # 5) Load-time static SM100 MXFP8 DQ on routed experts
    model_cfg_dq = bridge.get_model_config()
    model_cfg_dq.bf16 = True
    model_cfg_dq.params_dtype = torch.bfloat16
    model_cfg_dq.ergo_static_mxfp8_expert_dq = True
    model_cfg_dq.finalize()
    raw_model_dq = ErgoModelBuilder(model_cfg_dq).build_model(single_rank_megatron)
    wrapped_dq = Float16Module(raw_model_dq.config, raw_model_dq)
    bridge.load_hf_weights([wrapped_dq], str(ckpt_dir))

    # Routed expert 0 of layer 1 must equal mxfp8_e4m3_quantize_dequantize(slab[0].t()) bitwise
    expected_e0 = mxfp8_e4m3_quantize_dequantize(
        orig_tensors["layers.1.feed_forward.up_proj[0:8]"][0].t().contiguous().cuda()
    ).cpu()
    actual_e0 = raw_model_dq.decoder.layers[1].mlp.experts.linear_fc1.weight0.detach().cpu()
    assert torch.equal(actual_e0, expected_e0), "Static MXFP8 DQ expert weight mismatch!"
    # Non-expert weights (e.g., dense L0 up) must remain untouched bitwise
    assert torch.equal(
        raw_model_dq.decoder.layers[0].mlp.linear_fc1.weight.detach().cpu(),
        orig_tensors["layers.0.feed_forward.up.weight"],
    )


# ---------------------------------------------------------------------------
# 4. GPU Tests: 5L Forward+Backward with Shared-Outer LoRA + R3 + Adapter Export
# ---------------------------------------------------------------------------


def test_ergo_5l_lora_forward_backward_r3_and_adapter_streaming(tmp_path: Path, single_rank_megatron):
    ckpt_dir = tmp_path / "ergo_5l_lora"
    cfg = _make_tiny_ergo_hf_config()
    _create_synthetic_ergo_ckpt(ckpt_dir, cfg, slab_size=8)

    SafeTensorsStateSource._cached_get_key_to_filename_map.cache_clear()
    bridge = AutoBridge.from_hf_pretrained(str(ckpt_dir))
    model_cfg = bridge.get_model_config()
    model_cfg.bf16 = True
    model_cfg.params_dtype = torch.bfloat16
    model_cfg.finalize()

    raw_model = ErgoModelBuilder(model_cfg).build_model(single_rank_megatron)
    wrapped = Float16Module(raw_model.config, raw_model)
    bridge.load_hf_weights([wrapped], str(ckpt_dir))

    lora_rank = 8
    lora = LoRA(
        dim=lora_rank,
        alpha=16,
        dropout=0.0,
        target_modules=["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"],
        experts_shared_outer_loras=True,
    )
    wrapped = lora(wrapped, training=True)

    # Initialize LoRA-B non-zero so LoRA-A also receives non-zero gradients
    with torch.no_grad():
        for name, param in wrapped.named_parameters():
            if ".adapter." in name and "linear_out" in name:
                param.normal_(mean=0.0, std=0.02)

    B, S = 2, 16
    input_ids = torch.randint(0, cfg.vocab_size, (B, S), device="cuda", dtype=torch.long)
    position_ids = torch.arange(S, device="cuda", dtype=torch.long).unsqueeze(0).expand(B, S)
    attention_mask = torch.triu(torch.ones((1, 1, S, S), device="cuda", dtype=torch.bool), diagonal=1)

    # Construct R3 routing replay tensor [T = S*B, num_layers=5, top_k=4] (L0=0, L1..4 distinct IDs)
    T = S * B
    r3_ids = torch.zeros((T, cfg.num_hidden_layers, cfg.num_experts_per_tok), device="cuda", dtype=torch.int64)
    for lid in range(1, cfg.num_hidden_layers):
        for t in range(T):
            base_e = (t + lid * 3) % cfg.num_experts
            r3_ids[t, lid] = torch.tensor([(base_e + k) % cfg.num_experts for k in range(cfg.num_experts_per_tok)])

    # Verify R3 replay enforces exact routing_map on ErgoTopKRouter
    recorded_maps: dict[int, torch.Tensor] = {}

    def _make_hook(layer_id: int):
        def _hook(_mod, _inp, output):
            _probs, rmap = output
            recorded_maps[layer_id] = rmap.detach().clone()

        return _hook

    hooks = []
    for lid in range(1, cfg.num_hidden_layers):
        hooks.append(raw_model.decoder.layers[lid].mlp.router.register_forward_hook(_make_hook(lid)))

    try:
        with ergo_r3_routing_replay_context(r3_ids):
            logits = wrapped(input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask)
            assert logits.dtype == torch.float32
            assert logits.shape == (B, S, cfg.vocab_size)
            assert torch.isfinite(logits).all()
            loss = logits.pow(2).mean()
            loss.backward()
    finally:
        for h in hooks:
            h.remove()

    # Verify R3 routing matched r3_ids bitwise on every MoE layer
    for lid in range(1, cfg.num_hidden_layers):
        expected_map = torch.zeros((T, cfg.num_experts), device="cuda", dtype=torch.bool)
        expected_map.scatter_(1, r3_ids[:, lid, :], True)
        assert torch.equal(recorded_maps[lid], expected_map), f"R3 replay mismatch at layer {lid}"

    # Verify frozen base weights have no grad and ALL 5 LoRA families received finite non-zero grads
    family_grad_hits = {
        "wqkv": 0,
        "wo": 0,
        "l0_dense": 0,
        "shared": 0,
        "routed": 0,
    }
    for name, param in wrapped.named_parameters():
        if ".adapter." not in name:
            assert not param.requires_grad and param.grad is None, f"Base param {name} should be frozen!"
            continue
        assert param.requires_grad
        assert param.grad is not None, f"LoRA param {name} got None grad!"
        assert torch.isfinite(param.grad).all(), f"Non-finite grad in {name}"
        if param.grad.abs().max().item() > 0:
            if ".self_attention.linear_qkv." in name:
                family_grad_hits["wqkv"] += 1
            elif ".self_attention.linear_proj." in name:
                family_grad_hits["wo"] += 1
            elif ".layers.0.mlp.linear_fc" in name:
                family_grad_hits["l0_dense"] += 1
            elif ".mlp.shared_experts." in name:
                family_grad_hits["shared"] += 1
            elif ".mlp.experts." in name:
                family_grad_hits["routed"] += 1

    for family, count in family_grad_hits.items():
        assert count > 0, f"Expected non-zero LoRA grads for family {family}, got 0!"

    # Test single-switch emulation flags forward+backward remain finite
    raw_model.config.ergo_emulate_mxfp8_expert_act = True
    raw_model.config.ergo_emulate_fp8_global_kv = True
    wrapped.zero_grad(set_to_none=True)
    logits_emul = wrapped(input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask)
    assert torch.isfinite(logits_emul).all()
    logits_emul.pow(2).mean().backward()

    # Verify stream_adapter_weights_megatron_to_hf with stack_3d_moe=True (vLLM shared-outer 3D wire format)
    streamed_3d = {
        w.param_name: w.weight
        for w in bridge.export_adapter_weights(
            [wrapped], cpu=True, show_progress=False, expand_shared_outer=False, stack_3d_moe=True
        )
    }

    # Check exact QKV lora_B de-interleaving vs Megatron's raw linear_out.weight
    raw_qkv_b = raw_model.decoder.layers[0].self_attention.linear_qkv.adapter.linear_out.weight.detach().cpu()
    q_b, k_b, v_b = split_qkv_weights(raw_model.config, raw_qkv_b, feature_dim=lora_rank)
    expected_qkv_b = torch.cat((q_b, k_b, v_b), dim=0)
    assert "model.layers.0.attention.wqkv.lora_B.weight" in streamed_3d
    assert torch.equal(streamed_3d["model.layers.0.attention.wqkv.lora_B.weight"], expected_qkv_b)
    assert streamed_3d["model.layers.0.attention.wqkv.lora_A.weight"].shape == (lora_rank, cfg.hidden_size)

    # Check all other families & shared-outer 3D routed expert shapes
    assert streamed_3d["model.layers.0.attention.wo.lora_B.weight"].shape == (cfg.hidden_size, lora_rank)
    assert streamed_3d["model.layers.0.feed_forward.up.lora_B.weight"].shape == (
        cfg.first_dense_intermediate_size,
        lora_rank,
    )
    assert streamed_3d["model.layers.0.feed_forward.down.lora_B.weight"].shape == (cfg.hidden_size, lora_rank)
    assert streamed_3d["model.layers.1.feed_forward.shared_up_proj.lora_B.weight"].shape == (
        cfg.shared_intermediate_size,
        lora_rank,
    )
    assert streamed_3d["model.layers.1.feed_forward.shared_down_proj.lora_B.weight"].shape == (
        cfg.hidden_size,
        lora_rank,
    )
    for lid in range(1, cfg.num_hidden_layers):
        assert streamed_3d[f"model.layers.{lid}.feed_forward.experts.w1.lora_A.weight"].shape == (
            1,
            lora_rank,
            cfg.hidden_size,
        )
        assert streamed_3d[f"model.layers.{lid}.feed_forward.experts.w1.lora_B.weight"].shape == (
            cfg.num_experts,
            cfg.moe_intermediate_size,
            lora_rank,
        )
        assert streamed_3d[f"model.layers.{lid}.feed_forward.experts.w2.lora_A.weight"].shape == (
            cfg.num_experts,
            lora_rank,
            cfg.moe_intermediate_size,
        )
        assert streamed_3d[f"model.layers.{lid}.feed_forward.experts.w2.lora_B.weight"].shape == (
            1,
            cfg.hidden_size,
            lora_rank,
        )

    # Ensure zero slab-bracket artifacts appear in any streamed adapter key
    assert all("[" not in k for k in streamed_3d), f"Slab artifact in adapter keys: {[k for k in streamed_3d if '[' in k]}"

    # Also verify expand_shared_outer=False, stack_3d_moe=False works cleanly
    streamed_shared = {
        w.param_name: w.weight
        for w in bridge.export_adapter_weights(
            [wrapped], cpu=True, show_progress=False, expand_shared_outer=False, stack_3d_moe=False
        )
    }
    assert streamed_shared["model.layers.1.feed_forward.experts.up_proj.lora_A.weight"].shape == (
        1,
        lora_rank,
        cfg.hidden_size,
    )
    assert streamed_shared["model.layers.1.feed_forward.experts.0.up_proj.lora_B.weight"].shape == (
        cfg.moe_intermediate_size,
        lora_rank,
    )
    assert streamed_shared["model.layers.1.feed_forward.experts.down_proj.lora_B.weight"].shape == (
        1,
        cfg.hidden_size,
        lora_rank,
    )
    assert all("[" not in k for k in streamed_shared)

    # Verify R3 replay with negative invalid slots (-1) never clobbers legitimate expert 0
    router_l1 = raw_model.decoder.layers[1].mlp.router
    r3_partial = torch.full((4, cfg.num_hidden_layers, cfg.num_experts_per_tok), -1, device="cuda", dtype=torch.int64)
    r3_partial[0, 1, 0] = 0  # expert 0 plus three -1 slots -> expert 0 MUST survive!
    r3_partial[1, 1, 0] = 3
    r3_partial[2, 1, :] = torch.tensor([0, 1, 2, 3], device="cuda")
    # token 3 is masked via padding_mask -> all False / 0.0
    pad_mask = torch.tensor([False, False, False, True], device="cuda", dtype=torch.bool)
    dummy_logits = torch.randn((4, cfg.num_experts), device="cuda", dtype=torch.float32)
    with ergo_r3_routing_replay_context(r3_partial):
        probs_p, rmap_p = router_l1.routing(dummy_logits, padding_mask=pad_mask)
    assert bool(rmap_p[0, 0].item()) and int(rmap_p[0].sum().item()) == 1
    assert probs_p[0, 0].item() > 0.0
    assert bool(rmap_p[1, 3].item()) and int(rmap_p[1].sum().item()) == 1
    assert int(rmap_p[2].sum().item()) == cfg.num_experts_per_tok
    assert int(rmap_p[3].sum().item()) == 0 and probs_p[3].abs().max().item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for full-recompute R3 test")
def test_ergo_full_recompute_multi_microbatch_r3_replay(tmp_path: Path, single_rank_megatron):
    """Prove R3 replay survives recompute_granularity='full' after context exit and across
    multiple interleaved microbatches in BOTH FIFO and LIFO backward orders."""
    ckpt_dir = tmp_path / "ergo_5l_recompute_r3"
    cfg = _make_tiny_ergo_hf_config()
    _create_synthetic_ergo_ckpt(ckpt_dir, cfg, slab_size=8)

    SafeTensorsStateSource._cached_get_key_to_filename_map.cache_clear()
    bridge = AutoBridge.from_hf_pretrained(str(ckpt_dir))
    model_cfg = bridge.get_model_config()
    model_cfg.bf16 = True
    model_cfg.params_dtype = torch.bfloat16
    model_cfg.recompute_granularity = "full"
    model_cfg.recompute_method = "uniform"
    model_cfg.recompute_num_layers = 1
    model_cfg.finalize()

    raw_model = ErgoModelBuilder(model_cfg).build_model(single_rank_megatron)
    wrapped = Float16Module(raw_model.config, raw_model)
    bridge.load_hf_weights([wrapped], str(ckpt_dir))

    lora = LoRA(
        dim=8,
        alpha=16,
        dropout=0.0,
        target_modules=["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"],
        experts_shared_outer_loras=True,
    )
    wrapped = lora(wrapped, training=True)
    with torch.no_grad():
        for name, param in wrapped.named_parameters():
            if ".adapter." in name and "linear_out" in name:
                param.normal_(mean=0.0, std=0.02)

    B, S = 2, 16
    T = B * S
    ids1 = torch.randint(0, cfg.vocab_size, (B, S), device="cuda", dtype=torch.long)
    ids2 = torch.randint(0, cfg.vocab_size, (B, S), device="cuda", dtype=torch.long)
    pos = torch.arange(S, device="cuda", dtype=torch.long).unsqueeze(0).expand(B, S)
    attn_mask = torch.triu(torch.ones((1, 1, S, S), device="cuda", dtype=torch.bool), diagonal=1)

    # Deliberately construct distinct R3 schedules for MB1 vs MB2 that differ from live topk
    r3_mb1 = torch.zeros((T, cfg.num_hidden_layers, cfg.num_experts_per_tok), device="cuda", dtype=torch.int64)
    r3_mb2 = torch.zeros((T, cfg.num_hidden_layers, cfg.num_experts_per_tok), device="cuda", dtype=torch.int64)
    for lid in range(1, cfg.num_hidden_layers):
        for t in range(T):
            e1 = (t + lid * 2) % cfg.num_experts
            e2 = (t + lid * 2 + 5) % cfg.num_experts
            r3_mb1[t, lid] = torch.tensor([(e1 + k) % cfg.num_experts for k in range(cfg.num_experts_per_tok)])
            r3_mb2[t, lid] = torch.tensor([(e2 + k) % cfg.num_experts for k in range(cfg.num_experts_per_tok)])

    def _expected_map(r3_tensor: torch.Tensor, lid: int) -> torch.Tensor:
        m = torch.zeros((T, cfg.num_experts), device="cuda", dtype=torch.bool)
        m.scatter_(1, r3_tensor[:, lid, :], True)
        return m

    for bwd_order in ("fifo", "lifo"):
        wrapped.zero_grad(set_to_none=True)
        # Capture every router call (grad_enabled=False during checkpointed fwd, True during bwd recompute)
        router_log: dict[int, list[tuple[bool, torch.Tensor]]] = {lid: [] for lid in range(1, cfg.num_hidden_layers)}
        hooks = []
        for lid in range(1, cfg.num_hidden_layers):
            def _make_hook(layer_id: int):
                def _hook(_mod, _inp, output):
                    _probs, rmap = output
                    router_log[layer_id].append((torch.is_grad_enabled(), rmap.detach().clone()))
                return _hook
            hooks.append(raw_model.decoder.layers[lid].mlp.router.register_forward_hook(_make_hook(lid)))

        try:
            # Forward MB1 inside context -> exit context!
            with ergo_r3_routing_replay_context(r3_mb1):
                logits1 = wrapped(input_ids=ids1, position_ids=pos, attention_mask=attn_mask)
            # Forward MB2 inside context -> exit context!
            with ergo_r3_routing_replay_context(r3_mb2):
                logits2 = wrapped(input_ids=ids2, position_ids=pos, attention_mask=attn_mask)

            # Backward runs completely OUTSIDE ergo_r3_routing_replay_context!
            if bwd_order == "fifo":
                logits1.pow(2).mean().backward()
                logits2.pow(2).mean().backward()
            else:
                logits2.pow(2).mean().backward()
                logits1.pow(2).mean().backward()
        finally:
            for h in hooks:
                h.remove()

        for lid in range(1, cfg.num_hidden_layers):
            exp1 = _expected_map(r3_mb1, lid)
            exp2 = _expected_map(r3_mb2, lid)
            assert not torch.equal(exp1, exp2), "Test setup must use distinct MB1 vs MB2 R3 maps"
            entries = router_log[lid]
            # Expect 2 forward calls (grad_enabled=False) + 2 backward recompute calls (grad_enabled=True)
            fwd_maps = [rm for grad_on, rm in entries if not grad_on]
            bwd_maps = [rm for grad_on, rm in entries if grad_on]
            assert len(fwd_maps) == 2 and len(bwd_maps) == 2, f"L{lid} ({bwd_order}): fwd={len(fwd_maps)} bwd={len(bwd_maps)}"
            assert torch.equal(fwd_maps[0], exp1)
            assert torch.equal(fwd_maps[1], exp2)
            if bwd_order == "fifo":
                assert torch.equal(bwd_maps[0], exp1), f"L{lid} FIFO recompute MB1 diverged from R3!"
                assert torch.equal(bwd_maps[1], exp2), f"L{lid} FIFO recompute MB2 diverged from R3!"
            else:
                assert torch.equal(bwd_maps[0], exp2), f"L{lid} LIFO recompute MB2 diverged from R3!"
                assert torch.equal(bwd_maps[1], exp1), f"L{lid} LIFO recompute MB1 diverged from R3!"

        # Verify finite non-zero LoRA grads
        nonzero_lora = sum(
            1
            for n, p in wrapped.named_parameters()
            if ".adapter." in n and p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max().item() > 0
        )
        assert nonzero_lora > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for position_ids & THD test")
def test_ergo_shifted_and_left_padded_sbh_position_ids_and_thd_packed(tmp_path: Path, single_rank_megatron):
    """Prove SBH left-padded/shifted position_ids propagate through GPTModel (with and without
    full recompute) into ErgoSelfAttention RoPE, and THD PackedSeqParams works fwd+bwd."""
    from megatron.core.packed_seq_params import PackedSeqParams

    ckpt_dir = tmp_path / "ergo_5l_pos"
    cfg = _make_tiny_ergo_hf_config()
    _create_synthetic_ergo_ckpt(ckpt_dir, cfg, slab_size=8)

    SafeTensorsStateSource._cached_get_key_to_filename_map.cache_clear()
    bridge = AutoBridge.from_hf_pretrained(str(ckpt_dir))
    model_cfg = bridge.get_model_config()
    model_cfg.bf16 = True
    model_cfg.params_dtype = torch.bfloat16
    model_cfg.recompute_granularity = "full"
    model_cfg.recompute_method = "uniform"
    model_cfg.recompute_num_layers = 1
    model_cfg.finalize()

    raw_model = ErgoModelBuilder(model_cfg).build_model(single_rank_megatron)
    wrapped = Float16Module(raw_model.config, raw_model)
    bridge.load_hf_weights([wrapped], str(ckpt_dir))

    B, S = 2, 16
    torch.manual_seed(101)
    input_ids = torch.randint(0, cfg.vocab_size, (B, S), device="cuda", dtype=torch.long)
    attn_mask = torch.triu(torch.ones((1, 1, S, S), device="cuda", dtype=torch.bool), diagonal=1)

    pos_default = torch.arange(S, device="cuda", dtype=torch.long).unsqueeze(0).expand(B, S)
    # Row 0 left-padded by 4 tokens ([0,0,0,0, 0,1,2,...,11]); Row 1 shifted by +37
    pos_custom = torch.stack(
        [
            torch.cat([torch.zeros(4, device="cuda", dtype=torch.long), torch.arange(S - 4, device="cuda", dtype=torch.long)]),
            torch.arange(S, device="cuda", dtype=torch.long) + 37,
        ],
        dim=0,
    )

    # Capture L0 ErgoSelfAttention actual positions used during BOTH forward and recompute backward
    seen_pos_calls: list[tuple[bool, torch.Tensor]] = []
    attn_l0 = raw_model.decoder.layers[0].self_attention
    orig_get_qkv = attn_l0.get_query_key_value_tensors

    def _spy_get_qkv(*args, **kwargs):
        if attn_l0._current_position_ids is not None:
            seen_pos_calls.append((torch.is_grad_enabled(), attn_l0._current_position_ids.detach().clone()))
        return orig_get_qkv(*args, **kwargs)

    attn_l0.get_query_key_value_tensors = _spy_get_qkv  # type: ignore[method-assign]
    try:
        with torch.no_grad():
            logits_default = wrapped(input_ids=input_ids, position_ids=pos_default, attention_mask=attn_mask)
            logits_custom_eval = wrapped(input_ids=input_ids, position_ids=pos_custom, attention_mask=attn_mask)

        # Must differ materially because local layers L0/L1/L2/L4 rotate with pos_custom instead of arange(S)
        max_diff = (logits_custom_eval - logits_default).abs().max().item()
        assert max_diff > 1e-2, f"Expected shifted/left-padded position_ids to change logits, max_diff={max_diff}"

        # Also verify recompute backward sees the exact same pos_custom!
        seen_pos_calls.clear()
        raw_model.train()
        logits_train = wrapped(input_ids=input_ids, position_ids=pos_custom, attention_mask=attn_mask)
        logits_train.pow(2).mean().backward()
        fwd_pos = [p for grad_on, p in seen_pos_calls if not grad_on]
        bwd_pos = [p for grad_on, p in seen_pos_calls if grad_on]
        assert len(fwd_pos) == 1 and len(bwd_pos) == 1
        assert torch.equal(fwd_pos[0], pos_custom)
        assert torch.equal(bwd_pos[0], pos_custom)
    finally:
        attn_l0.get_query_key_value_tensors = orig_get_qkv  # type: ignore[method-assign]

    # Verify THD PackedSeqParams forward + backward works cleanly
    T_thd = 16
    cu = torch.tensor([0, 6, 16], device="cuda", dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=10,
        max_seqlen_kv=10,
    )
    thd_ids = torch.randint(0, cfg.vocab_size, (1, T_thd), device="cuda", dtype=torch.long)
    thd_pos = torch.cat(
        [torch.arange(6, device="cuda", dtype=torch.long), torch.arange(10, device="cuda", dtype=torch.long)]
    ).unsqueeze(0)
    wrapped.zero_grad(set_to_none=True)
    logits_thd = wrapped(input_ids=thd_ids, position_ids=thd_pos, attention_mask=None, packed_seq_params=packed)
    assert logits_thd.dtype == torch.float32 and torch.isfinite(logits_thd).all()
    logits_thd.pow(2).mean().backward()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for sharded_state_dict & scale tests")
def test_ergo_te_grouped_mlp_sharded_state_dict_tp4_ep8(tmp_path: Path, single_rank_megatron):
    """Verify ErgoTEGroupedMLP.sharded_state_dict shards expert_output_norm_scale ONLY along
    EP axis 0 (TP-replicated, zero TPxEP axis-0 collision) for TP=4, EP=8, ETP=1, EDP=2."""
    from unittest.mock import MagicMock

    ckpt_dir = tmp_path / "ergo_5l_ssd"
    cfg = _make_tiny_ergo_hf_config()
    _create_synthetic_ergo_ckpt(ckpt_dir, cfg, slab_size=8)

    SafeTensorsStateSource._cached_get_key_to_filename_map.cache_clear()
    bridge = AutoBridge.from_hf_pretrained(str(ckpt_dir))
    model_cfg = bridge.get_model_config()
    model_cfg.bf16 = True
    model_cfg.params_dtype = torch.bfloat16
    model_cfg.finalize()

    raw_model = ErgoModelBuilder(model_cfg).build_model(single_rank_megatron)
    experts = raw_model.decoder.layers[1].mlp.experts

    # Mock EP=8 (rank 5), ETP=1 (rank 0), EDP=2 (rank 1) while TP=4 is outer dense TP
    mock_ep = MagicMock()
    mock_ep.size.return_value = 8
    mock_ep.rank.return_value = 5
    mock_etp = MagicMock()
    mock_etp.size.return_value = 1
    mock_etp.rank.return_value = 0
    mock_edp = MagicMock()
    mock_edp.size.return_value = 2
    mock_edp.rank.return_value = 1

    orig_ep, orig_tp, orig_dp = experts.ep_group, experts.tp_group, getattr(experts, "dp_group", None)
    orig_super_ssd = type(experts).__mro__[1].sharded_state_dict
    experts.ep_group = mock_ep
    experts.tp_group = mock_etp
    experts.dp_group = mock_edp
    try:
        # Patch super().sharded_state_dict to isolate expert_output_norm_scale verification under mocked groups
        import megatron.bridge.models.ergo.modeling_ergo as mod_ergo

        def _fake_super_ssd(self, prefix="", sharded_offsets=(), metadata=None):
            return {}

        type(experts).__mro__[1].sharded_state_dict = _fake_super_ssd  # type: ignore[method-assign]
        try:
            # Case A: sharded_offsets=()
            sd0 = experts.sharded_state_dict(prefix="decoder.layers.1.mlp.experts.", sharded_offsets=(), metadata={})
            st0 = sd0["decoder.layers.1.mlp.experts.expert_output_norm_scale"]
            assert st0.local_shape == (cfg.num_experts, cfg.hidden_size)
            assert st0.global_shape == (8 * cfg.num_experts, cfg.hidden_size)
            assert st0.global_offset == (5 * cfg.num_experts, 0)
            assert st0.axis_fragmentations == (8, 1)
            assert st0.replica_id == (0, 0, 1)

            # Case B: PP/layer-stack prepended offset sharded_offsets=((0, 2, 5),)
            sd1 = experts.sharded_state_dict(
                prefix="decoder.layers.mlp.experts.",
                sharded_offsets=((0, 2, 5),),
                metadata={},
            )
            st1 = sd1["decoder.layers.mlp.experts.expert_output_norm_scale"]
            assert st1.local_shape == (cfg.num_experts, cfg.hidden_size)
            assert st1.global_shape == (5, 8 * cfg.num_experts, cfg.hidden_size)
            assert st1.global_offset == (2, 5 * cfg.num_experts, 0)
            assert st1.axis_fragmentations == (5, 8, 1)
            assert st1.replica_id == (0, 0, 1)
        finally:
            type(experts).__mro__[1].sharded_state_dict = orig_super_ssd  # type: ignore[method-assign]
    finally:
        experts.ep_group = orig_ep
        experts.tp_group = orig_tp
        experts.dp_group = orig_dp


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for global_attention_scale test")
def test_ergo_global_attention_scale_propagates_to_core_attention(tmp_path: Path, single_rank_megatron):
    """Verify non-None global_attention_scale propagates at construction time into
    TEDotProductAttention AND its child backends on global layers (L3) only."""
    ckpt_dir = tmp_path / "ergo_5l_scale"
    cfg = _make_tiny_ergo_hf_config()
    cfg.global_attention_scale = 0.5
    _create_synthetic_ergo_ckpt(ckpt_dir, cfg, slab_size=8)

    SafeTensorsStateSource._cached_get_key_to_filename_map.cache_clear()
    bridge = AutoBridge.from_hf_pretrained(str(ckpt_dir))
    model_cfg = bridge.get_model_config()
    model_cfg.bf16 = True
    model_cfg.params_dtype = torch.bfloat16
    model_cfg.finalize()

    raw_model = ErgoModelBuilder(model_cfg).build_model(single_rank_megatron)
    base_scale = cfg.head_dim**-0.5
    expected_global_scale = base_scale * 0.5

    local_ca = raw_model.decoder.layers[0].self_attention.core_attention
    global_ca = raw_model.decoder.layers[3].self_attention.core_attention
    checked_local = 0
    checked_global = 0
    for child_attr in ("flash_attention", "fused_attention", "unfused_attention"):
        l_child = getattr(local_ca, child_attr, None)
        if l_child is not None and hasattr(l_child, "softmax_scale"):
            assert abs(float(l_child.softmax_scale) - base_scale) < 1e-6, (
                f"Local child {child_attr}.softmax_scale={l_child.softmax_scale} != {base_scale}"
            )
            checked_local += 1
        g_child = getattr(global_ca, child_attr, None)
        if g_child is not None and hasattr(g_child, "softmax_scale"):
            assert abs(float(g_child.softmax_scale) - expected_global_scale) < 1e-6, (
                f"Global child {child_attr}.softmax_scale={g_child.softmax_scale} != {expected_global_scale}"
            )
            checked_global += 1
    assert checked_local > 0 and checked_global > 0, (
        f"Expected at least one TE DotProductAttention child backend with softmax_scale, got {checked_local}/{checked_global}"
    )
