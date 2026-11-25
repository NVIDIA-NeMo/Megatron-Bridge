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
# ruff: noqa: F401
"""Common helpers for qwen_vl performance recipes."""

from typing import Literal

from megatron.bridge.perf_recipes._common import (
    _benchmark_common,
    _perf_precision,
)
from megatron.bridge.recipes.qwen_vl.qwen3_vl import (
    qwen3_vl_30b_a3b_pretrain_mock_config,
    qwen3_vl_235b_a22b_pretrain_mock_config,
)
from megatron.bridge.recipes.qwen_vl.qwen35_vl import (
    qwen35_vl_35b_a3b_pretrain_mock_config,
    qwen35_vl_122b_a10b_pretrain_mock_config,
    qwen35_vl_397b_a17b_pretrain_mock_config,
)
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.utils.cuda_graph import (
    clear_cuda_graph_modules,
    enable_hybrid_cuda_graph_pairs,
    set_cuda_graph_modules,
)


def _use_model_vocab_null_tokenizer(cfg: ConfigContainer) -> None:
    """Use a model-sized synthetic tokenizer for Qwen-VL performance runs."""
    if cfg.model.vocab_size is None:
        raise ValueError("Qwen-VL performance recipes require a model vocabulary size.")
    cfg.tokenizer.tokenizer_type = "NullTokenizer"
    cfg.tokenizer.tokenizer_model = None
    cfg.tokenizer.vocab_size = cfg.model.vocab_size
    # The synthetic tokenizer mirrors the fixed benchmark model shape; it does
    # not define a new tokenizer-derived vocabulary for from-scratch training.
    cfg.tokenizer.use_tokenizer_vocab_size = False


def _qwen35_vl_common(cfg: ConfigContainer) -> None:
    """Apply VLM benchmark settings shared by Qwen3.5/Qwen3.6-VL.

    Must be called before ``_benchmark_common`` and after setting precision.
    """
    _use_model_vocab_null_tokenizer(cfg)
    cfg.model.bias_activation_fusion = True
    cfg.model.recompute_granularity = None
    cfg.model.recompute_method = None
    cfg.model.recompute_num_layers = None
    cfg.model.recompute_modules = []
    cfg.model.moe_router_fusion = True

    cfg.model.seq_length = 4096
    cfg.dataset.seq_length = 4096

    cfg.model.moe_router_force_load_balancing = True

    cfg.ddp.overlap_grad_reduce = False
    cfg.ddp.overlap_param_gather = False

    cfg.model.freeze_language_model = False
    cfg.model.freeze_vision_model = False


def _qwen35_vl_post(cfg: ConfigContainer) -> None:
    """VLM post-overrides that must run after ``_benchmark_common``.

    Qwen3.5/Qwen3.6-VL disable CUDA graphs for variable-length VLM inputs; this
    overrides the perf default that ``_benchmark_common`` sets. RoPE fusion keeps
    its perf default: the language model's MRoPE and the vision encoder's 2D RoPE
    run through Transformer Engine's fused kernel.
    """
    cfg.model.cuda_graph_impl = "none"
    clear_cuda_graph_modules(cfg.model)
    cfg.optimizer.overlap_param_gather = False


def _enable_partial_cuda_graphs(cfg: ConfigContainer) -> None:
    """Re-enable partial (per-layer) CUDA graphs on the language stack, with ``attn``.

    MUST be called AFTER :func:`_qwen35_vl_post`, which sets
    ``cuda_graph_impl="none"`` and clears the module list for the variable-shape
    real-data path. These benchmarks run on MOCK data with a fixed
    ``seq_length`` (4096) and ``moe_router_force_load_balancing=True``, so the
    variable-length concern that motivates disabling graphs does not apply here.

    ``attn`` is the module that matters: on 397B/64x GB300 under forced load
    balancing, adding the attention graph moved the step from 390.5 to 580.2
    TFLOP/s/GPU with GPU kernel time unchanged (+0.5%) and identical per-kernel
    instance counts -- the entire gain is per-launch CPU overhead that graph
    replay removes.

    ``set_cuda_graph_modules`` writes ``cuda_graph_modules`` and nulls
    ``cuda_graph_scope``, so the two never end up set at once (MCore asserts).
    """
    cfg.model.cuda_graph_impl = "transformer_engine"
    set_cuda_graph_modules(cfg.model, ["attn", "moe_router", "moe_preprocess"])
    # Once Megatron-Core supports it: one graph per HF block (attention or GDN, then its MoE router) instead of one
    # per Hybrid position, and graphs for the MTP layers, which per-position graphs leave eager. Bitwise identical to
    # per-position graphs with an eager MTP.
    enable_hybrid_cuda_graph_pairs(cfg.model)
    # The RNG trackers must be re-enabled here, not left to an earlier caller.
    # ``_benchmark_common`` derives them from whatever ``cuda_graph_impl`` held at
    # ITS call time (_common.py:88-92: ``cfg.rng.te_rng_tracker =
    # cfg.model.use_te_rng_tracker = graphs_active``), and by then
    # ``_qwen35_vl_post`` has not yet run -- so with the graphs disabled the flags
    # land on False. Flipping ``cuda_graph_impl`` back on afterwards without them
    # trips MCore's "cuda_graph_impl != none requires use_te_rng_tracker" assertion
    # at model build. The h100 library recipe sets both for the same reason.
    cfg.model.use_te_rng_tracker = True
    cfg.rng.te_rng_tracker = True


def _select_gdn_kernel_backend(cfg: ConfigContainer, backend: Literal["transformer_engine", "fla"]) -> None:
    """Select the kernel for the GatedDeltaNet (GDN) layers when Megatron-Core exposes the choice.

    ``"transformer_engine"`` runs GDN through Transformer Engine's GatedDeltaNetAttention on cuDNN frontend
    kernels; ``"fla"`` is Megatron-Core's default FLA Triton kernel. Qwen3.5-VL runs 3 of every 4 language
    layers as GDN (30 of 40 at 35B-A3B, 45 of 60 at 397B-A17B), so with 16 microbatches per step the GB300
    35B and 397B recipes run 480 and 720 GDN forward+backward passes per rank per step.

    On GB300 at these recipes' shapes (35B: MBS 4 x 4096 tokens x 32 heads x 128; 397B: MBS 1 x 4096 x 64 x 128),
    cuDNN frontend 1.29 takes 54% (35B) and 39% (397B) less time than FLA for the GDN layer forward+backward. End to
    end with MXFP8, one run per arm on launch configurations close to (not exactly) these recipes, throughput rises
    by 9.6% at 397B-A17B on 64 GPUs (EP 32, forced load balancing) and by 12.0% to 19.4% at 35B-A3B on 16 GPUs
    (EP 4, real routing, two images).

    The cuDNN path needs a Megatron-Core with ``TransformerConfig.gdn_kernel_backend`` (NVIDIA/Megatron-LM#6645,
    re-landing as NVIDIA/Megatron-LM#7583); transformer-engine >= 2.19; nvidia-cudnn-frontend >= 1.29.0 (older GDN
    kernels can return NaN); and nvidia-cutlass-dsl >= 4.7.0. With an older CuTe DSL, cuDNN silently runs GDN on its
    cuTile engine, which takes 86% longer than FLA at the 35B shape. Transformer Engine 2.19 also raises under the FP8
    autocast that the FP8-CS and MXFP8 recipes enable unless Megatron-Core turns it off around the GDN call, which
    #7583 does not; 2.20.2 and later ignore FP8 autocast in GDN. ``ConfigContainer.validate`` warns about missing or
    too-old packages, and about Transformer Engine 2.19 with FP8 or FP4, instead of this helper switching backends, so
    a recipe builds the same config in every environment. Compare against FLA with ``model.gdn_kernel_backend=fla``.

    Assigning an unknown field on the model config does not raise: on a Megatron-Core without the field it would
    create an unused attribute and leave the recipe looking enabled while running FLA, so the assignment is
    guarded, as in ``_enable_gdn_conv_fusion`` (``recipes/qwen_vl/h100/qwen35_vl.py``).
    """
    model = cfg.model
    if hasattr(type(model), "gdn_kernel_backend") or hasattr(model, "gdn_kernel_backend"):
        model.gdn_kernel_backend = backend


def _enable_mok_megakernel(cfg: ConfigContainer, backend_config: dict[str, int | float]) -> None:
    """Run the MoE layers on the Mixture-of-Kittens (MoK) megakernel instead of the native token dispatcher.

    MoK (``moe_megakernel_backend="mok"``, NVIDIA/Megatron-LM#8210 and #8654) runs the token dispatch, the routed
    experts, the shared expert with Qwen3.5's output gate, and the combine of a MoE layer in one kernel. Megatron-Core
    still runs the router before it, including the aux loss and forced load balancing. MoK builds no token
    dispatcher, so the calling recipe's flex/HybridEP settings and HybridEP environment are unused while it runs.

    Clearing ``moe_megakernel_backend`` alone does not return to the native path: Megatron-Core then rejects the
    remaining ``moe_megakernel_backend_config``, and the ``moe`` graph scope of a dropless MoE layer. The native
    MXFP8 recipes differ from the MoK recipes only in these settings: no megakernel backend or backend config;
    ``cuda_graph_modules`` [attn, moe_router, moe_preprocess]; the op fuser with ``moe_mlp_glu_interleave_size`` 32
    and per-expert weights (``moe_single_grouped_weight`` False); ``NVTE_CUTEDSL_FUSED_GROUPED_MLP=1`` in place of
    ``NVTE_GROUPED_LINEAR_SINGLE_PARAM=1``; and Hybrid graph pairing where Megatron-Core provides it.

    MUST be called AFTER :func:`_enable_partial_cuda_graphs`, on an MXFP8 or BF16 config whose experts do not use the
    CuTe DSL fused grouped MLP. When it finalizes the config, Megatron-Core rejects MoK with the Transformer Engine op
    fuser and with FP8 current scaling, and when it builds the model, with GLU-interleaved expert weights. MoK also
    needs, and the GB300 recipes provide: TP = expert TP = 1; EP in {1, 4, 8, 16, 32, 64}, with each EP group inside
    one NVLink domain (the launcher's Slurm segment); PP = 1 for the ``moe`` graph scope; and a multiple of 256 tokens
    per rank, at least 512. The ``mok`` package must be QiZhangNV/mixture-of-kittens 7a8cfb7 or later, as installed
    by Megatron-LM's development image and Bridge's ``docker/Dockerfile.ci``: Megatron-Core passes Qwen3.5's
    shared-expert gate into the kernel, and older builds raise a TypeError at the first MoE forward.

    The MoK fields are assigned without a guard. Bridge's model config rejects a field that its Megatron-Core
    transformer config does not declare, so on a Megatron-Core without MoK the recipe fails when it is built instead
    of running the native path.

    Args:
        cfg: Recipe config to update.
        backend_config: ``mok.functional.MoKConfig`` options for the recipe's model and layout. The calling recipe
            explains each value.
    """
    model = cfg.model
    model.moe_megakernel_backend = "mok"
    model.moe_megakernel_backend_config = dict(backend_config)

    # One routed weight parameter per expert linear layer (Transformer Engine GroupedTensor) instead of one per
    # expert. MoK's backward walks the routed parameters on the host on every call, and single grouped weights halve
    # that host time: +7.9% throughput at 35B-A3B on 8 GB300 GPUs with real data. Transformer Engine uses this
    # layout only with NVTE_GROUPED_LINEAR_SINGLE_PARAM=1 in the recipe environment. Without it, it falls back to
    # per-expert weights, and MoK refuses them when the model is built. MXFP8 single grouped weights also need
    # reuse_grad_buf_for_mxfp8_param_ag, which the MXFP8 precision config sets.
    model.moe_use_grouped_tensor = True
    model.moe_single_grouped_weight = True

    # Capture each MoE layer's router and MoK in one Transformer Engine graph (the "moe" module), next to the
    # attention graphs. MoK rejects the moe_router and moe_preprocess modules, whose graphs end between the router and
    # the megakernel. Megatron-Core captures MoK only if a padding_mask reached the layer in the eager warm-up steps,
    # because the capture warm-up's identical inputs would otherwise route every token to the same experts, past MoK's
    # schedule capacity. The GB300 recipes ask their mock VLM data for that mask (dataset.return_padding_mask), which
    # also keeps the padding positions out of MoE routing; forced load balancing, which these benchmarks use, replaces
    # the router logits with random ones and is exempt as well. With neither, keep the MoE layers out of the graph
    # with cuda_graph_modules=[attn].
    set_cuda_graph_modules(model, ["attn", "moe"])
    # One graph per Hybrid position. cuda_graph_pair_hybrid_layers, which _enable_partial_cuda_graphs turns on where
    # Megatron-Core has it, never pairs a MoE layer whose graph contains the megakernel; with MoK it would only start
    # graphing the Hybrid MTP block, which has not been validated with MoK. Guarded like
    # enable_hybrid_cuda_graph_pairs, so the field is never invented on a Megatron-Core without it.
    if hasattr(type(model), "cuda_graph_pair_hybrid_layers") or hasattr(model, "cuda_graph_pair_hybrid_layers"):
        model.cuda_graph_pair_hybrid_layers = False


def _qwen35_vl_post_clear_scope(cfg: ConfigContainer) -> None:
    """Apply Qwen3.5/Qwen3.6-VL post-overrides and clear graph scope."""
    _qwen35_vl_post(cfg)
    cfg.model.cuda_graph_scope = []


def _finalize_qwen3_vl(cfg: ConfigContainer) -> None:
    """Apply Qwen3-VL perf defaults that must override generic benchmark defaults."""
    _use_model_vocab_null_tokenizer(cfg)
    # _benchmark_common sets apply_rope_fusion=True. Qwen3-VL supports it (its per-token MRoPE runs through
    # Transformer Engine's fused kernel), but these recipes have not been measured with it, so they keep
    # the unfused RoPE they were tuned with.
    cfg.model.apply_rope_fusion = False

    # Keep flat recipes aligned with the legacy Qwen3-VL performance path:
    # attn scope is not compatible with Qwen3VLModel CUDA graph capture.
    cfg.model.cuda_graph_impl = "transformer_engine"
    cfg.model.cuda_graph_scope = ["moe_router", "moe_preprocess"]

    cfg.model.expert_tensor_parallel_size = 1

    cfg.comm_overlap.overlap_param_gather = False
    cfg.comm_overlap.overlap_grad_reduce = False


def _finalize_qwen3_vl_with_moe_a2a_overlap(cfg: ConfigContainer) -> None:
    """Apply Qwen3-VL perf defaults with MoE A2A overlap enabled."""
    _finalize_qwen3_vl(cfg)
    cfg.comm_overlap.overlap_moe_expert_parallel_comm = True
    cfg.comm_overlap.delay_wgrad_compute = True
    cfg.model.moe_shared_expert_overlap = False
