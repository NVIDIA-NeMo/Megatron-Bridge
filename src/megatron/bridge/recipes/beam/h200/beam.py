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

"""Beam recipes for H200 nodes (8 GPUs, 141 GB each).

Beam is a 501B-parameter MoE (52 layers, 256 experts, top-8) built on ``HybridModel``. About 98% of its
parameters are experts, so every recipe shards them with expert parallelism; ``cp_comm_type="a2a"`` is set
because Beam's sliding-window and NoPE layers need all-to-all context parallelism whenever CP > 1.

The SFT and PEFT recipes own the ``qwen3_30b_a3b_convergence_v2`` contract (8K packed Tulu 3, GBS 8,
FP32 optimizer state). The pretrain recipe keeps Beam's own bounded settings.
"""

import os

import torch

from megatron.bridge import AutoBridge
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig
from megatron.bridge.models.common import ModelConfig
from megatron.bridge.models.conversion.quantization_utils import is_nvfp4_export
from megatron.bridge.peft.base import PEFT
from megatron.bridge.peft.dora import DoRA
from megatron.bridge.recipes.common import _peft_common, _pretrain_common, _sft_common
from megatron.bridge.recipes.utils.dataset_utils import default_peft_config, default_tulu3_config
from megatron.bridge.recipes.utils.environment_utils import COMMON_RECIPE_ENV_VARS
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.mixed_precision import bf16_mixed


BEAM_HF_MODEL_ID = "reflection/Beam-1.0-501B-A23B"
BEAM_HF_MODEL_REVISION = "06641076793dad51b8907f7eb2a14f4e08fd3ec8"  # pragma: allowlist secret

# qwen3_30b_a3b_convergence_v2 data selection: Tulu 3 train[:10000] at a pinned dataset revision.
TULU3_SPLIT = "train[:10000]"
TULU3_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"  # pragma: allowlist secret
CONVERGENCE_V2_SEQ_LENGTH = 8192
CONVERGENCE_V2_GLOBAL_BATCH_SIZE = 8


def _beam_model_config(hf_path: str | None) -> ModelConfig:
    """Build the Beam model config from the pinned HF checkpoint, or from ``hf_path`` when given."""
    if hf_path is None:
        bridge = AutoBridge.from_hf_pretrained(BEAM_HF_MODEL_ID, revision=BEAM_HF_MODEL_REVISION)
    else:
        bridge = AutoBridge.from_hf_pretrained(hf_path)
    return bridge.get_model_config()


def _set_beam_tokenizer(cfg: ConfigContainer, hf_path: str | None) -> None:
    """Point the tokenizer at the same checkpoint as the model."""
    if hf_path is None:
        cfg.tokenizer.tokenizer_model = BEAM_HF_MODEL_ID
        cfg.tokenizer.hf_tokenizer_kwargs = {"revision": BEAM_HF_MODEL_REVISION}
    else:
        cfg.tokenizer.tokenizer_model = hf_path


def _set_beam_parallelism(
    cfg: ConfigContainer,
    *,
    tensor_parallel: int,
    pipeline_parallel: int,
    expert_parallel: int,
    seq_length: int,
) -> None:
    """Apply the parallel layout and the Beam execution settings shared by every recipe."""
    model = cfg.model
    model.tensor_model_parallel_size = tensor_parallel
    model.pipeline_model_parallel_size = pipeline_parallel
    model.pipeline_dtype = torch.bfloat16 if pipeline_parallel > 1 else None
    model.virtual_pipeline_model_parallel_size = None
    model.context_parallel_size = 1
    model.cp_comm_type = "a2a"
    model.expert_model_parallel_size = expert_parallel
    model.expert_tensor_parallel_size = 1
    model.sequence_parallel = tensor_parallel > 1
    model.seq_length = seq_length

    model.transformer_impl = "transformer_engine"
    model.moe_token_dispatcher_type = "alltoall"
    model.moe_router_force_load_balancing = False
    model.recompute_granularity = "full"
    model.recompute_method = "uniform"
    model.recompute_num_layers = 1


def _set_convergence_v2_optimizer(cfg: ConfigContainer, *, lr: float) -> None:
    """Apply the qwen3_30b_a3b_convergence_v2 optimizer, schedule and precision fingerprint."""
    cfg.mixed_precision = bf16_mixed()

    cfg.train.train_iters = 100
    cfg.train.global_batch_size = CONVERGENCE_V2_GLOBAL_BATCH_SIZE
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 0
    cfg.validation.eval_iters = 0
    cfg.rng.seed = 5678

    cfg.scheduler.lr_warmup_iters = 10
    cfg.scheduler.lr_decay_iters = 100
    cfg.scheduler.lr_warmup_init = 0.0
    cfg.scheduler.lr_decay_style = "cosine"
    # Effective weight decay is the constant 0.033 applied by the scheduler, as in the Qwen anchor recipe.
    cfg.scheduler.start_weight_decay = 0.033
    cfg.scheduler.end_weight_decay = 0.033
    cfg.scheduler.weight_decay_incr_style = "constant"

    cfg.optimizer.lr = lr
    cfg.optimizer.min_lr = 0.0
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.weight_decay = 0.1
    cfg.optimizer.clip_grad = 1.0
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32

    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.check_for_nan_in_grad = True

    cfg.checkpoint.save_interval = 100
    cfg.checkpoint.load = None
    cfg.logger.log_interval = 1


def _set_convergence_v2_dataset(cfg: ConfigContainer, *, pad_seq_to_mult: int) -> None:
    """Use the pinned 8K offline-packed Tulu 3 selection of qwen3_30b_a3b_convergence_v2."""
    cfg.dataset = default_tulu3_config(
        seq_length=CONVERGENCE_V2_SEQ_LENGTH,
        enable_offline_packing=True,
        pad_seq_to_mult=pad_seq_to_mult,
    )
    cfg.dataset.hf_dataset.split = TULU3_SPLIT
    cfg.dataset.hf_dataset.load_kwargs = {"revision": TULU3_REVISION}
    cfg.dataset.do_validation = False
    cfg.dataset.hf_validation_proportion = None
    cfg.dataset.seed = 1234


def beam_pretrain_128gpu_h200_bf16_config(hf_path: str | None = None) -> ConfigContainer:
    """Return a pre-training config for Beam on 16 H200 nodes.

    Parallelism: TP=2, PP=1, EP=128, SP (DP=64). GBS 256 at 4K tokens is four micro-batches per data-parallel
    rank. The precision-aware optimizer keeps BF16 gradients and Adam moments, which is what fits 501B
    parameters on 128 H200 GPUs; the recipe never selects a pretrained checkpoint.

    Args:
        hf_path: Optional local HF checkpoint used instead of the pinned Hub revision.

    Returns:
        ConfigContainer for Beam pre-training.
    """
    cfg = _pretrain_common()
    cfg.model = _beam_model_config(hf_path)
    _set_beam_tokenizer(cfg, hf_path)
    _set_beam_parallelism(cfg, tensor_parallel=2, pipeline_parallel=1, expert_parallel=128, seq_length=4096)

    cfg.dataset.seq_length = 4096
    cfg.dataset.num_workers = 8

    cfg.train.global_batch_size = 256
    cfg.train.micro_batch_size = 1

    cfg.scheduler.lr_warmup_init = 0.0
    cfg.scheduler.lr_decay_style = "cosine"
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 1e-5
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.clip_grad = 1.0
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.use_precision_aware_optimizer = True
    cfg.optimizer.main_grads_dtype = torch.bfloat16
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.bfloat16
    cfg.optimizer.exp_avg_sq_dtype = torch.bfloat16
    cfg.ddp.grad_reduce_in_fp32 = False

    cfg.mixed_precision = bf16_mixed()
    # The mixed-precision setup copies this onto the DDP config at runtime.
    cfg.mixed_precision.grad_reduce_in_fp32 = False
    cfg.env_vars = {**COMMON_RECIPE_ENV_VARS}
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def beam_sft_128gpu_h200_bf16_config(hf_path: str | None = None) -> ConfigContainer:
    """Return a full SFT config for Beam on 16 H200 nodes under ``qwen3_30b_a3b_convergence_v2``.

    Parallelism: TP=8, PP=2, EP=64, SP (DP=8), so each data-parallel rank takes one 8K pack of the
    eight per step. The contract's GBS 8 caps DP at 8; reaching the 16 model-parallel ranks with TP and PP
    rather than CP keeps the contract's loss normalization (CP > 1 forces per-token loss for finetuning).

    Args:
        hf_path: Optional local HF checkpoint used instead of the pinned Hub revision.

    Returns:
        ConfigContainer for Beam full-parameter SFT.
    """
    cfg = _sft_common()
    cfg.model = _beam_model_config(hf_path)
    _set_beam_tokenizer(cfg, hf_path)
    _set_beam_parallelism(
        cfg, tensor_parallel=8, pipeline_parallel=2, expert_parallel=64, seq_length=CONVERGENCE_V2_SEQ_LENGTH
    )
    # lcm(CP multiple 1, sequence-parallel multiple CP*TP = 8)
    _set_convergence_v2_dataset(cfg, pad_seq_to_mult=8)
    _set_convergence_v2_optimizer(cfg, lr=5e-6)

    cfg.env_vars = {**COMMON_RECIPE_ENV_VARS}
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


def beam_peft_16gpu_h200_bf16_config(
    peft_scheme: str | PEFT = "lora",
    hf_path: str | None = None,
) -> ConfigContainer:
    """Return a PEFT config for Beam on 2 H200 nodes under ``qwen3_30b_a3b_convergence_v2``.

    Parallelism: TP=2, PP=1, EP=16, SP (DP=8). LoRA/DoRA use rank 8, alpha 16 and no dropout on the
    attention projections ``linear_qkv`` (whose output also carries Beam's attention output gate) and
    ``linear_proj``; the base model stays frozen.

    Args:
        peft_scheme: PEFT scheme - 'lora', 'dora', or a PEFT instance. Default: 'lora'.
        hf_path: Optional local HF checkpoint used instead of the pinned Hub revision.

    Returns:
        ConfigContainer for Beam parameter-efficient fine-tuning.
    """
    cfg = _peft_common()
    cfg.model = _beam_model_config(hf_path)
    _set_beam_tokenizer(cfg, hf_path)
    _set_beam_parallelism(
        cfg, tensor_parallel=2, pipeline_parallel=1, expert_parallel=16, seq_length=CONVERGENCE_V2_SEQ_LENGTH
    )

    peft_cfg = default_peft_config(peft_scheme)
    if isinstance(peft_scheme, str) and peft_scheme.lower() in ["lora", "dora"]:
        peft_cfg.dim = 8
        peft_cfg.alpha = 16
        peft_cfg.dropout = 0.0
        peft_cfg.target_modules = ["linear_qkv", "linear_proj"]
    cfg.peft = peft_cfg

    # lcm(CP multiple 1, sequence-parallel multiple CP*TP = 2)
    _set_convergence_v2_dataset(cfg, pad_seq_to_mult=2)
    _set_convergence_v2_optimizer(cfg, lr=1e-4)

    cfg.env_vars = {**COMMON_RECIPE_ENV_VARS}
    cfg.forward_step = "megatron.bridge.training.gpt_step:forward_step"
    return cfg


# Automodel PR 4657 Tulu-3 selection: 100k training samples, the next 2,048 for validation, shuffle seed 42.
NVFP4_LORA_TULU3_TRAIN_SPLIT = "train[:100000]"
NVFP4_LORA_TULU3_VALIDATION_SPLIT = "train[100000:102048]"
# Rank 0 packs the 100k-sample Tulu 3 slice while every other rank waits at the dataset barrier, which on a cold
# cache takes longer than the 10-minute default collective timeout (the Automodel recipe sets 120 minutes).
# TODO(#7199): Move the cold-data-packing timeout workaround to data preparation or an
# explicit launch override instead of baking a 120-minute collective timeout into recipes.
NVFP4_LORA_DISTRIBUTED_TIMEOUT_MINUTES = 120


def _check_expert_checkpoint_format(hf_path: str | None, expert_weight_format: str) -> None:
    """Refuse a local checkpoint whose expert storage does not match ``expert_weight_format``.

    Packed experts load an experts-only ModelOpt NVFP4 export; bf16 experts load a bf16 checkpoint (an NVFP4
    export cannot be dequantized on load). Missing or remote paths are left to checkpoint finalization and setup.
    """
    if hf_path is None or not os.path.isdir(hf_path):
        return
    nvfp4_export = is_nvfp4_export(hf_path)
    if expert_weight_format == "nvfp4" and not nvfp4_export:
        raise ValueError(
            f"{hf_path} is not an NVFP4 export (no hf_quant_config.json / quantization_config with quant_algo "
            "NVFP4); expert_weight_format='nvfp4' loads the packed experts from the experts-only ModelOpt export."
        )
    if expert_weight_format == "bf16" and nvfp4_export:
        raise ValueError(
            f"{hf_path} is an NVFP4 export; the bf16 recipes need the bf16 checkpoint, as the packed experts are "
            "not dequantized on load."
        )


def _beam_nvfp4_lora_config(
    hf_path: str | None, peft_scheme: str | PEFT, expert_weight_format: str
) -> ConfigContainer:
    """Shared body of the NVFP4 LoRA recipes: PEFT, data, optimizer and checkpoint settings before the layout."""
    if expert_weight_format not in ("nvfp4", "bf16"):
        raise ValueError(f"expert_weight_format must be 'nvfp4' or 'bf16', got {expert_weight_format!r}")
    _check_expert_checkpoint_format(hf_path, expert_weight_format)
    seq_length = 2048

    cfg = _peft_common()
    cfg.model = _beam_model_config(hf_path)
    cfg.model.expert_weight_format = expert_weight_format
    _set_beam_tokenizer(cfg, hf_path)

    peft_cfg = default_peft_config(peft_scheme)
    if expert_weight_format == "nvfp4" and isinstance(peft_cfg, DoRA):
        raise ValueError(
            "DoRA is not supported on packed NVFP4 experts (its magnitude is initialized from the base weight, "
            "which packed experts do not hold); use peft_scheme='lora' or the bf16 recipe."
        )
    if isinstance(peft_scheme, str) and peft_scheme.lower() in ["lora", "dora"]:
        peft_cfg.dim = 128
        peft_cfg.alpha = 256
        peft_cfg.dropout = 0.0
        peft_cfg.target_modules = ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]
        # One adapter per routed expert, as in the Automodel recipe (Bridge shares one per EP rank by default).
        peft_cfg.share_expert_adapters = False
    cfg.peft = peft_cfg

    cfg.dataset = default_tulu3_config(seq_length=seq_length, enable_offline_packing=True, pad_seq_to_mult=1)
    cfg.dataset.hf_dataset.split = "train[:100000]"
    cfg.dataset.hf_dataset.load_kwargs = {"revision": TULU3_REVISION}
    cfg.dataset.seed = 42

    cfg.mixed_precision = bf16_mixed()
    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 64
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 10
    cfg.validation.eval_iters = 4
    cfg.rng.seed = 42

    cfg.scheduler.lr_warmup_iters = 0
    cfg.scheduler.lr_decay_iters = 100
    cfg.scheduler.lr_decay_style = "constant"
    cfg.optimizer.lr = 1e-4
    cfg.optimizer.min_lr = 1e-4
    cfg.optimizer.adam_beta1 = 0.9
    cfg.optimizer.adam_beta2 = 0.95
    cfg.optimizer.adam_eps = 1e-8
    cfg.optimizer.weight_decay = 0.0
    # The scheduler writes its own weight decay into the parameter groups every step, and _peft_common's scheduler
    # carries the convergence anchor's constant 0.033; the PR trains the adapters without weight decay.
    cfg.scheduler.start_weight_decay = 0.0
    cfg.scheduler.end_weight_decay = 0.0
    cfg.scheduler.weight_decay_incr_style = "constant"
    cfg.optimizer.clip_grad = 1.0
    cfg.optimizer.use_distributed_optimizer = True
    cfg.optimizer.use_precision_aware_optimizer = False
    cfg.optimizer.main_grads_dtype = torch.float32
    cfg.optimizer.main_params_dtype = torch.float32
    cfg.optimizer.exp_avg_dtype = torch.float32
    cfg.optimizer.exp_avg_sq_dtype = torch.float32
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.dist.distributed_timeout_minutes = NVFP4_LORA_DISTRIBUTED_TIMEOUT_MINUTES

    # The local checkpoint is the pretrained base; the Hub id is never a checkpoint path.
    cfg.checkpoint.pretrained_checkpoint = hf_path
    cfg.checkpoint.save_interval = 50
    cfg.checkpoint.also_save_hf_checkpoint = True  # adapter-only HF PEFT export next to the Megatron checkpoint
    cfg.logger.log_interval = 1

    cfg.env_vars = {**COMMON_RECIPE_ENV_VARS}
    return cfg


def beam_peft_8gpu_h200_nvfp4_config(
    hf_path: str | None = None,
    peft_scheme: str | PEFT = "lora",
) -> ConfigContainer:
    """Return a PEFT config for Beam on one H200 node with the routed experts kept in NVFP4.

    Mirrors Automodel's ``beam_1_0_501b_a23b_tulu3_lora_nvfp4_ep8`` recipe: the frozen experts load packed from an
    experts-only ModelOpt NVFP4 export (``expert_weight_format="nvfp4"``, about 0.56 bytes per expert parameter
    instead of 2, 32 GiB instead of 115 GiB per GPU at EP=8) and are dequantized inside the grouped GEMMs, so a
    rank-128 per-expert LoRA (alpha 256, no dropout) on the attention projections, the dense MLPs and every routed
    expert trains on 8 GPUs. Tulu 3 at 2K packed tokens, GBS 64, constant LR 1e-4 without warmup, fp32 optimizer
    state (Megatron's TE FusedAdam with fp32 master weights and moments) and bf16 mixed precision. The adapters are
    saved as Megatron checkpoints and, with ``also_save_hf_checkpoint``, as a HuggingFace PEFT adapter; a merged or
    full export of the packed base is refused.

    Parallelism: TP=1, PP=1, EP=8, ETP=1 (DP=8). Every data-parallel rank holds one eighth of the packed experts.

    Args:
        hf_path: Local directory of the experts-only NVFP4 export (``reflection/Beam-1.0-501B-A23B-NVFP4`` on the
            Hub, downloaded): the pretrained checkpoint and the tokenizer source. Required to train; without it the
            model config comes from the pinned bf16 Hub revision (the same architecture) and
            ``checkpoint.pretrained_checkpoint`` stays unset, so setup stops until it is given.
        peft_scheme: PEFT scheme - 'lora' or a PEFT instance. Default: 'lora'. DoRA is refused: its magnitude is
            initialized from the base weight, which packed experts do not hold.

    Returns:
        ConfigContainer for Beam parameter-efficient fine-tuning on NVFP4-resident experts.
    """
    cfg = _beam_nvfp4_lora_config(hf_path, peft_scheme, "nvfp4")
    _set_beam_parallelism(cfg, tensor_parallel=1, pipeline_parallel=1, expert_parallel=8, seq_length=2048)
    return cfg


def _beam_peft_32gpu_h200_config(
    hf_path: str | None, peft_scheme: str | PEFT, expert_weight_format: str
) -> ConfigContainer:
    """Shared four-node layout of the two LoRA arms of Automodel PR 4657 (TP=1, PP=1, EP=32, ETP=1, DP=32).

    Same adapters and optimizer as :func:`beam_peft_8gpu_h200_nvfp4_config` (rank-128 per-expert LoRA, alpha 256, no
    dropout, constant LR 1e-4 without weight decay, fp32 optimizer state, bf16 mixed precision, 120-minute collective
    timeout) with the torch (all-to-all) expert dispatcher and the PR's Tulu 3 setup: 4K packed tokens from
    ``train[:100000]``, validation every 25 steps on ``train[100000:102048]``, GBS 64, 100 steps, checkpoints every
    50 steps, shuffle seed 42. ``expert_weight_format`` selects the expert storage and the checkpoint it loads.
    """
    seq_length = 4096
    cfg = _beam_nvfp4_lora_config(hf_path, peft_scheme, expert_weight_format)
    _set_beam_parallelism(cfg, tensor_parallel=1, pipeline_parallel=1, expert_parallel=32, seq_length=seq_length)

    cfg.dataset = default_tulu3_config(seq_length=seq_length, enable_offline_packing=True, pad_seq_to_mult=1)
    cfg.dataset.hf_dataset.split = NVFP4_LORA_TULU3_TRAIN_SPLIT
    cfg.dataset.hf_dataset.load_kwargs = {"revision": TULU3_REVISION}
    cfg.dataset.hf_validation_dataset = HFDatasetSourceConfig(
        dataset_name="tulu3", split=NVFP4_LORA_TULU3_VALIDATION_SPLIT, load_kwargs={"revision": TULU3_REVISION}
    )
    cfg.dataset.hf_validation_proportion = None
    cfg.dataset.seed = 42

    cfg.train.train_iters = 100
    cfg.train.global_batch_size = 64
    cfg.train.micro_batch_size = 1
    cfg.validation.eval_interval = 25
    cfg.validation.eval_iters = 4
    cfg.scheduler.lr_decay_iters = 100
    cfg.checkpoint.save_interval = 50
    return cfg


def beam_peft_32gpu_h200_nvfp4_config(
    hf_path: str | None = None,
    peft_scheme: str | PEFT = "lora",
) -> ConfigContainer:
    """Return the four-node PEFT config with the routed experts kept in NVFP4, the NVFP4 arm of Automodel PR 4657.

    See :func:`_beam_peft_32gpu_h200_config` for the shared layout and :func:`beam_peft_32gpu_h200_bf16_config` for
    the control arm on bf16 experts.

    Args:
        hf_path: Local directory of the experts-only NVFP4 export (``reflection/Beam-1.0-501B-A23B-NVFP4`` on the
            Hub, downloaded); a bf16 checkpoint is refused. Required to train, as in
            :func:`beam_peft_8gpu_h200_nvfp4_config`.
        peft_scheme: PEFT scheme - 'lora' or a PEFT instance. Default: 'lora'. DoRA is refused on packed experts.

    Returns:
        ConfigContainer for Beam parameter-efficient fine-tuning on 32 GPUs with packed NVFP4 experts.
    """
    return _beam_peft_32gpu_h200_config(hf_path, peft_scheme, "nvfp4")


def beam_peft_32gpu_h200_bf16_config(
    hf_path: str | None = None,
    peft_scheme: str | PEFT = "lora",
) -> ConfigContainer:
    """Return the four-node PEFT config with bf16 experts, the control arm of the NVFP4 comparison.

    Identical to :func:`beam_peft_32gpu_h200_nvfp4_config` except for the expert storage and the checkpoint it loads.

    Args:
        hf_path: Local directory of the bf16 checkpoint (``reflection/Beam-1.0-501B-A23B`` on the Hub, downloaded);
            an NVFP4 export is refused, as the packed experts are not dequantized on load. Required to train, as in
            :func:`beam_peft_8gpu_h200_nvfp4_config`.
        peft_scheme: PEFT scheme - 'lora', 'dora' or a PEFT instance. Default: 'lora'.

    Returns:
        ConfigContainer for Beam parameter-efficient fine-tuning on 32 GPUs with bf16 experts.
    """
    return _beam_peft_32gpu_h200_config(hf_path, peft_scheme, "bf16")
