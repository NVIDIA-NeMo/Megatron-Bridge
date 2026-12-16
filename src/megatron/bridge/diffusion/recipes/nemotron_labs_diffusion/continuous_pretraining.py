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

from functools import partial
from typing import Any

import torch
from megatron.core.extensions.transformer_engine import TEDotProductAttention
from megatron.core.transformer.spec_utils import ModuleSpec

from megatron.bridge.diffusion.conversion.nemotron_labs_diffusion.nemotron_labs_diffusion_bridge import (
    NemotronLabsDiffusionBridge,
)
from megatron.bridge.diffusion.models.common.nemotron_labs_diffusion_attention import _get_llama_4_attn_scale
from megatron.bridge.diffusion.models.nemotron_labs_diffusion.nemotron_labs_diffusion_provider import (
    NemotronLabsDiffusionModelProvider,
)
from megatron.bridge.models.gpt_provider import GPTModelProvider, default_layer_spec
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM
from megatron.bridge.models.mistral.mistral_provider import MistralModelProvider
from megatron.bridge.recipes.common import _pretrain_common
from megatron.bridge.recipes.utils.dataset_utils import get_blend_fields_from_data_paths
from megatron.bridge.recipes.utils.optimizer_utils import distributed_fused_adam_with_cosine_annealing
from megatron.bridge.training.config import ConfigContainer, TokenizerConfig


class _CPTAttention(TEDotProductAttention):
    """Apply Ministral query scaling to the unpacked causal CPT sequence."""

    config: NemotronLabsDiffusionModelProvider

    def forward(self, query: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Scale queries beyond the checkpoint's original context before causal attention."""
        beta = self.config.llama4_scaling_beta
        original_length = self.config.yarn_original_max_position_embeddings
        if beta is None or original_length <= 0:
            raise ValueError("Llama-4 query scaling requires beta and a positive original context length")
        if query.size(0) > original_length:
            positions = torch.arange(query.size(0), device=query.device)
            scale = _get_llama_4_attn_scale(positions, beta, original_length)
            query = query * scale.to(query.dtype).view(-1, *([1] * (query.ndim - 1)))
        return super().forward(query, *args, **kwargs)


def _cpt_layer_spec(config: GPTModelProvider) -> ModuleSpec:
    spec = default_layer_spec(config)
    if not hasattr(spec.submodules, "self_attention"):
        raise ValueError("CPT query scaling requires a layer spec with self-attention")
    spec.submodules.self_attention.submodules.core_attention = _CPTAttention
    return spec


def _copy_embedding_to_output_layer(models):
    """Initialize output_layer from embedding weights for untied diffusion_head."""
    for model in models:
        if hasattr(model, "output_layer") and hasattr(model, "embedding"):
            model.output_layer.weight.data.copy_(model.embedding.word_embeddings.weight.data)
    return models


def _nemotron_labs_diffusion_cpt_config(
    hf_path,
    tensor_model_parallel_size,
    micro_batch_size,
    tokenizer_model,
    data_paths=None,
    data_args_path=None,
    peft=None,
) -> ConfigContainer:
    cfg = _pretrain_common()

    # Model configuration — load HF config to build a standard Mistral-based GPTModel
    # (no diffusion attention), and use NemotronLabsDiffusionBridge for weight loading
    # which strips the vision encoder from VLM checkpoints.
    hf_pretrained = PreTrainedCausalLM.from_pretrained(hf_path)
    bridge = NemotronLabsDiffusionBridge()
    provider = bridge.provider_bridge(hf_pretrained)
    # Bypass diffusion attention while preserving the checkpoint's causal query scaling.
    if provider.apply_llama4_style_query_key_layer_scaling:
        provider.transformer_layer_spec = _cpt_layer_spec
    provider.provide = lambda pre_process=None, post_process=None, vp_stage=None: MistralModelProvider.provide(
        provider, pre_process, post_process, vp_stage
    )
    cfg.model = provider
    cfg.model.perform_initialization = False
    cfg.model.register_pre_wrap_hook(partial(bridge.load_weights_hf_to_megatron, hf_pretrained))
    cfg.model.share_embeddings_and_output_weights = False  # dLLM needs separate diffusion_head
    cfg.model.register_pre_wrap_hook(_copy_embedding_to_output_layer)
    cfg.model.seq_length = 4096

    # Parallel settings
    cfg.model.tensor_model_parallel_size = tensor_model_parallel_size
    cfg.model.pipeline_model_parallel_size = 1
    cfg.model.pipeline_dtype = None
    cfg.model.virtual_pipeline_model_parallel_size = None
    cfg.model.context_parallel_size = 1
    cfg.model.sequence_parallel = False

    # TE / Transformer implementation
    cfg.model.transformer_impl = "transformer_engine"

    # CUDA Graph settings
    cfg.model.cuda_graph_impl = "none"
    cfg.model.cuda_graph_scope = "full"
    cfg.model.cuda_graph_warmup_steps = 3

    # Kernel selections
    cfg.model.attention_backend = "flash"
    cfg.model.cross_entropy_loss_fusion = True
    cfg.model.cross_entropy_fusion_impl = "native"

    # Training config
    cfg.train.train_iters = 500000
    cfg.train.eval_interval = 5000
    cfg.train.eval_iters = 10
    cfg.train.save_interval = 5000
    cfg.train.global_batch_size = 512
    cfg.train.micro_batch_size = micro_batch_size
    cfg.train.manual_gc = True
    cfg.train.manual_gc_interval = 100
    cfg.train.manual_gc_eval = 100

    # Optimizer with WSD scheduler
    opt_cfg, scheduler_cfg = distributed_fused_adam_with_cosine_annealing(
        lr_warmup_iters=0,
        lr_decay_iters=None,
        max_lr=1e-5,
        min_lr=1e-6,
    )
    scheduler_cfg.lr_decay_style = "WSD"
    scheduler_cfg.lr_warmup_fraction = 0.01
    scheduler_cfg.lr_warmup_iters = 0
    scheduler_cfg.lr_wsd_decay_iters = 100000
    cfg.optimizer = opt_cfg
    cfg.optimizer.adam_beta2 = 0.95
    cfg.scheduler = scheduler_cfg

    # Dataset configuration
    blend, blend_per_split, split = get_blend_fields_from_data_paths(
        data_paths=data_paths,
        data_args_path=data_args_path,
    )
    cfg.dataset.seq_length = 4096
    cfg.dataset.blend = blend
    cfg.dataset.blend_per_split = blend_per_split
    cfg.dataset.split = "950,50,0"
    cfg.dataset.num_workers = 10
    cfg.dataset.dataloader_type = "cyclic"
    cfg.dataset.mmap_bin_files = False

    # DDP settings
    cfg.ddp.overlap_grad_reduce = True
    cfg.ddp.overlap_param_gather = True
    cfg.ddp.check_for_nan_in_grad = True
    cfg.ddp.use_distributed_optimizer = True
    cfg.ddp.grad_reduce_in_fp32 = True
    cfg.ddp.average_in_collective = True
    cfg.ddp.data_parallel_sharding_strategy = "optim_grads_params"

    # Distributed timeout
    cfg.dist.distributed_timeout_minutes = 240

    # Mixed precision
    cfg.mixed_precision = "bf16_mixed"

    # Tokenizer
    cfg.tokenizer = TokenizerConfig(
        tokenizer_type="HuggingFaceTokenizer",
        tokenizer_model=tokenizer_model,
    )

    # PEFT (optional, None for full CPT)
    cfg.peft = peft

    return cfg


def nemotron_labs_diffusion_3b_finetune_config(
    data_paths=None,
    data_args_path=None,
    hf_path=None,
    peft=None,
) -> ConfigContainer:
    """Return a CPT config for NemotronLabsDiffusion 3B. Default: TP=1, MBS=1."""
    return _nemotron_labs_diffusion_cpt_config(
        hf_path=hf_path or "mistralai/Ministral-3-3B-Base-2512",
        tensor_model_parallel_size=1,
        micro_batch_size=1,
        tokenizer_model="mistralai/Ministral-3-3B-Base-2512",
        data_paths=data_paths,
        data_args_path=data_args_path,
        peft=peft,
    )


def nemotron_labs_diffusion_8b_finetune_config(
    data_paths=None,
    data_args_path=None,
    hf_path=None,
    peft=None,
) -> ConfigContainer:
    """Return a CPT config for NemotronLabsDiffusion 8B. Default: TP=4, MBS=1."""
    return _nemotron_labs_diffusion_cpt_config(
        hf_path=hf_path or "mistralai/Ministral-3-8B-Base-2512",
        tensor_model_parallel_size=4,
        micro_batch_size=1,
        tokenizer_model="mistralai/Ministral-3-8B-Base-2512",
        data_paths=data_paths,
        data_args_path=data_args_path,
        peft=peft,
    )


def nemotron_labs_diffusion_14b_finetune_config(
    data_paths=None,
    data_args_path=None,
    hf_path=None,
    peft=None,
) -> ConfigContainer:
    """Return a CPT config for NemotronLabsDiffusion 14B. Default: TP=8, MBS=1."""
    return _nemotron_labs_diffusion_cpt_config(
        hf_path=hf_path or "mistralai/Ministral-3-14B-Base-2512",
        tensor_model_parallel_size=8,
        micro_batch_size=1,
        tokenizer_model="mistralai/Ministral-3-14B-Base-2512",
        data_paths=data_paths,
        data_args_path=data_args_path,
        peft=peft,
    )
