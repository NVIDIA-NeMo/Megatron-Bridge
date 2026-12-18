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

"""Functional smoke tests for DeepSeek-V4-Flash SFT (finetune) recipe configurations.

Mirrors ``test_deepseek_recipes_pretrain.py`` (toy HF model + DSv4-in-mcore guard) but
covers the *SFT* recipes: build each one on the toy model, swap in a mock dataset, and
run 5 training iterations from the toy model's initialization. Like the pretrain
functional test, this skips unless the synthetic DSv4 toy model is available and mcore
ships the DSv4 prerequisites.
"""

import importlib.util
import os
from pathlib import Path

import pytest
import torch

from megatron.bridge.recipes.deepseek import (
    deepseek_v4_flash_no_mtp_sft_config,
    deepseek_v4_flash_sft_config,
    deepseek_v4_flash_sft_openmath_thinking_packed_config,
    set_deepseek_v4_pipeline_model_parallel_layout,
)
from megatron.bridge.recipes.deepseek.h100 import deepseek_v4 as deepseek_v4_h100_module


DEEPSEEK_V4_TEST_MODEL_ENV = "DEEPSEEK_V4_TOY_HF_PATH"
DEEPSEEK_V4_TEST_MODEL_PATH = Path("/home/TestData/megatron_bridge/models/deepseek_v4_toy")


def _has_dsv4_in_mcore() -> bool:
    try:
        if not all(
            importlib.util.find_spec(mod) is not None
            for mod in (
                "megatron.core.transformer.hyper_connection",
                "megatron.core.transformer.experimental_attention_variant.csa",
                "megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention",
            )
        ):
            return False
        # The DSv4 HybridModel stack spec ships in the "Enable DeepSeek-v4 hybrid_model"
        # megatron-core series; older cores have the attention modules above but not this,
        # so the DSv4 hybrid model cannot be built. Skip rather than fail on such cores.
        from megatron.core.models.hybrid import hybrid_layer_specs

        return hasattr(hybrid_layer_specs, "hybrid_dsv4_stack_spec")
    except (ImportError, ValueError):
        return False


def _deepseek_v4_toy_model_path() -> str:
    model_path = Path(os.environ.get(DEEPSEEK_V4_TEST_MODEL_ENV, DEEPSEEK_V4_TEST_MODEL_PATH))
    if not model_path.exists():
        pytest.skip(
            f"DeepSeek-V4 toy HF model not found at {model_path}. "
            f"Set {DEEPSEEK_V4_TEST_MODEL_ENV} or upload the synthetic model to CI test data."
        )
    return str(model_path)


# On HybridModel, DeepSeek-V4's layer count, per-layer compression ratios, and MoE
# placement are all derived from the toy HF config via the hybrid layer pattern, so we
# must NOT override num_layers / csa_compress_ratios / moe_layer_freq here (they would
# conflict with the pattern-derived values and trip finalize()'s consistency check).
# Keep the validated SFT path (unfused mHC/rope); MTP off and recompute off for a fast
# smoke, on a single rank.
DEEPSEEK_V4_SFT_MODEL_OVERRIDES = {
    "mtp_num_layers": None,
    "pipeline_model_parallel_layout": None,
    "dsa_kernel_backend": "none",
    "use_fused_mhc": False,
    "apply_rope_fusion": False,
    "dsa_indexer_loss_coeff": 0.0,
    "dsa_indexer_use_sparse_loss": False,
    "recompute_granularity": None,
    "recompute_modules": None,
    "tensor_model_parallel_size": 1,
    "pipeline_model_parallel_size": 1,
    "expert_model_parallel_size": 1,
}

# (config_func, recipe_name, requires_blackwell)
DEEPSEEK_V4_SFT_RECIPES = [
    (deepseek_v4_flash_sft_config, "deepseek_v4_flash_sft", False),
    (deepseek_v4_flash_no_mtp_sft_config, "deepseek_v4_flash_no_mtp_sft", False),
    (deepseek_v4_flash_sft_openmath_thinking_packed_config, "deepseek_v4_flash_sft_openmath_thinking_packed", False),
]


class TestDeepSeekV4FinetuneRecipes:
    """Functional smoke tests for DeepSeek-V4-Flash SFT recipes."""

    @pytest.mark.run_only_on("GPU")
    @pytest.mark.skipif(not _has_dsv4_in_mcore(), reason="megatron-core does not yet ship DSv4 prerequisites.")
    @pytest.mark.parametrize("config_func,recipe_name,requires_blackwell", DEEPSEEK_V4_SFT_RECIPES)
    def test_deepseek_v4_sft_recipes(self, config_func, recipe_name, requires_blackwell, tmp_path):
        """Build the SFT recipe on a toy model and run 5 training iters on mock data."""
        if requires_blackwell and torch.cuda.get_device_capability()[0] < 10:
            pytest.skip("DeepSeek-V4 MXFP8 recipe requires Blackwell GPUs.")

        hf_path = _deepseek_v4_toy_model_path()
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(deepseek_v4_h100_module, "DEEPSEEK_V4_FLASH_HF_PATH", hf_path)
            config = config_func()
        # Rebuild the native '|' segments for one stage; overriding PP alone would keep
        # the recipe's multi-stage segments in hybrid_layer_pattern.
        config.model.pipeline_model_parallel_size = 1
        config.model.virtual_pipeline_model_parallel_size = None
        set_deepseek_v4_pipeline_model_parallel_layout(config.model)

        # Swap the shipped SQuAD config for a mock dataset (forward path is identical;
        # this keeps CI fast and offline).
        from megatron.bridge.training.config import MockGPTDatasetConfig

        # Mock samples already contain token IDs. Use the toy model's tokenizer without
        # selecting a chat renderer that requires the production vocabulary.
        config.tokenizer.tokenizer_prompt_format = None
        seq_length = 512
        config.dataset = MockGPTDatasetConfig(
            random_seed=5678,
            reset_attention_mask=False,
            reset_position_ids=False,
            eod_mask_loss=False,
            seq_length=seq_length,
            num_dataset_builder_threads=1,
            data_sharding=True,
            dataloader_type="single",
            num_workers=0,
        )

        for attribute_name, attribute_value in DEEPSEEK_V4_SFT_MODEL_OVERRIDES.items():
            if not hasattr(config.model, attribute_name):
                raise ValueError(f"Attempted to test a foreign attribute ({attribute_name}) in {config.model}.")
            setattr(config.model, attribute_name, attribute_value)

        config.model.seq_length = seq_length
        config.train.train_iters = 5
        config.validation.eval_interval = 100  # skip mid-training eval
        config.validation.eval_iters = 1
        config.train.micro_batch_size = 1
        config.train.global_batch_size = 2
        config.scheduler.lr_warmup_iters = 1
        config.logger.dir = str(tmp_path)
        config.logger.name = recipe_name
        # Smoke test: train from the toy model's init (no pretrained checkpoint, no save).
        config.checkpoint.pretrained_checkpoint = None
        config.checkpoint.load = None
        config.checkpoint.save = None

        # Minimal dataset splits sized to the iteration counts above.
        train_samples = config.train.train_iters * config.train.global_batch_size
        eval_samples = config.validation.eval_iters * config.train.global_batch_size
        test_samples = 8
        total = train_samples + eval_samples + test_samples
        # Megatron Core parses ``split`` as a comma-separated string of weights.
        config.dataset.split = f"{train_samples / total},{eval_samples / total},{test_samples / total}"

        from megatron.bridge.training.gpt_step import forward_step
        from megatron.bridge.training.pretrain import pretrain
        from tests.functional_tests.utils import clear_directories, initialize_distributed

        initialize_distributed()
        try:
            # finetune() requires a checkpoint to load, and this smoke test starts from the
            # toy model's initialization, so drive the SFT recipe through pretrain().
            pretrain(config, forward_step)
        finally:
            clear_directories(tmp_path)
