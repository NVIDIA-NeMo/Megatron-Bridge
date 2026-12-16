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

"""Regression tests for performance-script user overrides."""

import sys
from pathlib import Path

import pytest


_PERF_SCRIPTS_DIR = Path(__file__).resolve().parents[4] / "scripts" / "performance"
if str(_PERF_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_PERF_SCRIPTS_DIR))

from argument_parser import parse_cli_args
from utils.overrides import apply_one_gpu_per_rank_device_mapping, set_user_overrides
from utils.utils import apply_argparse_overrides, finalize_config_overrides

from megatron.bridge.recipes.gpt.h100.vanilla_gpt import vanilla_gpt_pretrain_1gpu_h100_bf16_config


def _parse_args(tmp_path: Path, *extra_args: str):
    parser = parse_cli_args()
    args, unknown = parser.parse_known_args(
        [
            "--model_family_name",
            "gpt",
            "--model_recipe_name",
            "vanilla_gpt",
            "--num_gpus",
            "1",
            "--gpu",
            "h100",
            "--save_config_filepath",
            str(tmp_path / "ConfigContainer.yaml"),
            *extra_args,
        ]
    )
    assert unknown == []
    return args


def test_seq_length_updates_model_and_mock_dataset(tmp_path):
    recipe = vanilla_gpt_pretrain_1gpu_h100_bf16_config()

    updated = set_user_overrides(recipe, _parse_args(tmp_path, "--seq_length", "128"))

    assert updated.model.seq_length == 128
    assert updated.dataset.seq_length == 128


@pytest.mark.parametrize("moe_layer_freq", [1, 2])
def test_num_layers_keeps_int_moe_layer_freq(tmp_path, moe_layer_freq):
    """An int moe_layer_freq (dense models keep the default 1) applies at any depth."""
    recipe = vanilla_gpt_pretrain_1gpu_h100_bf16_config()
    recipe.model.moe_layer_freq = moe_layer_freq

    updated = set_user_overrides(recipe, _parse_args(tmp_path, "--num_layers", "4"))

    assert updated.model.num_layers == 4
    assert updated.model.moe_layer_freq == moe_layer_freq


def test_num_layers_rebuilds_moe_layer_freq_list(tmp_path):
    """A per-layer list keeps its dense layers and fills the rest with MoE layers."""
    recipe = vanilla_gpt_pretrain_1gpu_h100_bf16_config()
    recipe.model.num_layers = 6
    recipe.model.moe_layer_freq = [0, 0, 1, 1, 1, 1]

    updated = set_user_overrides(recipe, _parse_args(tmp_path, "--num_layers", "4"))

    assert updated.model.num_layers == 4
    assert updated.model.moe_layer_freq == [0, 0, 1, 1]


def test_first_k_dense_replace_builds_moe_layer_freq_list(tmp_path):
    """--first_k_dense_replace still sets an explicit list, also from an int moe_layer_freq."""
    recipe = vanilla_gpt_pretrain_1gpu_h100_bf16_config()
    recipe.model.moe_layer_freq = 1

    updated = set_user_overrides(recipe, _parse_args(tmp_path, "--num_layers", "4", "--first_k_dense_replace", "1"))

    assert updated.model.moe_layer_freq == [0, 1, 1, 1]


@pytest.mark.parametrize(("extra_args", "seq_length"), [((), 128), (("--seq_length", "64"), 64)])
def test_mock_override_preserves_recipe_owned_thd_metadata(tmp_path, extra_args, seq_length):
    from megatron.bridge.models.deepseek.deepseek_v4_data import FixedTHDMockDatasetConfig

    recipe = vanilla_gpt_pretrain_1gpu_h100_bf16_config()
    dataset = FixedTHDMockDatasetConfig(seq_length=128, vocab_size=256, seed=1234, metadata_capacity=8)
    recipe.dataset = dataset
    recipe.model.seq_length = 128

    updated = set_user_overrides(recipe, _parse_args(tmp_path, *extra_args))

    assert updated.dataset is dataset
    assert updated.dataset.enable_offline_packing is True
    assert (dataset.vocab_size, dataset.seed, dataset.metadata_capacity) == (256, 1234, 8)
    # Validation compares the packing specs with the model length, so they must follow an override.
    assert updated.model.seq_length == dataset.seq_length == seq_length
    specs = dataset.offline_packing_specs
    assert specs.packed_sequence_size == specs.max_single_sequence_length == seq_length


@pytest.mark.parametrize("create_attention_mask", [True, False])
def test_mock_dataset_keeps_recipe_attention_mask_setting(tmp_path, create_attention_mask):
    """--data mock rebuilds the dataset config but keeps the recipe's create_attention_mask."""
    recipe = vanilla_gpt_pretrain_1gpu_h100_bf16_config()
    recipe.dataset.create_attention_mask = create_attention_mask

    updated = set_user_overrides(recipe, _parse_args(tmp_path, "--data", "mock"))

    assert updated.dataset.create_attention_mask is create_attention_mask


@pytest.mark.parametrize("prefetch_factor", [None, 32])
def test_mock_dataset_keeps_recipe_prefetch_factor(tmp_path, prefetch_factor):
    """--data mock rebuilds the dataset config but keeps the recipe's dataloader prefetch_factor."""
    recipe = vanilla_gpt_pretrain_1gpu_h100_bf16_config()
    recipe.dataset.prefetch_factor = prefetch_factor

    updated = set_user_overrides(recipe, _parse_args(tmp_path, "--data", "mock"))

    assert updated.dataset.prefetch_factor == prefetch_factor


@pytest.mark.parametrize(
    ("backend", "visible", "expected"),
    [
        ("ncclep", "2", True),  # bootstrap.py narrowed the process to one GPU
        ("ncclep", "0,1,2,3", False),  # NCCL EP but the launcher exposed the whole node
        ("hybridep", "2", False),  # one visible GPU on another backend: plain local-rank mapping
    ],
)
def test_one_gpu_per_rank_device_mapping_follows_backend_and_environment(monkeypatch, backend, visible, expected):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    recipe = vanilla_gpt_pretrain_1gpu_h100_bf16_config()
    recipe.model.moe_flex_dispatcher_backend = backend
    assert recipe.dist.external_gpu_device_mapping is False

    updated = apply_one_gpu_per_rank_device_mapping(recipe)

    assert updated.dist.external_gpu_device_mapping is expected


def test_one_gpu_per_rank_device_mapping_skips_moe_megakernel(monkeypatch):
    # bootstrap.py does not narrow megakernel recipes, so one visible GPU is the launcher's choice.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    recipe = vanilla_gpt_pretrain_1gpu_h100_bf16_config()
    recipe.model.moe_flex_dispatcher_backend = "ncclep"
    if not hasattr(recipe.model, "moe_megakernel_backend"):
        raise ValueError("model config has no moe_megakernel_backend field")
    recipe.model.moe_megakernel_backend = "mok"

    updated = apply_one_gpu_per_rank_device_mapping(recipe)

    assert updated.dist.external_gpu_device_mapping is False


def _nccl_ub_recipe():
    # Model a recipe that enables NCCL UB with Megatron FSDP, as the GB300 Llama 3 70B recipe does.
    recipe = vanilla_gpt_pretrain_1gpu_h100_bf16_config()
    recipe.ddp.use_megatron_fsdp = True
    recipe.ddp.nccl_ub = True
    recipe.ddp.fsdp_manual_registration = True
    return recipe


@pytest.mark.parametrize(("flag", "expected"), [(("--nccl_ub", "false"), False), ((), True)])
def test_nccl_ub_flag_in_flat_runner(tmp_path, flag, expected):
    updated = set_user_overrides(_nccl_ub_recipe(), _parse_args(tmp_path, *flag))

    assert updated.ddp.nccl_ub is expected
    assert updated.ddp.fsdp_manual_registration is expected


@pytest.mark.parametrize(("flag", "expected"), [(("--nccl_ub", "false"), False), ((), True)])
def test_nccl_ub_flag_in_recipe_runner(tmp_path, flag, expected):
    updated = finalize_config_overrides(apply_argparse_overrides(_nccl_ub_recipe(), _parse_args(tmp_path, *flag)))

    assert updated.ddp.nccl_ub is expected
    assert updated.ddp.fsdp_manual_registration is expected
