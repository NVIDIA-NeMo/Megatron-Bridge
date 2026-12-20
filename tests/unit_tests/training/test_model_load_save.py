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

import os
import tempfile
from contextlib import nullcontext
from functools import wraps
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from megatron.core import parallel_state
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.models.base import ModelConfig

from megatron.bridge.models.gpt.gpt_builder import GPTModelConfig
from megatron.bridge.models.gpt.model_config import BridgeGPTModelConfig
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.models.hybrid import BridgeHybridModelConfig
from megatron.bridge.models.megatron_mimo.conversion.mimo_model_io import save_megatron_mimo_model
from megatron.bridge.models.model_provider import ModelProviderMixin
from megatron.bridge.models.transformer_config import TransformerConfig as BridgeTransformerConfig
from megatron.bridge.training import model_load_save
from megatron.bridge.training.config import ConfigContainer, TokenizerConfig
from megatron.bridge.training.model_load_save import (
    dtype_from_hf,
    dtype_from_str,
    load_megatron_model,
    load_model_config,
    load_tokenizer,
    megatron_cpu_init_context,
    save_megatron_model,
    temporary_distributed_context,
    torch_dtype_from_mcore_config,
)
from megatron.bridge.training.utils.checkpoint_utils import read_run_config
from megatron.bridge.utils.instantiate_utils import InstantiationException, target_allowlist


class TestNormalizeMoeDispatcherSmConfig:
    """Test compatibility migration for legacy MoE dispatcher SM-count fields."""

    @pytest.mark.parametrize(
        "backend,unified_value,expected",
        [
            ("deepep", None, 20),
            ("hybridep", None, 16),
            ("hybridep", 12, 12),
        ],
    )
    def test_migrates_legacy_fields_for_unified_mcore(self, backend, unified_value, expected):
        """Select the active backend's value and clear both deprecated aliases."""

        class UnifiedTransformerConfig:
            moe_flex_dispatcher_num_sms = None

        model_dict = {
            "moe_flex_dispatcher_backend": backend,
            "moe_flex_dispatcher_num_sms": unified_value,
            "moe_deepep_num_sms": 20,
            "moe_hybridep_num_sms": 16,
        }

        with patch.object(model_load_save, "TransformerConfig", UnifiedTransformerConfig):
            model_load_save._normalize_moe_dispatcher_sm_config(model_dict)

        assert model_dict["moe_flex_dispatcher_num_sms"] == expected
        assert model_dict["moe_deepep_num_sms"] is None
        assert model_dict["moe_hybridep_num_sms"] is None

    def test_leaves_legacy_fields_for_mcore_without_unified_field(self):
        """Keep the legacy fields intact for the current MCore dev config API."""

        class LegacyTransformerConfig:
            pass

        model_dict = {
            "moe_flex_dispatcher_backend": "hybridep",
            "moe_deepep_num_sms": 20,
            "moe_hybridep_num_sms": 16,
        }

        with patch.object(model_load_save, "TransformerConfig", LegacyTransformerConfig):
            model_load_save._normalize_moe_dispatcher_sm_config(model_dict)

        assert model_dict == {
            "moe_flex_dispatcher_backend": "hybridep",
            "moe_deepep_num_sms": 20,
            "moe_hybridep_num_sms": 16,
        }


class TestTorchDtypeFromMcoreConfig:
    """Test torch_dtype_from_mcore_config function."""

    def test_torch_dtype_from_mcore_config_bf16(self):
        """Test bf16 configuration conversion."""
        config = Mock()
        config.bf16 = True
        config.fp16 = False

        result = torch_dtype_from_mcore_config(config)
        assert result == torch.bfloat16

    def test_torch_dtype_from_mcore_config_fp16(self):
        """Test fp16 configuration conversion."""
        config = Mock()
        config.bf16 = False
        config.fp16 = True

        result = torch_dtype_from_mcore_config(config)
        assert result == torch.float16

    def test_torch_dtype_from_mcore_config_fp32_default(self):
        """Test fp32 default configuration conversion."""
        config = Mock()
        config.bf16 = False
        config.fp16 = False

        result = torch_dtype_from_mcore_config(config)
        assert result == torch.float32

    def test_torch_dtype_from_mcore_config_no_attributes(self):
        """Test configuration without bf16/fp16 attributes defaults to fp32."""
        config = Mock(spec=[])  # Mock with no attributes

        result = torch_dtype_from_mcore_config(config)
        assert result == torch.float32

    def test_torch_dtype_from_mcore_config_bf16_priority(self):
        """Test that bf16 takes priority over fp16 when both are True."""
        config = Mock()
        config.bf16 = True
        config.fp16 = True

        result = torch_dtype_from_mcore_config(config)
        assert result == torch.bfloat16


class TestMegatronCpuInitContext:
    """Test megatron_cpu_init_context context manager."""

    def test_megatron_cpu_init_context_preserves_original_value(self):
        """Test that the context manager preserves original use_cpu_initialization value."""
        config = Mock()
        config.use_cpu_initialization = False

        with megatron_cpu_init_context(config):
            assert config.use_cpu_initialization is True

        assert config.use_cpu_initialization is False

    def test_megatron_cpu_init_context_with_already_true(self):
        """Test context manager when use_cpu_initialization is already True."""
        config = Mock()
        config.use_cpu_initialization = True

        with megatron_cpu_init_context(config):
            assert config.use_cpu_initialization is True

        assert config.use_cpu_initialization is True

    def test_megatron_cpu_init_context_exception_handling(self):
        """Test that the context manager restores value even when exception occurs."""
        config = Mock()
        config.use_cpu_initialization = False

        try:
            with megatron_cpu_init_context(config):
                assert config.use_cpu_initialization is True
                raise ValueError("Test exception")
        except ValueError:
            pass

        assert config.use_cpu_initialization is False


class TestTemporaryDistributedContext:
    """Test temporary_distributed_context context manager."""

    @patch("megatron.bridge.training.model_load_save.dist")
    @patch("megatron.bridge.training.model_load_save.parallel_state")
    def test_temporary_distributed_context_gloo(self, mock_parallel_state, mock_dist):
        """Test temporary distributed context with gloo backend."""
        with (
            patch("megatron.bridge.training.model_load_save.torch.cuda.is_available", return_value=False),
            patch("megatron.core.tensor_parallel.model_parallel_cuda_manual_seed") as mock_seed,
            temporary_distributed_context(backend="gloo"),
        ):
            pass

        mock_dist.init_process_group.assert_called_once_with(
            backend="gloo", store=mock_dist.HashStore.return_value, world_size=1, rank=0
        )
        mock_dist.HashStore.assert_called_once_with()
        assert "init_method" not in mock_dist.init_process_group.call_args.kwargs
        mock_parallel_state.initialize_model_parallel.assert_called_once()
        mock_parallel_state.destroy_model_parallel.assert_called_once()
        mock_dist.destroy_process_group.assert_called_once()
        mock_seed.assert_not_called()

    @patch("megatron.bridge.training.model_load_save.dist")
    @patch("megatron.bridge.training.model_load_save.parallel_state")
    def test_temporary_distributed_context_ignores_rendezvous_env(self, mock_parallel_state, mock_dist):
        """Rendezvous env vars must not leak into the temporary context init."""
        with patch.dict(os.environ, {"MASTER_ADDR": "203.0.113.1", "MASTER_PORT": "1"}):
            with temporary_distributed_context(backend="gloo"):
                pass

        mock_dist.init_process_group.assert_called_once_with(
            backend="gloo", store=mock_dist.HashStore.return_value, world_size=1, rank=0
        )
        mock_dist.HashStore.assert_called_once_with()
        assert "init_method" not in mock_dist.init_process_group.call_args.kwargs

    @patch("megatron.bridge.training.model_load_save.dist")
    @patch("megatron.bridge.training.model_load_save.parallel_state")
    @patch("megatron.core.tensor_parallel.model_parallel_cuda_manual_seed")
    def test_temporary_distributed_context_nccl(self, mock_seed, mock_parallel_state, mock_dist):
        """Test temporary distributed context with nccl backend."""
        with (
            patch("megatron.bridge.training.model_load_save.torch.cuda.is_available", return_value=True),
            patch("megatron.bridge.training.model_load_save.torch.cuda.device_count", return_value=1),
            temporary_distributed_context(backend="nccl"),
        ):
            pass

        mock_dist.init_process_group.assert_called_once_with(
            backend="nccl", store=mock_dist.HashStore.return_value, world_size=1, rank=0
        )
        mock_dist.HashStore.assert_called_once_with()
        assert "init_method" not in mock_dist.init_process_group.call_args.kwargs
        mock_seed.assert_called_once_with(0)
        mock_parallel_state.initialize_model_parallel.assert_called_once()
        mock_parallel_state.destroy_model_parallel.assert_called_once()
        mock_dist.destroy_process_group.assert_called_once_with()

    @pytest.mark.parametrize("inherited_env", [False, True])
    @pytest.mark.parametrize("raise_in_context", [False, True])
    @pytest.mark.skipif(
        not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
        reason="requires torch.distributed with gloo",
    )
    def test_temporary_distributed_context_real_gloo_single_process(
        self, monkeypatch, inherited_env, raise_in_context
    ):
        """Initialize, use, and clean up an isolated group, including on exceptions."""
        for var in ("MASTER_ADDR", "MASTER_PORT"):
            monkeypatch.delenv(var, raising=False)
        if inherited_env:
            monkeypatch.setenv("MASTER_ADDR", "203.0.113.1")
            monkeypatch.setenv("MASTER_PORT", "not-a-port")

        assert not dist.is_initialized()
        for _ in range(2):
            expected_error = (
                pytest.raises(RuntimeError, match="context body failed") if raise_in_context else nullcontext()
            )
            with (
                patch("megatron.bridge.training.model_load_save.parallel_state") as mock_parallel_state,
                patch("megatron.bridge.training.model_load_save.torch.cuda.is_available", return_value=False),
            ):
                with expected_error, temporary_distributed_context(backend="gloo"):
                    assert dist.is_initialized()
                    assert dist.get_world_size() == 1
                    assert dist.get_rank() == 0
                    value = torch.tensor([7.0])
                    dist.all_reduce(value)
                    assert value.item() == 7.0
                    if raise_in_context:
                        raise RuntimeError("context body failed")

                mock_parallel_state.initialize_model_parallel.assert_called_once_with()
                mock_parallel_state.destroy_model_parallel.assert_called_once_with()
            assert not dist.is_initialized()


class TestGetOrInitializePgCollection:
    """Test shared model-parallel process-group setup for Bridge model configs."""

    def test_initializes_gtp_groups(self):
        model_cfg = SimpleNamespace(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            gtp_weight_remat_size=2,
            expert_gtp_weight_remat_size=4,
        )
        with (
            patch("megatron.bridge.training.gtp.configure_gtp_remat") as configure,
            patch("megatron.bridge.training.model_load_save.parallel_state") as parallel_state,
            patch("megatron.bridge.training.model_load_save.ProcessGroupCollection"),
            patch("megatron.bridge.training.model_load_save.torch.cuda.is_available", return_value=False),
        ):
            parallel_state.is_initialized.return_value = False
            model_load_save._get_or_initialize_pg_collection(model_cfg)
        configure.assert_called_once_with(model_cfg)
        assert parallel_state.initialize_model_parallel.call_args.kwargs["gtp_remat_size"] == 2
        assert parallel_state.initialize_model_parallel.call_args.kwargs["expert_gtp_remat_size"] == 4

    @patch("megatron.core.tensor_parallel.model_parallel_cuda_manual_seed")
    @patch("megatron.bridge.training.model_load_save.torch.cuda.device_count", return_value=1)
    @patch("megatron.bridge.training.model_load_save.torch.cuda.is_available", return_value=True)
    @patch("megatron.bridge.training.model_load_save.ProcessGroupCollection")
    @patch("megatron.bridge.training.model_load_save.parallel_state")
    def test_initializes_model_parallel_and_cuda_rng(
        self,
        mock_parallel_state,
        mock_pg_collection,
        mock_cuda_available,
        mock_cuda_device_count,
        mock_seed,
    ):
        """Initialize missing MPU state before returning its process groups."""
        model_cfg = SimpleNamespace(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=4,
            virtual_pipeline_model_parallel_size=2,
            context_parallel_size=0,
            expert_model_parallel_size=None,
            expert_tensor_parallel_size=1,
        )
        expected_pg_collection = Mock()
        mock_parallel_state.is_initialized.return_value = False
        mock_pg_collection.use_mpu_process_groups.return_value = expected_pg_collection

        result = model_load_save._get_or_initialize_pg_collection(model_cfg)

        assert result is expected_pg_collection
        mock_parallel_state.initialize_model_parallel.assert_called_once_with(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=4,
            virtual_pipeline_model_parallel_size=2,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            gtp_remat_size=1,
            expert_gtp_remat_size=1,
        )
        mock_seed.assert_called_once_with(0)
        mock_pg_collection.use_mpu_process_groups.assert_called_once_with()

    @patch("megatron.core.tensor_parallel.model_parallel_cuda_manual_seed")
    @patch("megatron.bridge.training.model_load_save.torch.cuda.is_available", return_value=True)
    @patch("megatron.bridge.training.model_load_save.ProcessGroupCollection")
    @patch("megatron.bridge.training.model_load_save.parallel_state")
    def test_reuses_initialized_model_parallel_state(
        self,
        mock_parallel_state,
        mock_pg_collection,
        mock_cuda_available,
        mock_seed,
    ):
        """Do not reinitialize or reseed an existing MPU state."""
        model_cfg = Mock()
        expected_pg_collection = Mock()
        mock_parallel_state.is_initialized.return_value = True
        mock_pg_collection.use_mpu_process_groups.return_value = expected_pg_collection

        result = model_load_save._get_or_initialize_pg_collection(model_cfg)

        assert result is expected_pg_collection
        mock_parallel_state.initialize_model_parallel.assert_not_called()
        mock_seed.assert_not_called()
        mock_pg_collection.use_mpu_process_groups.assert_called_once_with()


class TestLoadMegatronModel:
    """Test load_megatron_model function."""

    @pytest.fixture(autouse=True)
    def no_modelopt_hooks(self, monkeypatch):
        """Mock configs read as restore_modelopt_state; the fallback skips their missing modelopt_state."""
        monkeypatch.setattr("megatron.bridge.training.post_training.checkpointing._modelopt_hooks", lambda: None)

    @patch("megatron.bridge.training.model_load_save.build_and_load_model")
    @patch("megatron.bridge.training.model_load_save.load_model_config")
    def test_dense_gtp_preserves_dense_topology_with_default_expert_tp(self, load_config, build_model):
        cfg = GPTModelProvider(num_layers=2, hidden_size=16, num_attention_heads=4)
        cfg.tensor_model_parallel_size = 2
        cfg.tensor_parallel_num_weight_shards = 4
        cfg.expert_tensor_parallel_size = 2
        load_config.return_value = (cfg, None)
        load_megatron_model(
            "/ckpt", mp_overrides={"tensor_model_parallel_size": 2, "tensor_parallel_num_weight_shards": 4}
        )
        build_model.assert_called_once()
        assert cfg.expert_tensor_parallel_size == 1

    def test_load_model_config_preserves_derived_gtp_sizes(self, tmp_path):
        from megatron.bridge.recipes.gpt import vanilla_gpt_pretrain_config
        from megatron.bridge.training.gtp import _get_checkpoint_weight_topology

        cfg = GPTModelProvider(num_layers=2, hidden_size=16, num_attention_heads=4)
        cfg.tensor_model_parallel_size = 2
        cfg.expert_tensor_parallel_size = 1
        cfg.gtp_weight_remat_size = 2
        cfg.expert_gtp_weight_remat_size = 4
        config = vanilla_gpt_pretrain_config()
        config.model = cfg
        config.to_yaml(str(tmp_path / "run_config.yaml"))
        loaded, _ = load_model_config(str(tmp_path))
        assert _get_checkpoint_weight_topology(loaded) == (2, 2, 1, 4)
        assert loaded.tensor_parallel_num_weight_shards == 4
        assert loaded.expert_tensor_parallel_num_weight_shards == 4

    @patch("megatron.bridge.training.model_load_save.build_and_load_model")
    @patch("megatron.bridge.training.model_load_save.load_model_config")
    def test_plain_checkpoint_cannot_be_loaded_directly_into_gtp(self, load_config, build_model):
        cfg = GPTModelProvider(num_layers=2, hidden_size=16, num_attention_heads=2)
        load_config.return_value = (cfg, None)
        with pytest.raises(ValueError, match="Resharding a GTP checkpoint"):
            load_megatron_model("/ckpt", mp_overrides={"tensor_parallel_num_weight_shards": 2})
        build_model.assert_not_called()

    @pytest.mark.parametrize("preserve_gtp", [False, True])
    @patch("megatron.bridge.training.model_load_save.build_and_load_model")
    @patch("megatron.bridge.training.model_load_save.load_model_config")
    def test_gtp_checkpoint_requires_matching_weight_topology(self, load_config, build_model, preserve_gtp):
        cfg = Mock()
        cfg.tensor_model_parallel_size = 1
        cfg.expert_tensor_parallel_size = 1
        cfg.tensor_parallel_num_weight_shards = 2
        cfg.gtp_weight_remat_size = 1  # Derived field has not been finalized after deserialization.
        cfg.expert_gtp_weight_remat_size = 1
        load_config.return_value = (cfg, None)
        if preserve_gtp:
            load_megatron_model("/ckpt", mp_overrides={"tensor_parallel_num_weight_shards": 2})
            build_model.assert_called_once()
        else:
            with pytest.raises(ValueError, match="Resharding a GTP checkpoint"):
                load_megatron_model("/ckpt")
            build_model.assert_not_called()

    @pytest.mark.parametrize("path", ["provider", "checkpoint"])
    def test_dropless_inference_finalizes_saved_paged_stash(self, path):
        from megatron.bridge.inference.text_generation import (
            _apply_provider_parallelism,
            _megatron_checkpoint_overrides,
        )

        provider = GPTModelProvider(
            num_layers=2,
            hidden_size=16,
            num_attention_heads=2,
            num_moe_experts=2,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
            moe_use_grouped_tensor=True,
            moe_grouped_gemm=True,
            moe_expert_rank_capacity_factor=1.5,
            moe_paged_stash=True,
            # Paged stash on the non-op-fuser GroupedTensor path requires fused SwiGLU.
            gated_linear_unit=True,
            activation_func=F.silu,
            bias_activation_fusion=True,
        )
        provider.finalize()
        kwargs = dict(
            tp=1,
            pp=1,
            ep=2,
            etp=1,
            sequence_parallel=False,
            dtype=torch.bfloat16,
            attention_backend=None,
            inference_moe_token_dispatcher_type=None,
        )
        if path == "provider":
            _apply_provider_parallelism(provider, cache_mla_latents=None, **kwargs)
            provider.finalize()
        else:
            overrides = _megatron_checkpoint_overrides(provider, **kwargs)

            def finalize_before_build(checkpoint_path, model_cfg, *args, **build_kwargs):
                model_cfg.finalize()
                return []

            with (
                patch.object(model_load_save, "load_model_config", return_value=(provider, None)),
                patch.object(model_load_save, "build_and_load_model", side_effect=finalize_before_build),
            ):
                load_megatron_model("/checkpoint", mp_overrides=overrides)

        assert provider.moe_expert_rank_capacity_factor is None
        assert provider.moe_paged_stash is False
        assert provider.moe_token_dispatcher_type == "flex"
        assert provider.moe_flex_dispatcher_backend == "hybridep"

    @pytest.mark.parametrize("dropless", [False, True])
    @pytest.mark.parametrize("forced_bias", [None, 0.0, 0.5, -0.5])
    @patch("megatron.bridge.training.model_load_save.build_and_load_model")
    @patch("megatron.bridge.training.model_load_save.load_model_config")
    def test_explicit_dropless_load_preserves_hybridep(
        self, mock_load_model_config, mock_build_and_load_model, dropless, forced_bias
    ):
        cfg = GPTModelProvider(num_layers=2, hidden_size=16, num_attention_heads=2)
        cfg.moe_token_dispatcher_type = "flex"
        cfg.moe_flex_dispatcher_backend = "hybridep"
        cfg.moe_expert_capacity_factor = 1.1
        cfg.moe_expert_rank_capacity_factor = 1.5
        cfg.moe_hybridep_pad_uneven_dispatch_inputs = False
        cfg.moe_pad_expert_input_to_capacity = True
        cfg.moe_router_force_load_balancing = True
        assert hasattr(cfg, "moe_router_force_biased")
        cfg.moe_router_force_biased = forced_bias
        mock_load_model_config.return_value = (cfg, None)
        overrides = {"expert_model_parallel_size": 8}
        if dropless:
            overrides.update(
                moe_expert_capacity_factor=None,
                moe_expert_rank_capacity_factor=None,
                moe_hybridep_pad_uneven_dispatch_inputs=True,
                moe_pad_expert_input_to_capacity=False,
                moe_router_force_load_balancing=False,
                moe_router_force_biased=None,
            )

        load_megatron_model("/ckpt", mp_overrides=overrides)

        built_config = mock_build_and_load_model.call_args.args[1]
        assert built_config.moe_token_dispatcher_type == "flex"
        assert built_config.moe_flex_dispatcher_backend == "hybridep"
        assert built_config.moe_expert_capacity_factor == (None if dropless else 1.1)
        assert built_config.moe_expert_rank_capacity_factor == (None if dropless else 1.5)
        assert built_config.moe_hybridep_pad_uneven_dispatch_inputs is dropless
        assert built_config.moe_pad_expert_input_to_capacity is (not dropless)
        assert built_config.moe_router_force_load_balancing is (not dropless)
        assert built_config.moe_router_force_biased == (None if dropless else forced_bias)

    @pytest.mark.parametrize(
        ("expert_parallel_size", "expected_dispatcher", "expected_overlap"),
        [(1, "allgather", False), (2, "flex", True)],
    )
    def test_single_rank_flex_fallback_disables_shared_expert_overlap(
        self, expert_parallel_size, expected_dispatcher, expected_overlap
    ):
        """Single-rank loads replace flex with allgather, which does not support shared-expert overlap."""
        provider = GPTModelProvider(
            num_layers=2,
            hidden_size=16,
            num_attention_heads=2,
            num_moe_experts=2,
            moe_shared_expert_intermediate_size=16,
            moe_shared_expert_overlap=True,
            moe_token_dispatcher_type="flex",
            moe_flex_dispatcher_backend="hybridep",
        )

        def finalize_before_build(checkpoint_path, model_cfg, *args, **build_kwargs):
            model_cfg.finalize()
            return []

        with (
            patch.object(model_load_save, "load_model_config", return_value=(provider, None)),
            patch.object(model_load_save, "build_and_load_model", side_effect=finalize_before_build),
        ):
            load_megatron_model("/checkpoint", mp_overrides={"expert_model_parallel_size": expert_parallel_size})

        assert provider.moe_token_dispatcher_type == expected_dispatcher
        assert provider.moe_shared_expert_overlap is expected_overlap

    def test_load_model_config_preserves_finalized_pipeline_layout(self, tmp_path):
        """Verify native checkpoints retain a finalized custom pipeline layout."""
        provider = GPTModelProvider(num_layers=2, hidden_size=16, num_attention_heads=2)
        provider.pipeline_model_parallel_size = 2
        provider.pipeline_model_parallel_layout = [["embedding", "decoder"], ["decoder", "loss"]]
        provider.finalize()

        assert isinstance(provider.pipeline_model_parallel_layout, PipelineParallelLayerLayout)
        expected_layout = provider.pipeline_model_parallel_layout.input_data

        config = ConfigContainer(
            model=provider,
            train=None,
            optimizer=None,
            scheduler=None,
            dataset=None,
            logger=None,
            tokenizer=None,
            checkpoint=None,
        )
        config.to_yaml(str(tmp_path / "run_config.yaml"))

        loaded_provider, _ = load_model_config(str(tmp_path))

        assert loaded_provider.pipeline_model_parallel_layout == expected_layout

    def test_load_model_config_preserves_finalized_builder_pipeline_layout(self, tmp_path):
        """Verify builder-backed checkpoints retain a finalized custom pipeline layout."""
        model_config = BridgeGPTModelConfig(
            transformer=BridgeTransformerConfig(
                num_layers=2,
                hidden_size=16,
                num_attention_heads=2,
                pipeline_model_parallel_size=2,
                pipeline_model_parallel_layout=[["embedding", "decoder"], ["decoder", "loss"]],
            ),
            vocab_size=128,
        )
        model_config.finalize()

        assert isinstance(model_config.pipeline_model_parallel_layout, PipelineParallelLayerLayout)
        expected_layout = model_config.pipeline_model_parallel_layout.input_data

        config = ConfigContainer(
            model=model_config,
            train=None,
            optimizer=None,
            scheduler=None,
            dataset=None,
            logger=None,
            tokenizer=None,
            checkpoint=None,
        )
        config.to_yaml(str(tmp_path / "run_config.yaml"))

        loaded_model_config, _ = load_model_config(str(tmp_path))

        assert isinstance(loaded_model_config, BridgeGPTModelConfig)
        assert loaded_model_config.pipeline_model_parallel_layout == expected_layout
        loaded_model_config.finalize()
        assert loaded_model_config.pipeline_model_parallel_layout.input_data == expected_layout

    def test_read_saved_builder_model_targets(self, tmp_path):
        """The checkpoint target scan preserves serialized builder model targets."""
        model = GPTModelConfig(
            transformer=TransformerConfig(
                num_layers=2,
                hidden_size=128,
                num_attention_heads=4,
                ffn_hidden_size=256,
                use_cpu_initialization=True,
            ),
            vocab_size=256,
        )
        config = ConfigContainer(
            model=model,
            train=None,
            optimizer=None,
            scheduler=None,
            dataset=None,
            logger=None,
            tokenizer=None,
            checkpoint=None,
        )
        config.to_yaml(str(tmp_path / "run_config.yaml"))

        loaded = read_run_config(str(tmp_path / "run_config.yaml"))

        assert loaded["model"]["_target_"] == f"{GPTModelConfig.__module__}.{GPTModelConfig.__qualname__}"
        assert loaded["model"]["transformer"]["_target_"] == (
            f"{TransformerConfig.__module__}.{TransformerConfig.__qualname__}"
        )
        assert loaded["model"]["transformer"]["hidden_size"] == 128

    def test_load_model_config_preserves_finalized_hybrid_pipeline_layout(self, tmp_path):
        """Verify builder-backed Hybrid checkpoints retain a finalized custom pipeline layout."""
        model_config = BridgeHybridModelConfig(
            transformer=BridgeTransformerConfig(
                num_layers=4,
                hidden_size=16,
                num_attention_heads=2,
                pipeline_model_parallel_size=2,
                pipeline_model_parallel_layout=[["embedding", "decoder", "decoder"], ["decoder", "decoder", "loss"]],
            ),
            hybrid_layer_pattern="*-|*-",
            vocab_size=128,
        )
        model_config.finalize()

        assert isinstance(model_config.pipeline_model_parallel_layout, PipelineParallelLayerLayout)
        expected_layout = model_config.pipeline_model_parallel_layout.input_data

        config = ConfigContainer(
            model=model_config,
            train=None,
            optimizer=None,
            scheduler=None,
            dataset=None,
            logger=None,
            tokenizer=None,
            checkpoint=None,
        )
        config.to_yaml(str(tmp_path / "run_config.yaml"))

        loaded_model_config, _ = load_model_config(str(tmp_path))

        assert isinstance(loaded_model_config, BridgeHybridModelConfig)
        assert loaded_model_config.pipeline_model_parallel_layout == expected_layout
        assert loaded_model_config.hybrid_layer_pattern == "*-|*-"
        loaded_model_config.finalize()
        assert loaded_model_config.pipeline_model_parallel_layout.input_data == expected_layout

    @pytest.mark.parametrize(
        "target",
        [
            "transformers.dynamic_module_utils.get_class_from_dynamic_module",
            "transformers.models.auto.AutoTokenizer.from_pretrained",
            "transformers.dynamic_module_utils.get_class_in_module",
        ],
        ids=["dynamic-class", "auto-tokenizer-alias", "direct-module-class"],
    )
    def test_load_model_config_rejects_reported_unsafe_targets(self, tmp_path, target):
        """The real checkpoint entrypoint rejects all three reported target paths."""
        (tmp_path / "run_config.yaml").write_text(yaml.safe_dump({"model": {"_target_": target}}))

        with pytest.raises(InstantiationException, match="bypass target validation"):
            load_model_config(str(tmp_path))

    @pytest.mark.parametrize("call_target", [False, True], ids=["reference", "call"])
    def test_load_model_config_rejects_nested_allowlist_mutator_alias(self, tmp_path, monkeypatch, call_target):
        """Reject references and calls to the shared allowlist's disable method."""
        disable_called = Mock()

        @wraps(type(target_allowlist).disable)
        def record_disable(self):
            disable_called(self)

        monkeypatch.setattr(type(target_allowlist), "disable", record_disable)
        model = {
            "_target_": "torch.nn.Identity",
            "nested": {"_target_": "megatron.training.config.target_allowlist.disable", "_call_": call_target},
        }
        (tmp_path / "run_config.yaml").write_text(yaml.safe_dump({"model": model}))
        was_enabled = target_allowlist.enabled
        allowed_prefixes = target_allowlist.allowed_prefixes
        allowed_exact = target_allowlist.allowed_exact

        with pytest.raises(InstantiationException, match="bypass target validation"):
            load_model_config(str(tmp_path))

        disable_called.assert_not_called()
        assert target_allowlist.enabled == was_enabled
        assert target_allowlist.allowed_prefixes == allowed_prefixes
        assert target_allowlist.allowed_exact == allowed_exact

    @pytest.mark.parametrize(
        "pipeline_layout",
        [None, [["embedding", "decoder"], ["decoder", "loss"]]],
        ids=["plain", "flexible"],
    )
    @patch("megatron.bridge.training.model_load_save.build_and_load_model")
    @patch("megatron.bridge.training.model_load_save.load_model_config")
    def test_default_load_builds_all_layers_on_one_rank(
        self, mock_load_model_config, mock_build_and_load_model, pipeline_layout
    ):
        """Verify default loading removes saved pipeline-stage ownership."""
        provider = GPTModelProvider(
            num_layers=2,
            hidden_size=16,
            num_attention_heads=2,
            pipeline_model_parallel_size=2,
            pipeline_model_parallel_layout=pipeline_layout,
        )
        mock_load_model_config.return_value = (provider, None)

        def _built_layer_count(checkpoint_path, model_cfg, *args):
            model_cfg.finalize()
            if model_cfg.pipeline_model_parallel_layout is None:
                return model_cfg.num_layers
            return model_cfg.pipeline_model_parallel_layout.get_num_layers_to_build(vp_stage=None, pp_rank=0)

        mock_build_and_load_model.side_effect = _built_layer_count

        built_layer_count = load_megatron_model("/ckpt")

        assert built_layer_count == provider.num_layers

    @pytest.mark.parametrize(
        ("mp_overrides", "expect_saved_layout"),
        [
            ({"pipeline_model_parallel_size": 2}, True),
            ({"pipeline_model_parallel_size": 4}, False),
            (
                {
                    "pipeline_model_parallel_size": 2,
                    "pipeline_model_parallel_layout": None,
                },
                False,
            ),
        ],
        ids=["same-pp", "changed-pp", "explicit-clear"],
    )
    @patch("megatron.bridge.training.model_load_save.build_and_load_model")
    @patch("megatron.bridge.training.model_load_save.load_model_config")
    def test_pipeline_override_does_not_reuse_incompatible_saved_layout(
        self,
        mock_load_model_config,
        mock_build_and_load_model,
        mp_overrides,
        expect_saved_layout,
    ):
        """A saved PP layout is retained only for a compatible requested topology."""
        provider = GPTModelProvider(
            num_layers=4,
            hidden_size=16,
            num_attention_heads=2,
            pipeline_model_parallel_size=2,
            pipeline_model_parallel_layout=[
                ["embedding", "decoder", "decoder"],
                ["decoder", "decoder", "loss"],
            ],
        )
        mock_load_model_config.return_value = (provider, None)

        def _finalized_layout(checkpoint_path, model_cfg, *args):
            model_cfg.finalize()
            return model_cfg.pipeline_model_parallel_layout

        mock_build_and_load_model.side_effect = _finalized_layout

        result = load_megatron_model("/ckpt", mp_overrides=mp_overrides)

        if expect_saved_layout:
            assert isinstance(result, PipelineParallelLayerLayout)
        else:
            assert result is None

    @patch("megatron.bridge.training.model_load_save._get_or_initialize_pg_collection")
    @patch("megatron.bridge.training.model_load_save.temporary_distributed_context")
    @patch("megatron.bridge.training.checkpointing._load_model_weights_from_checkpoint")
    @patch("megatron.bridge.utils.instantiate_utils.instantiate")
    @patch("megatron.bridge.training.checkpointing.read_run_config")
    @patch("megatron.bridge.training.checkpointing.get_checkpoint_run_config_filename")
    @patch("megatron.bridge.training.model_load_save.megatron_cpu_init_context")
    @patch("megatron.bridge.training.model_load_save.dist")
    def test_load_mbridge_saved_model(
        self,
        mock_dist,
        mock_cpu_context,
        mock_run_config_fname,
        mock_run_config,
        mock_instantiate,
        mock_load_weights,
        mock_temp_dist,
        mock_get_pg_collection,
    ):
        # Setup mocks
        mock_dist.is_available.return_value = False
        mock_dist.is_initialized.return_value = False

        mock_run_cfg_dict = {"model": {"tensor_model_parallel_size": 1}}
        mock_run_config.return_value = mock_run_cfg_dict

        mock_model = Mock()
        mock_model_cfg = Mock(spec=ModelProviderMixin)
        mock_model_cfg.params_dtype = torch.float32
        mock_model_cfg.bf16 = True
        mock_model_cfg.fp16 = False
        mock_model_cfg.provide_distributed_model.return_value = [mock_model]
        mock_model_cfg.use_cpu_initialization = False

        mock_instantiate.return_value = mock_model_cfg
        expected_pg_collection = Mock()
        mock_get_pg_collection.return_value = expected_pg_collection
        expected_result = {"layer.weight": torch.randn(2, 2)}
        mock_load_weights.return_value = expected_result

        with tempfile.TemporaryDirectory() as ckpt_path:
            config_file = Path(ckpt_path) / "run_config.yaml"
            config_file.touch()
            result = load_megatron_model(ckpt_path, return_state_dict=True, use_cpu_init=True)

        assert isinstance(result, dict)
        assert result == expected_result
        mock_run_config_fname.assert_called_once_with(ckpt_path)
        mock_run_config.assert_called_once()
        mock_instantiate.assert_called_once_with(mock_run_cfg_dict["model"])
        mock_cpu_context.assert_called_once()
        mock_get_pg_collection.assert_called_once_with(mock_model_cfg)
        mock_model_cfg.provide_distributed_model.assert_called_once_with(
            wrap_with_ddp=False,
            use_cpu_initialization=True,
            pg_collection=expected_pg_collection,
        )
        mock_load_weights.assert_called_once_with(ckpt_path, [mock_model], return_state_dict=True)
        assert mock_model_cfg.params_dtype == torch.bfloat16

        result = load_megatron_model(ckpt_path, return_state_dict=False, use_cpu_init=True)
        assert result == [mock_model]
        mock_load_weights.assert_called_with(ckpt_path, [mock_model], return_state_dict=False)

    @patch("megatron.bridge.training.model_load_save._get_or_initialize_pg_collection")
    @patch("megatron.bridge.training.model_load_save.temporary_distributed_context")
    @patch("megatron.bridge.training.checkpointing._load_model_weights_from_checkpoint")
    @patch("megatron.bridge.training.checkpointing.read_run_config")
    @patch("megatron.bridge.training.checkpointing.get_checkpoint_run_config_filename")
    @patch("megatron.bridge.training.model_load_save.megatron_cpu_init_context")
    @patch("megatron.bridge.training.model_load_save.dist")
    @patch("megatron.bridge.training.model_load_save.ModelConfig.from_dict")
    def test_load_mbridge_saved_model_config(
        self,
        mock_from_dict,
        mock_dist,
        mock_cpu_context,
        mock_run_config_fname,
        mock_run_config,
        mock_load_weights,
        mock_temp_dist,
        mock_get_pg_collection,
    ):
        """Test loading a model when config yaml contains a serialized ModelConfig instance."""
        # Setup mocks
        mock_dist.is_available.return_value = False
        mock_dist.is_initialized.return_value = False

        mock_run_cfg_dict = {
            "model": {"tensor_model_parallel_size": 1, "_builder_": "import.path.to.SomeModelBuilder"}
        }
        mock_run_config.return_value = mock_run_cfg_dict

        mock_model = Mock()

        # Create a mock that passes isinstance(mock_model_cfg, ModelConfig) check
        mock_model_cfg = Mock(spec=GPTModelConfig)
        mock_model_cfg.params_dtype = torch.float32
        mock_model_cfg.bf16 = True
        mock_model_cfg.fp16 = False
        mock_model_cfg.use_cpu_initialization = False
        mock_model_cfg.finalize = Mock()

        # Setup the builder chain: get_builder_cls() returns a class, calling it returns a builder
        mock_builder = Mock()
        mock_builder.build_distributed_models.return_value = [mock_model]
        mock_builder_cls = Mock(return_value=mock_builder)
        mock_model_cfg.get_builder_cls = Mock(return_value=mock_builder_cls)

        mock_from_dict.return_value = mock_model_cfg

        mock_mpu_pgs = Mock()
        mock_get_pg_collection.return_value = mock_mpu_pgs

        expected_result = {"layer.weight": torch.randn(2, 2)}
        mock_load_weights.return_value = expected_result

        with tempfile.TemporaryDirectory() as ckpt_path:
            config_file = Path(ckpt_path) / "run_config.yaml"
            config_file.touch()
            result = load_megatron_model(ckpt_path, return_state_dict=True, use_cpu_init=True)

        assert isinstance(result, dict)
        assert result == expected_result
        mock_run_config_fname.assert_called_once_with(ckpt_path)
        mock_run_config.assert_called_once()
        mock_from_dict.assert_called_once_with(mock_run_cfg_dict["model"])
        mock_cpu_context.assert_called_once()
        mock_model_cfg.finalize.assert_called_once()
        mock_model_cfg.get_builder_cls.assert_called_once()
        mock_get_pg_collection.assert_called_once_with(mock_model_cfg)
        mock_builder_cls.assert_called_once_with(mock_model_cfg)
        # The shared builder helper supplies the FP32-preserving mixed-precision wrapper.
        mock_builder.build_distributed_models.assert_called_once_with(
            pg_collection=mock_mpu_pgs,
            wrap_with_ddp=False,
            mixed_precision_wrapper=ANY,
        )
        mock_load_weights.assert_called_once_with(ckpt_path, [mock_model], return_state_dict=True)
        assert mock_model_cfg.params_dtype == torch.bfloat16

        result = load_megatron_model(ckpt_path, return_state_dict=False, use_cpu_init=True)
        assert result == [mock_model]
        mock_load_weights.assert_called_with(ckpt_path, [mock_model], return_state_dict=False)

    @patch("megatron.bridge.training.model_load_save._get_or_initialize_pg_collection")
    @patch("megatron.bridge.training.checkpointing._load_model_weights_from_checkpoint")
    @patch("megatron.bridge.training.checkpointing.read_run_config")
    @patch("megatron.bridge.training.checkpointing.get_checkpoint_run_config_filename")
    @patch("megatron.bridge.training.model_load_save.ModelConfig.from_dict")
    def test_gpu_load_of_cpu_imported_builder_config_builds_on_gpu(
        self,
        mock_from_dict,
        mock_run_config_fname,
        mock_run_config,
        mock_load_weights,
        mock_get_pg_collection,
        tmp_path,
    ):
        """A builder config saved by a CPU import must not make a GPU load build on CPU."""
        mock_run_config_fname.return_value = tmp_path / "run_config.yaml"
        mock_run_config.return_value = {
            "model": {"tensor_model_parallel_size": 1, "_builder_": "import.path.to.SomeModelBuilder"}
        }

        mock_model = Mock()
        mock_model_cfg = Mock(spec=GPTModelConfig)
        mock_model_cfg.params_dtype = torch.float32
        mock_model_cfg.bf16 = False
        mock_model_cfg.fp16 = False
        # A CPU import saves this flag in the checkpoint's builder config.
        mock_model_cfg.use_cpu_initialization = True
        mock_model_cfg.finalize = Mock()
        cpu_init_at_build = []
        mock_builder = Mock()
        mock_builder.build_distributed_models.side_effect = lambda *args, **kwargs: (
            cpu_init_at_build.append(mock_model_cfg.use_cpu_initialization) or [mock_model]
        )
        mock_model_cfg.get_builder_cls.return_value = Mock(return_value=mock_builder)
        mock_from_dict.return_value = mock_model_cfg
        (tmp_path / "run_config.yaml").touch()

        result = load_megatron_model(tmp_path, use_cpu_init=False, skip_temp_dist_context=True)

        assert result == [mock_model]
        assert cpu_init_at_build == [False]

    @patch("megatron.bridge.training.checkpointing._load_model_weights_from_checkpoint")
    @patch("megatron.bridge.training.checkpointing.read_run_config")
    @patch("megatron.bridge.training.checkpointing.get_checkpoint_run_config_filename")
    @patch("megatron.bridge.training.model_load_save.ModelConfig.from_dict")
    def test_load_builder_config_initializes_model_parallel_with_existing_default_group(
        self,
        mock_from_dict,
        mock_run_config_fname,
        mock_run_config,
        mock_load_weights,
        tmp_path,
    ):
        """Load a builder checkpoint when the caller owns only the default process group."""
        mock_run_config_fname.return_value = tmp_path / "run_config.yaml"
        mock_run_config.return_value = {
            "model": {"tensor_model_parallel_size": 1, "_builder_": "import.path.to.SomeModelBuilder"}
        }

        mock_model = Mock()
        mock_model_cfg = Mock(spec=GPTModelConfig)
        mock_model_cfg.params_dtype = torch.float32
        mock_model_cfg.bf16 = False
        mock_model_cfg.fp16 = False
        mock_model_cfg.use_cpu_initialization = False
        mock_model_cfg.finalize = Mock()
        mock_builder = Mock()
        mock_builder.build_distributed_models.return_value = [mock_model]
        mock_model_cfg.get_builder_cls.return_value = Mock(return_value=mock_builder)
        mock_from_dict.return_value = mock_model_cfg

        (tmp_path / "run_config.yaml").touch()
        rendezvous = tmp_path / "gloo_rendezvous"
        dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=0, world_size=1)
        try:
            assert not parallel_state.is_initialized()

            result = load_megatron_model(tmp_path, use_cpu_init=True)

            assert result == [mock_model]
            assert parallel_state.is_initialized()
            mock_builder.build_distributed_models.assert_called_once()
            mock_load_weights.assert_called_once_with(tmp_path, [mock_model], return_state_dict=False)
        finally:
            if parallel_state.is_initialized():
                parallel_state.destroy_model_parallel()
            dist.destroy_process_group()

    @pytest.mark.parametrize("model_type", ["gpt", "hybrid", "mamba", "resnet"])
    @patch("megatron.bridge.training.model_load_save.temporary_distributed_context")
    @patch("megatron.bridge.training.mlm_compat.model._hybrid_provider")
    @patch("megatron.bridge.training.mlm_compat.model._gpt_provider")
    @patch("megatron.bridge.training.mlm_compat.model._get_model")
    @patch("megatron.bridge.training.checkpointing._load_model_weights_from_checkpoint")
    @patch("megatron.bridge.training.mlm_compat.arguments._transformer_config_from_args")
    @patch("megatron.bridge.training.mlm_compat.arguments._load_args_from_checkpoint")
    @patch("megatron.bridge.training.model_load_save.build_tokenizer")
    @patch("megatron.bridge.training.mlm_compat.arguments._tokenizer_config_from_args")
    @patch("megatron.bridge.training.model_load_save.megatron_cpu_init_context")
    @patch("megatron.bridge.training.model_load_save.dist")
    def test_load_mlm_saved_model(
        self,
        mock_dist,
        mock_cpu_context,
        mock_tokenizer_config_from_args,
        mock_build_tokenizer,
        mock_load_args,
        mock_transformer_cfg,
        mock_load_weights,
        mock_get_model,
        mock_gpt_provider,
        mock_hybrid_provider,
        mock_temp_dist,
        model_type,
    ):
        # Setup mocks
        mock_dist.is_available.return_value = False
        mock_dist.is_initialized.return_value = False

        ckpt_path = "/path/to/mock/dist_checkpoint"
        mock_args = Mock()
        mock_args.vocab_size = 32000  # Add vocab_size for padded vocab calculation
        mock_args.make_vocab_size_divisible_by = 128  # Add for padded vocab calculation
        mock_args.tensor_model_parallel_size = 1  # Add for padded vocab calculation
        mock_load_args.return_value = mock_args

        # Setup tokenizer mocks for MLM compat path
        mock_tokenizer_cfg = Mock()
        mock_tokenizer_config_from_args.return_value = mock_tokenizer_cfg

        mock_tokenizer = Mock()
        mock_tokenizer.vocab_size = 32000  # Unpadded vocab size for calculate_padded_vocab_size
        mock_build_tokenizer.return_value = mock_tokenizer

        mock_model = Mock()
        mock_model_cfg = Mock()
        mock_model_cfg.params_dtype = torch.float32
        mock_model_cfg.bf16 = True
        mock_model_cfg.fp16 = False
        mock_model_cfg.use_cpu_initialization = False
        mock_model_cfg.make_vocab_size_divisible_by = 128  # Add for padded vocab calculation
        mock_model_cfg.tensor_model_parallel_size = 1  # Add for padded vocab calculation
        mock_provider = None
        if model_type == "gpt":
            mock_provider = mock_gpt_provider
        elif model_type in ("hybrid", "mamba"):
            mock_provider = mock_hybrid_provider
        mock_get_model.return_value = [mock_model]

        mock_transformer_cfg.return_value = mock_model_cfg
        expected_result = {"layer.weight": torch.randn(2, 2)}
        mock_load_weights.return_value = expected_result

        if model_type in ("gpt", "hybrid", "mamba"):
            result = load_megatron_model(ckpt_path, model_type=model_type, return_state_dict=True, use_cpu_init=True)

            assert isinstance(result, dict)
            assert result == expected_result
            mock_load_args.assert_called_once_with(ckpt_path)
            mock_transformer_cfg.assert_called_once_with(mock_args)
            mock_tokenizer_config_from_args.assert_called_once_with(mock_args)
            mock_build_tokenizer.assert_called_once_with(mock_tokenizer_cfg)
            # Verify padded vocab size was calculated and set
            assert mock_args.padded_vocab_size == 32000  # 32000 is already divisible by 128, so no padding
            mock_cpu_context.assert_called_once()
            mock_get_model.assert_called_once_with(mock_args, mock_provider, mock_model_cfg)
            mock_load_weights.assert_called_once_with(ckpt_path, [mock_model], return_state_dict=True)
            assert mock_model_cfg.params_dtype == torch.bfloat16

            result = load_megatron_model(ckpt_path, model_type=model_type, return_state_dict=False, use_cpu_init=True)
            assert result == [mock_model]
            mock_load_weights.assert_called_with(ckpt_path, [mock_model], return_state_dict=False)
        else:
            with pytest.raises(AssertionError, match=f"model type {model_type} not supported."):
                load_megatron_model(ckpt_path, model_type=model_type, return_state_dict=True, use_cpu_init=True)

    @patch("megatron.bridge.training.model_load_save._get_or_initialize_pg_collection")
    @patch("megatron.bridge.training.model_load_save.temporary_distributed_context")
    @patch("megatron.bridge.training.checkpointing._load_model_weights_from_checkpoint")
    @patch("megatron.bridge.utils.instantiate_utils.instantiate")
    @patch("megatron.bridge.training.checkpointing.read_run_config")
    @patch("megatron.bridge.training.checkpointing.get_checkpoint_run_config_filename")
    @patch("megatron.bridge.training.model_load_save.megatron_cpu_init_context")
    @patch("megatron.bridge.training.model_load_save.dist")
    def test_load_megatron_model_skip_temp_dist_context(
        self,
        mock_dist,
        mock_cpu_context,
        mock_run_config_fname,
        mock_run_config,
        mock_instantiate,
        mock_load_weights,
        mock_temp_dist,
        mock_get_pg_collection,
    ):
        """Test loading model when distributed is already initialized."""

        # Setup mocks
        mock_dist.is_available.return_value = True
        mock_dist.is_initialized.return_value = True

        mock_run_cfg_dict = {"model": {"tensor_model_parallel_size": 1}}
        mock_run_config.return_value = mock_run_cfg_dict

        mock_model = Mock()
        mock_model_cfg = Mock(spec=ModelProviderMixin)
        mock_model_cfg.params_dtype = torch.bfloat16
        mock_model_cfg.bf16 = True
        mock_model_cfg.fp16 = False
        mock_model_cfg.provide_distributed_model.return_value = mock_model
        mock_model_cfg.use_cpu_initialization = False

        mock_instantiate.return_value = mock_model_cfg
        mock_get_pg_collection.return_value = Mock()

        with tempfile.TemporaryDirectory() as ckpt_path:
            config_file = Path(ckpt_path) / "run_config.yaml"
            config_file.touch()
            result = load_megatron_model(ckpt_path, use_cpu_init=True)

        assert result == mock_model
        mock_temp_dist.assert_not_called()

    @patch("megatron.bridge.training.model_load_save._get_or_initialize_pg_collection")
    @patch("megatron.bridge.training.model_load_save.temporary_distributed_context")
    @patch("megatron.bridge.training.post_training.checkpointing.load_modelopt_state")
    @patch("megatron.bridge.training.post_training.checkpointing.has_modelopt_state")
    @patch("megatron.bridge.training.checkpointing._load_model_weights_from_checkpoint")
    @patch("megatron.bridge.utils.instantiate_utils.instantiate")
    @patch("megatron.bridge.training.checkpointing.read_run_config")
    @patch("megatron.bridge.training.checkpointing.get_checkpoint_run_config_filename")
    @patch("megatron.bridge.training.model_load_save.megatron_cpu_init_context")
    @patch("megatron.bridge.training.model_load_save.dist")
    def test_load_mbridge_saved_model_with_modelopt_state(
        self,
        mock_dist,
        mock_cpu_context,
        mock_run_config_fname,
        mock_run_config,
        mock_instantiate,
        mock_load_weights,
        mock_has_modelopt_state,
        mock_load_modelopt_state,
        mock_temp_dist,
        mock_get_pg_collection,
    ):
        """Test loading model when modelopt state exists and model supports it."""
        # Setup mocks
        mock_dist.is_available.return_value = False
        mock_dist.is_initialized.return_value = False

        mock_run_cfg_dict = {"model": {"tensor_model_parallel_size": 1}}
        mock_run_config.return_value = mock_run_cfg_dict

        mock_model = Mock()
        mock_model_cfg = Mock(spec=ModelProviderMixin)
        mock_model_cfg.params_dtype = torch.float32
        mock_model_cfg.bf16 = True
        mock_model_cfg.fp16 = False
        mock_model_cfg.provide_distributed_model.return_value = [mock_model]
        mock_model_cfg.use_cpu_initialization = False
        mock_model_cfg.restore_modelopt_state = False  # Initially False

        mock_instantiate.return_value = mock_model_cfg
        mock_get_pg_collection.return_value = Mock()
        expected_result = {"layer.weight": torch.randn(2, 2)}
        mock_load_weights.return_value = expected_result

        # Mock modelopt state exists
        mock_has_modelopt_state.return_value = True

        with tempfile.TemporaryDirectory() as ckpt_path:
            config_file = Path(ckpt_path) / "run_config.yaml"
            config_file.touch()
            result = load_megatron_model(ckpt_path, return_state_dict=True, use_cpu_init=True)

        # Verify modelopt state was detected and set
        mock_has_modelopt_state.assert_called_once_with(ckpt_path)
        assert mock_model_cfg.restore_modelopt_state is True

        # Verify modelopt state was loaded
        mock_load_modelopt_state.assert_called_once_with([mock_model], ckpt_path)

        assert isinstance(result, dict)
        assert result == expected_result

    @patch("megatron.bridge.training.model_load_save.temporary_distributed_context")
    @patch("megatron.bridge.training.post_training.checkpointing.load_modelopt_state")
    @patch("megatron.bridge.training.post_training.checkpointing.has_modelopt_state")
    @patch("megatron.bridge.training.checkpointing._load_model_weights_from_checkpoint")
    @patch("megatron.bridge.training.mlm_compat.model._get_model")
    @patch("megatron.bridge.training.model_load_save.build_tokenizer")
    @patch("megatron.bridge.training.mlm_compat.arguments._transformer_config_from_args")
    @patch("megatron.bridge.training.mlm_compat.arguments._load_args_from_checkpoint")
    @patch("megatron.bridge.training.model_load_save.file_exists")
    @patch("megatron.bridge.training.model_load_save.megatron_cpu_init_context")
    @patch("megatron.bridge.training.model_load_save.dist")
    def test_load_mlm_saved_model_without_modelopt_support(
        self,
        mock_dist,
        mock_cpu_context,
        mock_file_exists,
        mock_load_args,
        mock_transformer_config,
        mock_build_tokenizer,
        mock_get_model,
        mock_load_weights,
        mock_has_modelopt_state,
        mock_load_modelopt_state,
        mock_temp_dist,
    ):
        """Test loading MLM model when modelopt state exists but TransformerConfig doesn't support it."""
        # Setup mocks
        mock_dist.is_available.return_value = False
        mock_dist.is_initialized.return_value = False

        # Mock file_exists to return False for run_config (MLM checkpoint)
        mock_file_exists.return_value = False

        # Mock MLM args loading
        mock_args = Mock()
        mock_args.make_vocab_size_divisible_by = 128
        mock_load_args.return_value = mock_args

        # Create a TransformerConfig mock (doesn't have restore_modelopt_state)
        from megatron.bridge.models.transformer_config import TransformerConfig

        mock_model_cfg = Mock(spec=TransformerConfig)
        mock_model_cfg.params_dtype = torch.float32
        mock_model_cfg.bf16 = True
        mock_model_cfg.fp16 = False
        mock_model_cfg.use_cpu_initialization = False
        mock_model_cfg.tensor_model_parallel_size = 1

        mock_transformer_config.return_value = mock_model_cfg

        # Mock tokenizer creation
        mock_tokenizer = Mock()
        mock_tokenizer.vocab_size = 50000  # Set a realistic vocab size
        mock_build_tokenizer.return_value = mock_tokenizer

        # Mock model creation
        mock_model = Mock()
        mock_get_model.return_value = [mock_model]

        expected_result = {"layer.weight": torch.randn(2, 2)}
        mock_load_weights.return_value = expected_result

        # Mock modelopt state exists
        mock_has_modelopt_state.return_value = True

        with tempfile.TemporaryDirectory() as ckpt_path:
            result = load_megatron_model(ckpt_path, model_type="gpt", return_state_dict=True, use_cpu_init=True)

        # Verify modelopt state was detected but not set (no attribute on TransformerConfig)
        mock_has_modelopt_state.assert_called_once_with(ckpt_path)
        # TransformerConfig doesn't have restore_modelopt_state, so hasattr returns False
        assert not hasattr(mock_model_cfg, "restore_modelopt_state")

        # Verify modelopt state was NOT loaded (getattr returns False for missing attribute)
        mock_load_modelopt_state.assert_not_called()

        assert isinstance(result, dict)
        assert result == expected_result

    @patch("megatron.bridge.training.model_load_save.build_and_load_model")
    @patch("megatron.bridge.training.model_load_save.load_model_config")
    def test_load_megatron_model_resets_defaults(self, mock_load_model_config, mock_build_and_load):
        """Verify single-GPU default resets are applied before building the model."""
        # Prepare a config object with non-default values that should be reset
        cfg = Mock()
        cfg.tensor_model_parallel_size = 8
        cfg.tensor_parallel_num_weight_shards = 8
        cfg.expert_tensor_parallel_num_weight_shards = 2
        cfg.gtp_weight_remat_size = 1
        cfg.expert_gtp_weight_remat_size = 1
        cfg.pipeline_model_parallel_size = 4
        cfg.context_parallel_size = 2
        cfg.expert_model_parallel_size = 2
        cfg.expert_tensor_parallel_size = 2
        cfg.sequence_parallel = True
        cfg.virtual_pipeline_model_parallel_size = 2
        cfg.hierarchical_context_parallel_sizes = [2, 2]

        mock_load_model_config.return_value = (cfg, None)
        sentinel = object()
        mock_build_and_load.return_value = sentinel

        result = load_megatron_model("/ckpt", model_type=None, return_state_dict=False, use_cpu_init=True)

        # Ensure build_and_load_model was called and returned
        assert result is sentinel

        # After resets (no overrides), the following should hold
        assert cfg.tensor_model_parallel_size == 1
        assert cfg.tensor_parallel_num_weight_shards is None
        assert cfg.expert_tensor_parallel_num_weight_shards is None
        assert cfg.gtp_weight_remat_size == 1
        assert cfg.expert_gtp_weight_remat_size == 1
        assert cfg.pipeline_model_parallel_size == 1
        assert cfg.context_parallel_size == 1
        assert cfg.expert_model_parallel_size == 1
        assert cfg.expert_tensor_parallel_size == 1
        assert cfg.sequence_parallel is False
        assert cfg.virtual_pipeline_model_parallel_size is None
        assert cfg.hierarchical_context_parallel_sizes is None

    @patch("megatron.bridge.training.model_load_save.build_and_load_model")
    @patch("megatron.bridge.training.model_load_save.load_model_config")
    def test_load_megatron_model_disables_cuda_graphs_for_hybrid_configs(
        self, mock_load_model_config, mock_build_and_load
    ):
        """Verify hybrid single-rank loads disable training-only CUDA graph settings."""
        cfg = SimpleNamespace(
            tensor_model_parallel_size=8,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=8,
            expert_tensor_parallel_size=1,
            sequence_parallel=True,
            virtual_pipeline_model_parallel_size=None,
            hierarchical_context_parallel_sizes=None,
            is_hybrid_model=True,
            hybrid_layer_pattern="MEME|ME",
            cuda_graph_impl="transformer_engine",
            cuda_graph_scope=["attn", "mamba"],
            enable_cuda_graph=True,
            external_cuda_graph=True,
        )

        mock_load_model_config.return_value = (cfg, None)
        mock_build_and_load.return_value = Mock()

        load_megatron_model("/ckpt")

        assert cfg.hybrid_layer_pattern == "MEMEME"
        assert cfg.cuda_graph_impl == "none"
        assert cfg.cuda_graph_scope == []
        assert cfg.enable_cuda_graph is False
        assert cfg.external_cuda_graph is False

    @patch("megatron.bridge.training.model_load_save.build_and_load_model")
    @patch("megatron.bridge.training.model_load_save.load_model_config")
    def test_load_megatron_model_preserves_cuda_graphs_for_non_hybrid_configs(
        self, mock_load_model_config, mock_build_and_load
    ):
        """Verify non-hybrid configs keep their CUDA graph settings."""
        cfg = SimpleNamespace(
            tensor_model_parallel_size=8,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            sequence_parallel=True,
            virtual_pipeline_model_parallel_size=None,
            hierarchical_context_parallel_sizes=None,
            is_hybrid_model=False,
            hybrid_layer_pattern=None,
            cuda_graph_impl="transformer_engine",
            cuda_graph_scope=["attn"],
            enable_cuda_graph=False,
            external_cuda_graph=False,
        )

        mock_load_model_config.return_value = (cfg, None)
        mock_build_and_load.return_value = Mock()

        load_megatron_model("/ckpt")

        assert cfg.cuda_graph_impl == "transformer_engine"
        assert cfg.cuda_graph_scope == ["attn"]
        assert cfg.enable_cuda_graph is False
        assert cfg.external_cuda_graph is False

    @pytest.mark.parametrize("preserve_gtp", [False, True], ids=["plain_tp_resharding", "same_gtp_topology"])
    @patch("megatron.bridge.training.model_load_save.build_and_load_model")
    @patch("megatron.bridge.training.model_load_save.load_model_config")
    def test_load_megatron_model_applies_overrides(self, mock_load_model_config, mock_build_and_load, preserve_gtp):
        """Apply valid plain TP resharding or topology-preserving GTP overrides."""
        cfg = Mock()
        cfg.tensor_model_parallel_size = 2 if preserve_gtp else 1
        cfg.tensor_parallel_num_weight_shards = 4 if preserve_gtp else 1
        cfg.expert_tensor_parallel_num_weight_shards = 2 if preserve_gtp else 1
        cfg.gtp_weight_remat_size = 1
        cfg.expert_gtp_weight_remat_size = 1
        cfg.pipeline_model_parallel_size = 1
        cfg.context_parallel_size = 1
        cfg.expert_model_parallel_size = 1
        cfg.expert_tensor_parallel_size = 1
        cfg.sequence_parallel = False
        cfg.virtual_pipeline_model_parallel_size = None
        cfg.hierarchical_context_parallel_sizes = None

        mock_load_model_config.return_value = (cfg, None)
        mock_build_and_load.return_value = Mock()

        overrides = {
            "tensor_model_parallel_size": 2,
            "tensor_parallel_num_weight_shards": 4 if preserve_gtp else 2,
            "expert_tensor_parallel_num_weight_shards": 2 if preserve_gtp else 1,
            "pipeline_model_parallel_size": 3,
            "sequence_parallel": True,
            "virtual_pipeline_model_parallel_size": 4,
        }

        _ = load_megatron_model("/ckpt", mp_overrides=overrides)

        mock_build_and_load.assert_called_once()
        assert cfg.tensor_model_parallel_size == 2
        assert cfg.tensor_parallel_num_weight_shards == overrides["tensor_parallel_num_weight_shards"]
        assert cfg.expert_tensor_parallel_num_weight_shards == overrides["expert_tensor_parallel_num_weight_shards"]
        assert cfg.pipeline_model_parallel_size == 3
        assert cfg.sequence_parallel is True
        assert cfg.virtual_pipeline_model_parallel_size == 4


class TestBuilderCheckpointConfigRetention:
    """Builder config ownership across standalone load and save."""

    @pytest.mark.unit
    @pytest.mark.parametrize("wrapped", [False, True])
    @pytest.mark.parametrize("num_chunks", [1, 2])
    def test_load_builder_model_can_be_saved(self, tmp_path, wrapped, num_chunks):
        """Loading retains the reconstructable config on every returned model chunk."""
        model_config = BridgeGPTModelConfig(
            transformer=TransformerConfig(
                num_layers=2,
                hidden_size=16,
                num_attention_heads=2,
                use_cpu_initialization=True,
            ),
            vocab_size=64,
            seq_length=128,
            share_embeddings_and_output_weights=False,
        )
        chunks = []
        for _ in range(num_chunks):
            module = torch.nn.Linear(16, 16)
            module.config = model_config.transformer
            if wrapped:
                wrapper = torch.nn.Module()
                wrapper.module = module
                module = wrapper
            chunks.append(module)
        builder = Mock()
        builder.build_distributed_models.return_value = chunks

        with (
            patch.object(model_load_save, "load_model_config", return_value=(model_config, None)),
            patch.object(model_load_save, "_get_or_initialize_pg_collection"),
            patch.object(type(model_config), "get_builder_cls", return_value=Mock(return_value=builder)),
            patch("megatron.bridge.training.post_training.checkpointing.has_modelopt_state", return_value=False),
            patch("megatron.bridge.training.checkpointing._load_model_weights_from_checkpoint") as load_weights,
        ):
            models = load_megatron_model("/checkpoint", use_cpu_init=True, skip_temp_dist_context=True)

        assert models is chunks
        load_weights.assert_called_once_with("/checkpoint", models, return_state_dict=False)

        def save_config(**kwargs):
            # Exercise the real config serializer; distributed tensor I/O is mocked.
            kwargs["state"].cfg.to_yaml(str(tmp_path / "run_config.yaml"))

        with patch.object(model_load_save, "save_checkpoint", side_effect=save_config) as save_checkpoint:
            save_megatron_model(models, str(tmp_path))

        save_checkpoint.assert_called_once()
        assert save_checkpoint.call_args.kwargs["model"] is models
        for model in models:
            assert model.model_config is model_config
            inner_model = model.module if wrapped else model
            assert inner_model.config is model_config.transformer
        reloaded_config, _ = load_model_config(str(tmp_path))
        assert type(reloaded_config) is type(model_config)
        assert reloaded_config.get_builder_cls() is model_config.get_builder_cls()
        assert reloaded_config.vocab_size == 64
        assert reloaded_config.seq_length == 128
        assert reloaded_config.share_embeddings_and_output_weights is False
        assert reloaded_config.transformer.hidden_size == 16
        assert reloaded_config.transformer.attention_backend is model_config.transformer.attention_backend


class TestSaveMegatronModel:
    """Test save_megatron_model function.

    Most tests use low_memory_save=False to exercise save_checkpoint integration
    without mocking the incremental state-dict processing machinery.
    """

    def test_low_memory_save_omits_rng_collection(self):
        """Low-memory conversion saves must not initialize CUDA for disabled RNG state."""

        class MockModelConfig(ModelProviderMixin, Mock):
            def provide(self, pre_process=None, post_process=None, vp_stage=None):
                return Mock()

            def finalize(self) -> None:
                pass

        mock_model = Mock()
        mock_model.named_parameters.return_value = []
        mock_model.parameters.return_value = []
        mock_pg_collection = Mock()

        with (
            tempfile.TemporaryDirectory() as temp_dir,
            patch(
                "megatron.bridge.training.model_load_save.get_model_config",
                return_value=MockModelConfig(),
            ),
            patch(
                "megatron.bridge.training.utils.pg_utils.get_pg_collection",
                return_value=mock_pg_collection,
            ),
            patch(
                "megatron.bridge.training.checkpointing.get_rng_state",
            ) as mock_get_rng_state,
            patch(
                "megatron.bridge.training.checkpointing._build_sharded_state_dict_metadata",
                return_value={},
            ),
            patch(
                "megatron.bridge.training.checkpointing.generate_state_dict",
                return_value={},
            ) as mock_generate_state_dict,
            patch("megatron.bridge.training.model_load_save.save_checkpoint"),
        ):
            save_megatron_model([mock_model], temp_dir, ckpt_format="torch_dist", low_memory_save=True)

        mock_get_rng_state.assert_not_called()
        assert mock_generate_state_dict.call_args.kwargs["rng_state"] is None

    @patch("megatron.bridge.training.model_load_save.save_checkpoint")
    @patch("megatron.bridge.training.model_load_save.get_model_config")
    @patch("megatron.bridge.training.model_load_save.GlobalState")
    @patch("megatron.bridge.training.model_load_save.ConfigContainer")
    @patch("megatron.bridge.training.model_load_save.OptimizerConfig")
    @patch("megatron.bridge.training.model_load_save.LoggerConfig")
    @patch("megatron.bridge.training.model_load_save.CheckpointConfig")
    def test_save_megatron_model(
        self,
        mock_ckpt_config,
        mock_logger_config,
        mock_opt_config,
        mock_config_container,
        mock_global_state,
        mock_get_model_config,
        mock_save_checkpoint,
    ):
        """Test saving megatron model."""
        # Setup mocks
        mock_model = Mock()

        class MockModelConfig(ModelProviderMixin, Mock):
            def provide(self, pre_process=None, post_process=None, vp_stage=None):
                return Mock()

            def finalize(self) -> None:
                pass

        mock_model_config = MockModelConfig()
        mock_get_model_config.return_value = mock_model_config

        mock_state = Mock()
        mock_global_state.return_value = mock_state

        # Test
        with tempfile.TemporaryDirectory() as temp_dir:
            save_megatron_model([mock_model], temp_dir, ckpt_format="torch_dist", low_memory_save=False)

        # Assertions
        mock_get_model_config.assert_called_once_with(mock_model)
        mock_global_state.assert_called_once()
        mock_save_checkpoint.assert_called_once_with(
            state=mock_state,
            model=[mock_model],
            optimizer=None,
            opt_param_scheduler=None,
            num_floating_point_operations_so_far=0,
            checkpointing_context=None,
            callback_manager=None,
        )

    @patch("megatron.training.checkpointing.save_tokenizer_assets")
    @patch("megatron.bridge.training.model_load_save.save_checkpoint")
    @patch("megatron.bridge.training.model_load_save.get_model_config")
    @patch("megatron.bridge.training.model_load_save.GlobalState")
    @patch("megatron.bridge.training.model_load_save.ConfigContainer")
    @patch("megatron.bridge.training.model_load_save.OptimizerConfig")
    @patch("megatron.bridge.training.model_load_save.LoggerConfig")
    @patch("megatron.bridge.training.model_load_save.CheckpointConfig")
    def test_save_megatron_model_accepts_builder_config(
        self,
        mock_ckpt_config,
        mock_logger_config,
        mock_opt_config,
        mock_config_container,
        mock_global_state,
        mock_get_model_config,
        mock_save_checkpoint,
        mock_save_tokenizer_assets,
    ):
        """Builder-backed checkpoints serialize the complete outer model config."""
        mock_model = Mock()
        model_config = Mock(spec=ModelConfig)
        model_config.transformer = SimpleNamespace(use_cpu_initialization=True)
        mock_model.model_config = model_config
        mock_state = Mock()
        mock_global_state.return_value = mock_state

        save_megatron_model([mock_model], "/checkpoint", low_memory_save=False)

        mock_get_model_config.assert_not_called()
        assert mock_config_container.call_args.kwargs["model"] is model_config
        save_kwargs = mock_save_checkpoint.call_args.kwargs
        assert save_kwargs["state"] is mock_state
        assert save_kwargs["model"] == [mock_model]
        assert isinstance(
            save_kwargs["checkpointing_context"]["save_strategy"],
            model_load_save._CpuTorchDistSaveShardedStrategy,
        )

    @patch("megatron.training.checkpointing.save_tokenizer_assets")
    @patch("megatron.bridge.training.checkpointing.get_checkpoint_name")
    @patch("megatron.bridge.training.model_load_save.build_tokenizer")
    @patch("megatron.bridge.training.model_load_save.save_checkpoint")
    @patch("megatron.bridge.training.model_load_save.get_model_config")
    @patch("megatron.bridge.training.model_load_save.GlobalState")
    @patch("megatron.bridge.training.model_load_save.ConfigContainer")
    @patch("megatron.bridge.training.model_load_save.OptimizerConfig")
    @patch("megatron.bridge.training.model_load_save.LoggerConfig")
    @patch("megatron.bridge.training.model_load_save.CheckpointConfig")
    def test_save_megatron_model_with_tokenizer(
        self,
        mock_ckpt_config,
        mock_logger_config,
        mock_opt_config,
        mock_config_container,
        mock_global_state,
        mock_get_model_config,
        mock_save_checkpoint,
        mock_build_tokenizer,
        mock_get_checkpoint_name,
        mock_save_tokenizer_assets,
    ):
        """Test saving megatron model with tokenizer configuration."""
        # Setup mocks
        mock_model = Mock()

        class MockModelConfig(ModelProviderMixin, Mock):
            def provide(self, pre_process=None, post_process=None, vp_stage=None):
                return Mock()

            def finalize(self) -> None:
                pass

        mock_model_config = MockModelConfig()
        mock_get_model_config.return_value = mock_model_config

        mock_state = Mock()
        mock_global_state.return_value = mock_state

        # Mock the ConfigContainer to capture tokenizer config
        mock_container_instance = Mock()
        mock_config_container.return_value = mock_container_instance

        # Mock tokenizer building
        mock_tokenizer = Mock()
        mock_build_tokenizer.return_value = mock_tokenizer
        mock_get_checkpoint_name.return_value = "/fake/checkpoint/iter_0000000"

        # Test with tokenizer path
        with tempfile.TemporaryDirectory() as temp_dir:
            save_megatron_model(
                [mock_model],
                temp_dir,
                ckpt_format="torch_dist",
                hf_tokenizer_path="meta-llama/Meta-Llama-3-8B",
                low_memory_save=False,
            )

        # Assertions
        mock_get_model_config.assert_called_once_with(mock_model)
        mock_global_state.assert_called_once()

        # Check that ConfigContainer was called with a tokenizer config
        mock_config_container.assert_called_once()
        call_kwargs = mock_config_container.call_args[1]
        assert "tokenizer" in call_kwargs
        tokenizer_config = call_kwargs["tokenizer"]
        assert tokenizer_config.tokenizer_type == "HuggingFaceTokenizer"
        assert tokenizer_config.tokenizer_model == "meta-llama/Meta-Llama-3-8B"
        assert tokenizer_config.vocab_size is None

        mock_save_checkpoint.assert_called_once_with(
            state=mock_state,
            model=[mock_model],
            optimizer=None,
            opt_param_scheduler=None,
            num_floating_point_operations_so_far=0,
            checkpointing_context=None,
            callback_manager=None,
        )

        # Verify tokenizer was built and saved
        mock_build_tokenizer.assert_called_once()
        mock_get_checkpoint_name.assert_called_once()
        mock_save_tokenizer_assets.assert_called_once_with(
            mock_tokenizer,
            tokenizer_config,
            "/fake/checkpoint/iter_0000000",
            raise_on_error=True,
        )

    @patch("megatron.bridge.training.checkpointing.save_tokenizer_assets")
    @patch("megatron.bridge.training.checkpointing.get_checkpoint_name")
    @patch("megatron.bridge.training.tokenizers.tokenizer.build_tokenizer")
    @patch("megatron.bridge.models.megatron_mimo.conversion.mimo_model_io.maybe_finalize_async_save")
    @patch("megatron.bridge.models.megatron_mimo.conversion.mimo_model_io.save_checkpoint")
    @patch("megatron.bridge.models.megatron_mimo.conversion.mimo_model_io.get_active_module_pg")
    @patch("megatron.bridge.models.megatron_mimo.conversion.mimo_model_io.GlobalState")
    @patch("megatron.bridge.models.megatron_mimo.conversion.mimo_model_io.ConfigContainer")
    @patch("megatron.bridge.models.megatron_mimo.conversion.mimo_model_io.OptimizerConfig")
    @patch("megatron.bridge.models.megatron_mimo.conversion.mimo_model_io.LoggerConfig")
    @patch("megatron.bridge.models.megatron_mimo.conversion.mimo_model_io.CheckpointConfig")
    def test_save_megatron_mimo_model_with_tokenizer(
        self,
        mock_ckpt_config,
        mock_logger_config,
        mock_opt_config,
        mock_config_container,
        mock_global_state,
        mock_get_active_module_pg,
        mock_save_checkpoint,
        mock_maybe_finalize_async_save,
        mock_build_tokenizer,
        mock_get_checkpoint_name,
        mock_save_tokenizer_assets,
    ):
        """Test saving a MegatronMIMO model with tokenizer configuration."""
        # Setup mocks
        mock_model = Mock()
        mock_infra = Mock()
        mock_provider = Mock()
        mock_provider.language_model_spec = Mock()
        mock_provider.modality_submodules_spec = {"images": Mock()}
        mock_provider.special_token_ids = {"image": 1}
        mock_provider._grids = {"images": (2, 2)}

        mock_get_active_module_pg.return_value = ("language", Mock())

        mock_state = Mock()
        mock_global_state.return_value = mock_state

        # Mock the ConfigContainer to capture tokenizer config
        mock_container_instance = Mock()
        mock_config_container.return_value = mock_container_instance

        # Mock tokenizer building
        mock_tokenizer = Mock()
        mock_build_tokenizer.return_value = mock_tokenizer
        mock_get_checkpoint_name.return_value = "/fake/checkpoint/iter_0000000"

        # Test with tokenizer path
        with tempfile.TemporaryDirectory() as temp_dir:
            save_megatron_mimo_model(
                mock_model,
                mock_infra,
                mock_provider,
                temp_dir,
                hf_tokenizer_path="meta-llama/Meta-Llama-3-8B",
                hf_tokenizer_kwargs={"trust_remote_code": True},
                ckpt_format="torch_dist",
            )

            # Assertions
            mock_get_active_module_pg.assert_called_once_with(mock_infra)
            mock_global_state.assert_called_once()

            # Check that ConfigContainer was called with a tokenizer config
            mock_config_container.assert_called_once()
            call_kwargs = mock_config_container.call_args[1]
            assert "tokenizer" in call_kwargs
            tokenizer_config = call_kwargs["tokenizer"]
            assert tokenizer_config.tokenizer_type == "HuggingFaceTokenizer"
            assert tokenizer_config.tokenizer_model == "meta-llama/Meta-Llama-3-8B"
            assert tokenizer_config.hf_tokenizer_kwargs == {"trust_remote_code": True}

            mock_save_checkpoint.assert_called_once_with(
                state=mock_state,
                model=[mock_model],
                optimizer=None,
                opt_param_scheduler=None,
                num_floating_point_operations_so_far=0,
                callback_manager=None,
                pg_collection=mock_get_active_module_pg.return_value[1],
                module_name="language",
            )

            # Verify tokenizer was built and saved
            mock_build_tokenizer.assert_called_once_with(tokenizer_config)
            mock_get_checkpoint_name.assert_called_once()

    @patch("megatron.bridge.training.model_load_save.save_checkpoint")
    @patch("megatron.bridge.training.model_load_save.get_model_config")
    @patch("megatron.bridge.training.model_load_save.GlobalState")
    @patch("megatron.bridge.training.model_load_save.ConfigContainer")
    @patch("megatron.bridge.training.model_load_save.OptimizerConfig")
    @patch("megatron.bridge.training.model_load_save.LoggerConfig")
    @patch("megatron.bridge.training.model_load_save.CheckpointConfig")
    def test_tokenizer_failure_does_not_publish_incomplete_checkpoint(
        self,
        mock_ckpt_config,
        mock_logger_config,
        mock_opt_config,
        mock_config_container,
        mock_global_state,
        mock_get_model_config,
        mock_save_checkpoint,
        tmp_path,
    ):
        """A failed tokenizer save must leave automatic resume on the previous checkpoint."""

        class MockModelConfig(ModelProviderMixin, Mock):
            def provide(self, pre_process=None, post_process=None, vp_stage=None):
                return Mock()

            def finalize(self) -> None:
                pass

        mock_get_model_config.return_value = MockModelConfig()
        mock_global_state.return_value = Mock()
        mock_config_container.return_value = Mock()

        latest_train_state = tmp_path / "latest_train_state.pt"
        latest_train_state.write_text("500")

        def publish_selector(**kwargs):
            latest_train_state.write_text("0")

        mock_save_checkpoint.side_effect = publish_selector

        tokenizer = Mock()
        tokenizer.save_pretrained.side_effect = OSError("tokenizer write failed")
        checkpoint_name = tmp_path / "iter_0000000"

        with (
            patch("megatron.bridge.training.model_load_save.build_tokenizer", return_value=tokenizer),
            patch(
                "megatron.bridge.training.checkpointing.get_checkpoint_name",
                return_value=str(checkpoint_name),
            ),
            pytest.raises(OSError, match="tokenizer write failed"),
        ):
            save_megatron_model(
                [Mock()],
                tmp_path,
                ckpt_format="torch_dist",
                hf_tokenizer_path="org/model",
                low_memory_save=False,
            )

        assert latest_train_state.read_text() == "500"

    @patch("megatron.bridge.training.model_load_save.save_checkpoint")
    @patch("megatron.bridge.training.model_load_save.get_model_config")
    @patch("megatron.bridge.training.model_load_save.GlobalState")
    @patch("megatron.bridge.training.model_load_save.ConfigContainer")
    @patch("megatron.bridge.training.model_load_save.OptimizerConfig")
    @patch("megatron.bridge.training.model_load_save.LoggerConfig")
    @patch("megatron.bridge.training.model_load_save.CheckpointConfig")
    def test_tokenizer_failure_stops_all_ranks_before_checkpoint_save(
        self,
        mock_ckpt_config,
        mock_logger_config,
        mock_opt_config,
        mock_config_container,
        mock_global_state,
        mock_get_model_config,
        mock_save_checkpoint,
        tmp_path,
    ):
        """Every rank must observe a tokenizer failure before entering checkpoint save."""

        class MockModelConfig(ModelProviderMixin, Mock):
            def provide(self, pre_process=None, post_process=None, vp_stage=None):
                return Mock()

            def finalize(self) -> None:
                pass

        mock_get_model_config.return_value = MockModelConfig()
        mock_global_state.return_value = Mock()
        mock_config_container.return_value = Mock()

        def gather_rank_zero_error(errors, local_error):
            assert local_error is None
            errors[:] = ["OSError: tokenizer write failed", None]

        with (
            patch("megatron.bridge.training.model_load_save.build_tokenizer", return_value=Mock()),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_rank", return_value=1),
            patch("torch.distributed.get_world_size", return_value=2),
            patch("torch.distributed.all_gather_object", side_effect=gather_rank_zero_error),
            pytest.raises(RuntimeError, match="tokenizer write failed"),
        ):
            save_megatron_model(
                [Mock()],
                tmp_path,
                ckpt_format="torch_dist",
                hf_tokenizer_path="org/model",
                low_memory_save=False,
            )

        mock_save_checkpoint.assert_not_called()

    @patch("megatron.bridge.training.model_load_save.save_checkpoint")
    @patch("megatron.bridge.training.model_load_save.get_model_config")
    @patch("megatron.bridge.training.model_load_save.GlobalState")
    @patch("megatron.bridge.training.model_load_save.ConfigContainer")
    @patch("megatron.bridge.training.model_load_save.OptimizerConfig")
    @patch("megatron.bridge.training.model_load_save.LoggerConfig")
    @patch("megatron.bridge.training.model_load_save.CheckpointConfig")
    def test_save_megatron_model_without_tokenizer(
        self,
        mock_ckpt_config,
        mock_logger_config,
        mock_opt_config,
        mock_config_container,
        mock_global_state,
        mock_get_model_config,
        mock_save_checkpoint,
    ):
        """Test saving megatron model without tokenizer configuration."""
        # Setup mocks
        mock_model = Mock()

        class MockModelConfig(ModelProviderMixin, Mock):
            def provide(self, pre_process=None, post_process=None, vp_stage=None):
                return Mock()

            def finalize(self) -> None:
                pass

        mock_model_config = MockModelConfig()
        mock_get_model_config.return_value = mock_model_config

        mock_state = Mock()
        mock_global_state.return_value = mock_state

        # Mock the ConfigContainer to capture tokenizer config
        mock_container_instance = Mock()
        mock_config_container.return_value = mock_container_instance

        # Test without tokenizer path (should be None)
        with tempfile.TemporaryDirectory() as temp_dir:
            save_megatron_model(
                [mock_model], temp_dir, ckpt_format="torch_dist", hf_tokenizer_path=None, low_memory_save=False
            )

        # Assertions
        mock_get_model_config.assert_called_once_with(mock_model)
        mock_global_state.assert_called_once()

        # Check that ConfigContainer was called with tokenizer=None
        mock_config_container.assert_called_once()
        call_kwargs = mock_config_container.call_args[1]
        assert "tokenizer" in call_kwargs
        assert call_kwargs["tokenizer"] is None

        mock_save_checkpoint.assert_called_once_with(
            state=mock_state,
            model=[mock_model],
            optimizer=None,
            opt_param_scheduler=None,
            num_floating_point_operations_so_far=0,
            checkpointing_context=None,
            callback_manager=None,
        )

    def test_low_memory_save_deinterleaves_expanded_glu_factory(self, tmp_path):
        """Low-memory save must persist canonical contiguous SwiGLU weights."""
        from megatron.core.dist_checkpointing.mapping import ShardedTensor, ShardedTensorFactory

        from megatron.bridge.training.checkpointing import _interleave_glu_tensor

        interleave_size = 2
        key = "decoder.layers.0.mlp.experts.linear_fc1.weight0"
        contiguous_weight = torch.arange(32, dtype=torch.float32).reshape(8, 4)
        runtime_weight = _interleave_glu_tensor(contiguous_weight, interleave_size)

        module = torch.nn.Module()
        module.register_parameter("linear_fc1_weight", torch.nn.Parameter(runtime_weight.clone()))
        models = [module]

        provider = GPTModelProvider(num_layers=1, hidden_size=8, num_attention_heads=1, gated_linear_unit=True)
        provider.moe_mlp_glu_interleave_size = interleave_size

        def build_factory(
            factory_key: str,
            data: torch.Tensor,
            replica_id: int,
            flattened_range: slice | None,
        ) -> list[ShardedTensor]:
            assert flattened_range is None
            return [
                ShardedTensor.from_rank_offsets(factory_key, chunk, replica_id=replica_id)
                for chunk in torch.chunk(data, 2, dim=0)
            ]

        factory = ShardedTensorFactory(
            key=key,
            data=module.linear_fc1_weight.data,
            build_fn=build_factory,
            merge_fn=lambda shards: torch.cat([shard.data for shard in shards], dim=0),
        )
        generated_state = {"model": {key: factory}}

        pg_collection = Mock()
        pg_collection.dp_cp = Mock()
        pg_collection.tp.rank.return_value = 0
        pg_collection.tp.size.return_value = 1
        pg_collection.pp.rank.return_value = 0
        pg_collection.pp.size.return_value = 1

        rerun_state_machine = Mock()
        rerun_state_machine.state_dict.return_value = {}
        captured_state = {}

        def capture_distributed_save(state_dict, *args, **kwargs):
            captured_state.update(state_dict)
            return None

        with (
            patch("megatron.bridge.training.model_load_save.get_model_config", return_value=provider),
            patch("megatron.bridge.training.checkpointing.generate_state_dict", return_value=generated_state),
            patch("megatron.bridge.training.checkpointing.get_rng_state", return_value=None),
            patch("megatron.bridge.training.checkpointing.get_rerun_state_machine", return_value=rerun_state_machine),
            patch("megatron.bridge.training.utils.pg_utils.get_pg_collection", return_value=pg_collection),
            patch(
                "megatron.bridge.training.checkpointing.dist_checkpointing.save", side_effect=capture_distributed_save
            ),
            patch("megatron.bridge.training.checkpointing.TorchDistSaveShardedStrategy", return_value=Mock()),
            patch("megatron.bridge.training.checkpointing.FullyParallelSaveStrategyWrapper", return_value=Mock()),
            patch("megatron.bridge.training.checkpointing.maybe_save_dataloader_state"),
            patch("megatron.bridge.training.checkpointing.ensure_directory_exists"),
            patch("megatron.bridge.training.checkpointing.fault_tolerance"),
            patch("megatron.bridge.training.checkpointing.is_empty_async_queue", return_value=True),
            patch("megatron.bridge.training.checkpointing.get_rank_safe", return_value=1),
            patch("megatron.bridge.training.checkpointing.is_last_rank", return_value=False),
            patch("megatron.bridge.training.checkpointing.print_rank_0"),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_rank", return_value=1),
            patch("torch.distributed.barrier"),
        ):
            save_megatron_model(models, tmp_path, low_memory_save=True)

        serialized_shards = captured_state["model"][key]
        serialized_weight = torch.cat([shard.data for shard in serialized_shards], dim=0)
        assert torch.equal(serialized_weight, contiguous_weight)


class TestDtypeFromStr:
    """Test dtype_from_str function."""

    @pytest.mark.parametrize(
        "dtype_str,expected",
        [
            ("float16", torch.float16),
            ("fp16", torch.float16),
            ("16", torch.float16),
            ("16-mixed", torch.float16),
            ("bfloat16", torch.bfloat16),
            ("bf16", torch.bfloat16),
            ("bf16-mixed", torch.bfloat16),
            ("float32", torch.float32),
            ("unknown", torch.float32),
            ("", torch.float32),
        ],
    )
    def test_dtype_from_str_valid_inputs(self, dtype_str, expected):
        """Test dtype conversion from string."""
        result = dtype_from_str(dtype_str)
        assert result == expected

    def test_dtype_from_str_invalid_type(self):
        """Test dtype conversion with non-string input."""
        with pytest.raises(TypeError, match="Expected str, got"):
            dtype_from_str(123)

    def test_dtype_from_str_none_input(self):
        """Test dtype conversion with None input."""
        with pytest.raises(TypeError, match="Expected str, got"):
            dtype_from_str(None)


class TestDtypeFromHf:
    """Test dtype_from_hf function."""

    def test_dtype_from_hf_torch_dtype_attribute(self):
        """Test extracting torch.dtype from HF config with torch.dtype attribute."""
        config = Mock()
        config.torch_dtype = torch.bfloat16

        result = dtype_from_hf(config)
        assert result == torch.bfloat16

    def test_dtype_from_hf_string_attribute(self):
        """Test extracting torch.dtype from HF config with string attribute."""
        config = Mock()
        config.torch_dtype = "fp16"

        result = dtype_from_hf(config)
        assert result == torch.float16

    def test_dtype_from_hf_missing_attribute(self):
        """Test error when HF config missing torch_dtype attribute."""
        config = Mock(spec=[])  # Mock with no attributes

        with pytest.raises(AttributeError, match="Expected config to have attr `torch_dtype`"):
            dtype_from_hf(config)

    def test_dtype_from_hf_invalid_type(self):
        """Test error when torch_dtype is neither string nor torch.dtype."""
        config = Mock()
        config.torch_dtype = 123

        with pytest.raises(ValueError, match="torch_dtype is not of type str/torch.dtype"):
            dtype_from_hf(config)


class TestLoadTokenizer:
    """Test load_tokenizer function."""

    @pytest.fixture
    def mock_tokenizer(self):
        """Mock a tokenizer from build_tokenizer."""

        mock_tokenizer = Mock()
        mock_tokenizer.vocab_size = 32000
        mock_tokenizer.eod_id = 0
        mock_tokenizer.eos_id = 1

        return mock_tokenizer

    def test_load_tokenizer_from_saved_yaml(self, tmp_path, mock_tokenizer):
        """The checkpoint target scan preserves ordinary tokenizer configs."""
        config = ConfigContainer(
            model=None,
            train=None,
            optimizer=None,
            scheduler=None,
            dataset=None,
            logger=None,
            tokenizer=TokenizerConfig(tokenizer_type="NullTokenizer", vocab_size=256),
            checkpoint=None,
        )
        config.to_yaml(str(tmp_path / "run_config.yaml"))

        with patch("megatron.bridge.training.model_load_save.build_tokenizer", return_value=mock_tokenizer) as build:
            loaded = load_tokenizer(str(tmp_path))

        assert loaded is mock_tokenizer
        assert isinstance(build.call_args.args[0], TokenizerConfig)

    @patch("megatron.bridge.training.model_load_save.build_tokenizer")
    @patch("megatron.bridge.utils.instantiate_utils.instantiate")
    @patch("megatron.bridge.training.checkpointing.read_run_config")
    def test_load_mbridge_saved_tokenizer(self, mock_read_cfg, mock_instantiate, mock_build_tokenizer, mock_tokenizer):
        """Test loading tokenizer config from Megatron Bridge-saved checkpoint."""

        # Setup mocks
        mock_run_cfg_dict = {
            "model": {"tensor_model_parallel_size": 1, "make_vocab_size_divisible_by": 128},
            "tokenizer": {},
        }
        mock_read_cfg.return_value = mock_run_cfg_dict

        mock_tokenizer_cfg = Mock()
        mock_tokenizer_cfg.vocab_size = 32000
        mock_instantiate.return_value = mock_tokenizer_cfg

        mock_build_tokenizer.return_value = mock_tokenizer

        with tempfile.TemporaryDirectory() as ckpt_path:
            config_file = Path(ckpt_path) / "run_config.yaml"
            config_file.touch()
            result = load_tokenizer(ckpt_path)

        assert result == mock_tokenizer
        mock_read_cfg.assert_called_once()
        mock_instantiate.assert_called_once_with({})
        mock_build_tokenizer.assert_called_once_with(mock_tokenizer_cfg)

    @patch("megatron.bridge.training.model_load_save.build_tokenizer")
    @patch("megatron.bridge.training.mlm_compat.arguments._tokenizer_config_from_args")
    @patch("megatron.bridge.training.mlm_compat.arguments._load_args_from_checkpoint")
    def test_load_mlm_saved_tokenizer(self, mock_load_args, mock_cfg_from_args, mock_build_tokenizer, mock_tokenizer):
        """Test loading tokenizer config from MegatronLM-saved checkpoint."""

        # Setup mocks
        mock_args = Mock()
        mock_args.tensor_model_parallel_size = 2
        mock_args.make_vocab_size_divisible_by = 256
        mock_load_args.return_value = mock_args

        mock_tokenizer_cfg = Mock()
        mock_tokenizer_cfg.vocab_size = 32000
        mock_cfg_from_args.return_value = mock_tokenizer_cfg

        mock_build_tokenizer.return_value = mock_tokenizer

        ckpt_path = "/path/to/mock/dist_checkpoint"
        result = load_tokenizer(ckpt_path)

        assert result == mock_tokenizer
        mock_load_args.assert_called_once_with(ckpt_path)
        mock_cfg_from_args.assert_called_once_with(mock_args)
        mock_build_tokenizer.assert_called_once_with(mock_tokenizer_cfg)

    @patch("megatron.bridge.training.model_load_save.build_tokenizer")
    @patch("megatron.bridge.utils.instantiate_utils.instantiate")
    @patch("megatron.bridge.training.checkpointing.read_run_config")
    def test_load_tokenizer_with_kwargs(self, mock_read_cfg, mock_instantiate, mock_build_tokenizer, mock_tokenizer):
        """Test loading tokenizer config and overriding."""
        # Setup mocks
        mock_run_cfg_dict = {
            "model": {"tensor_model_parallel_size": 1, "make_vocab_size_divisible_by": 128},
            "tokenizer": {},
        }
        mock_read_cfg.return_value = mock_run_cfg_dict

        mock_tokenizer_cfg = Mock(spec=TokenizerConfig)
        mock_tokenizer_cfg.vocab_size = 32000
        mock_tokenizer_cfg.tokenizer_model = "/path/to/tokenizer.model"
        mock_instantiate.return_value = mock_tokenizer_cfg

        mock_build_tokenizer.return_value = mock_tokenizer

        # test changing asset filepath
        new_asset_path = "/path/to/different/tokenizer.model"
        with tempfile.TemporaryDirectory() as ckpt_path:
            config_file = Path(ckpt_path) / "run_config.yaml"
            config_file.touch()
            _ = load_tokenizer(ckpt_path, tokenizer_model=new_asset_path)

            assert mock_tokenizer_cfg.tokenizer_model == new_asset_path

            # test setting tokenizer config fields used by MCore's padded vocab calculation
            _ = load_tokenizer(
                ckpt_path,
                tensor_model_parallel_size=2,
                make_vocab_size_divisible_by=256,
                rank=3,
            )

            assert mock_tokenizer_cfg.tensor_model_parallel_size == 2
            assert mock_tokenizer_cfg.make_vocab_size_divisible_by == 256
            assert mock_tokenizer_cfg.rank == 3

            # test setting attribute that doesn't exist
            with pytest.raises(
                AttributeError, match="Attempting to set a non-existent attribute 'invalid_tokenizer_kwarg'"
            ):
                load_tokenizer(ckpt_path, invalid_tokenizer_kwarg=True)

    @patch("megatron.bridge.training.model_load_save.build_tokenizer")
    @patch("megatron.bridge.utils.instantiate_utils.instantiate")
    @patch("megatron.bridge.training.checkpointing.read_run_config")
    def test_load_tokenizer_hf(self, mock_read_cfg, mock_instantiate, mock_build_tokenizer, mock_tokenizer):
        """Test loading HF tokenizers."""
        # Setup mocks
        mock_run_cfg_dict = {
            "model": {"tensor_model_parallel_size": 1, "make_vocab_size_divisible_by": 128},
            "tokenizer": {},
        }
        mock_read_cfg.return_value = mock_run_cfg_dict

        mock_tokenizer_cfg = Mock(spec=TokenizerConfig)
        mock_tokenizer_cfg.tokenizer_type = "HuggingFaceTokenizer"
        mock_tokenizer_cfg.tokenizer_model = Path()
        mock_instantiate.return_value = mock_tokenizer_cfg

        mock_build_tokenizer.return_value = mock_tokenizer

        # test if tokenizer_path is absolute
        with tempfile.TemporaryDirectory() as ckpt_path:
            config_file = Path(ckpt_path) / "run_config.yaml"
            config_file.touch()
            _ = load_tokenizer(ckpt_path)

            tokenizer_path = os.path.join(ckpt_path, "tokenizer")
            assert mock_tokenizer_cfg.tokenizer_model == Path(tokenizer_path)

    @patch("megatron.bridge.training.model_load_save.build_tokenizer")
    @patch("megatron.bridge.utils.instantiate_utils.instantiate")
    @patch("megatron.bridge.training.checkpointing.read_run_config")
    def test_load_tokenizer_rejects_checkpoint_trust_remote_code(
        self, mock_read_cfg, mock_instantiate, mock_build_tokenizer, mock_tokenizer
    ):
        """Test that checkpoint tokenizer config cannot authorize remote code."""
        mock_read_cfg.return_value = {"tokenizer": {}}
        mock_instantiate.return_value = TokenizerConfig(
            tokenizer_type="HuggingFaceTokenizer",
            tokenizer_model="attacker/tokenizer",
            hf_tokenizer_kwargs={"trust_remote_code": True},
        )
        mock_build_tokenizer.return_value = mock_tokenizer

        with tempfile.TemporaryDirectory() as ckpt_path:
            config_file = Path(ckpt_path) / "run_config.yaml"
            config_file.touch()
            with pytest.raises(ValueError, match="Checkpoint tokenizer config requested trust_remote_code=True"):
                load_tokenizer(ckpt_path)

        mock_build_tokenizer.assert_not_called()

    @patch("megatron.bridge.training.model_load_save.build_tokenizer")
    @patch("megatron.bridge.utils.instantiate_utils.instantiate")
    @patch("megatron.bridge.training.checkpointing.read_run_config")
    def test_load_tokenizer_allows_caller_trust_remote_code_override(
        self, mock_read_cfg, mock_instantiate, mock_build_tokenizer, mock_tokenizer
    ):
        """Test that callers can explicitly trust checkpoint tokenizer code."""
        mock_read_cfg.return_value = {"tokenizer": {}}
        mock_tokenizer_cfg = TokenizerConfig(
            tokenizer_type="HuggingFaceTokenizer",
            tokenizer_model="trusted/tokenizer",
            hf_tokenizer_kwargs={"trust_remote_code": True},
        )
        mock_instantiate.return_value = mock_tokenizer_cfg
        mock_build_tokenizer.return_value = mock_tokenizer

        with tempfile.TemporaryDirectory() as ckpt_path:
            config_file = Path(ckpt_path) / "run_config.yaml"
            config_file.touch()
            result = load_tokenizer(ckpt_path, trust_remote_code=True)

        assert result == mock_tokenizer
        assert mock_tokenizer_cfg.trust_remote_code is True
        mock_build_tokenizer.assert_called_once_with(mock_tokenizer_cfg)
