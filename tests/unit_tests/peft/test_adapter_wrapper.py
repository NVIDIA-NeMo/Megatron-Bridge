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

"""
Unit tests for base PEFT components.

Tests the AdapterWrapper base class and its functionality for wrapping
modules with adapters in Parameter-Efficient Fine-Tuning scenarios.
"""

import os
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

from megatron.bridge.peft.adapter_wrapper import AdapterWrapper
from megatron.bridge.peft.base import PEFT
from megatron.bridge.peft.lora_layers import LoRALinear


class MockLinear(nn.Module):
    """Mock linear module that returns tuples to test base_linear_forward."""

    def __init__(self, return_pattern="simple"):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(10, 10))
        self.bias = nn.Parameter(torch.randn(10))
        self.return_pattern = return_pattern

    def forward(self, x, *args, **kwargs):
        """Simulate different return patterns from Megatron linear layers."""
        output = torch.matmul(x, self.weight.t()) + self.bias

        if self.return_pattern == "simple":
            # Pattern 1: (out, None)
            return output, None
        elif self.return_pattern == "with_bias":
            # Pattern 2: (out, bias)
            return output, self.bias
        elif self.return_pattern == "with_layernorm":
            # Pattern 3: ((out, ln_out), None)
            layernorm_output = x + 0.1  # Simulate layernorm
            return (output, layernorm_output), None
        elif self.return_pattern == "full":
            # Pattern 4: (out, bias, ln_out)
            layernorm_output = x + 0.1
            return output, self.bias, layernorm_output


class ConcreteAdapterWrapper(AdapterWrapper):
    """Concrete implementation of AdapterWrapper for testing."""

    def forward(self, x, *args, **kwargs):
        """Simple forward implementation for testing."""
        linear_output, bias, layernorm_output = self.base_linear_forward(x, *args, **kwargs)
        adapter_output = self.adapter(layernorm_output)
        return linear_output + adapter_output, bias


class DummyPEFT(PEFT):
    """Minimal PEFT implementation for adapter enable/disable tests."""

    def transform(self, module: nn.Module, name=None, prefix=None) -> nn.Module:
        return module


class AdapterModel(nn.Module):
    """Model with a single LoRALinear adapter wrapper for testing."""

    def __init__(self, to_wrap: nn.Module, adapter: nn.Module) -> None:
        super().__init__()
        self.lora = LoRALinear(to_wrap, adapter)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.lora(x)
        return output


class MockParallelLinearAdapter(nn.Module):
    """Minimal ParallelLinearAdapter stand-in for sharded_state_dict tests."""

    def __init__(self, base_linear_name: str):
        super().__init__()
        self.base_linear_name = base_linear_name


class TestAdapterWrapper:
    """Test the AdapterWrapper base class."""

    @pytest.fixture
    def simple_adapter(self):
        """Create a simple adapter for testing."""
        return nn.Linear(10, 10)

    @pytest.fixture
    def mock_linear_simple(self):
        """Create a mock linear module with simple return pattern."""
        return MockLinear("simple")

    @pytest.fixture
    def mock_linear_bias(self):
        """Create a mock linear module that returns bias."""
        return MockLinear("with_bias")

    @pytest.fixture
    def mock_linear_layernorm(self):
        """Create a mock linear module that returns layernorm output."""
        return MockLinear("with_layernorm")

    @pytest.fixture
    def mock_linear_full(self):
        """Create a mock linear module that returns full pattern."""
        return MockLinear("full")

    def test_adapter_wrapper_init(self, mock_linear_simple, simple_adapter):
        """Test AdapterWrapper initialization."""
        wrapper = ConcreteAdapterWrapper(mock_linear_simple, simple_adapter)

        assert wrapper.to_wrap is mock_linear_simple
        assert wrapper.adapter is simple_adapter
        assert isinstance(wrapper, nn.Module)

    @pytest.mark.parametrize("gather_output", [True, False, None])
    def test_gather_output_mirrors_wrapped_layer(self, mock_linear_simple, simple_adapter, gather_output):
        """GPTModel reads output_layer.gather_output; a wrapper relays the base value.

        A wrapped layer without the attribute is not tensor-parallel, so it reports True.
        """
        if gather_output is not None:
            mock_linear_simple.gather_output = gather_output
        wrapper = ConcreteAdapterWrapper(mock_linear_simple, simple_adapter)

        assert wrapper.gather_output is (True if gather_output is None else gather_output)

    @pytest.mark.parametrize("sequence_parallel", [True, False, None])
    def test_sequence_parallel_mirrors_wrapped_layer(self, mock_linear_simple, simple_adapter, sequence_parallel):
        """GPTModel and HybridModel read and toggle output_layer.sequence_parallel."""
        if sequence_parallel is not None:
            mock_linear_simple.sequence_parallel = sequence_parallel
        wrapper = ConcreteAdapterWrapper(mock_linear_simple, simple_adapter)

        assert wrapper.sequence_parallel is (False if sequence_parallel is None else sequence_parallel)

        wrapper.sequence_parallel = False
        assert mock_linear_simple.sequence_parallel is False
        assert wrapper.sequence_parallel is False

        wrapper.sequence_parallel = True
        assert mock_linear_simple.sequence_parallel is True
        assert wrapper.sequence_parallel is True

    def test_lora_output_layer_dynamic_last_token_inference_restores_sequence_parallel(self):
        """Dynamic last-token inference toggles sequence_parallel without double-gathering the adapter."""
        from megatron.core.inference.utils import InferenceMode
        from megatron.core.models.gpt.gpt_model import GPTModel

        from megatron.bridge.peft.utils import ParallelLinearAdapter
        from tests.unit_tests.peft.test_utils import MockModelParallelConfig, make_mock_pg_collection

        hidden_size = 8
        vocab_size = 6
        lora_dim = 4
        observed_base_sp: list[bool] = []

        # Simulate TP=2 sequence-parallel gather (doubles sequence dim 0).
        def fake_sp_gather(tensor: torch.Tensor, group=None) -> torch.Tensor:
            return torch.cat([tensor, tensor + 1.0], dim=0)

        class FakeSPOutputLayer(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(
                    torch.arange(vocab_size * hidden_size, dtype=torch.float32).reshape(vocab_size, hidden_size) * 0.05
                )
                self.gather_output = False
                self.sequence_parallel = True

            def forward(self, x: torch.Tensor, *args, **kwargs) -> tuple[torch.Tensor, None]:
                observed_base_sp.append(self.sequence_parallel)
                if self.sequence_parallel:
                    x = fake_sp_gather(x)
                return torch.matmul(x, self.weight.t()), None

        config = MockModelParallelConfig()
        config.sequence_parallel = True
        config.tensor_model_parallel_size = 2
        pg_collection = make_mock_pg_collection(tp_size=2)

        lora_in_weight = torch.arange(lora_dim * hidden_size, dtype=torch.float32).reshape(lora_dim, hidden_size) * 0.1
        lora_out_weight = torch.arange(vocab_size * lora_dim, dtype=torch.float32).reshape(vocab_size, lora_dim) * 0.1
        mock_linear_in = Mock(side_effect=lambda x: (torch.matmul(x, lora_in_weight.t()), None))
        mock_linear_in.weight = nn.Parameter(lora_in_weight)
        mock_linear_out = Mock(side_effect=lambda x: (torch.matmul(x, lora_out_weight.t()), None))
        mock_linear_out.weight = nn.Parameter(lora_out_weight)

        with (
            patch("megatron.bridge.peft.utils.ColumnParallelLinear", side_effect=[mock_linear_in, mock_linear_out]),
            patch("megatron.bridge.peft.utils.RowParallelLinear"),
        ):
            adapter = ParallelLinearAdapter(
                in_features=hidden_size,
                out_features=vocab_size,
                dim=lora_dim,
                base_linear_name="output_layer",
                activation="identity",
                alpha=lora_dim,
                input_is_parallel=False,
                model_parallel_config=config,
                disable_sequence_parallel_comm=False,
                pg_collection=pg_collection,
            )

        base_output_layer = FakeSPOutputLayer()
        wrapped_output_layer = LoRALinear(base_output_layer, adapter)

        inference_context = SimpleNamespace(
            config=SimpleNamespace(materialize_only_last_token_logits=True),
            num_speculative_tokens=0,
            is_static_batching=lambda: False,
            is_dynamic_batching=lambda: True,
            last_token_logits=lambda x: x[:, [1, 3], :].squeeze(0),
        )
        model = SimpleNamespace(
            share_embeddings_and_output_weights=False,
            post_process=True,
            config=SimpleNamespace(mtp_num_layers=None, config_logger_dir=""),
            pg_collection=pg_collection,
            lm_head_can_emit_fp32=False,
            output_layer=wrapped_output_layer,
            _scale_logits=lambda logits: logits,
        )

        sharded_hidden_states = torch.arange(2 * hidden_size, dtype=torch.float32).reshape(2, 1, hidden_size) * 0.25

        with (
            patch.object(InferenceMode, "is_active", return_value=True),
            patch(
                "megatron.core.models.gpt.gpt_model.gather_from_sequence_parallel_region",
                side_effect=fake_sp_gather,
            ) as mock_model_gather,
            patch(
                "megatron.bridge.peft.utils.gather_from_sequence_parallel_region",
                side_effect=fake_sp_gather,
            ) as mock_adapter_gather,
        ):
            logits = GPTModel._postprocess(
                model,
                hidden_states=sharded_hidden_states,
                input_ids=None,
                position_ids=None,
                labels=None,
                rotary_pos_emb=None,
                rotary_pos_cos=None,
                rotary_pos_sin=None,
                runtime_gather_output=True,
                inference_context=inference_context,
            )

            # Base sequence_parallel was cleared during output projection and restored after.
            assert observed_base_sp == [False]
            assert wrapped_output_layer.sequence_parallel is True
            assert base_output_layer.sequence_parallel is True
            assert adapter.disable_sequence_parallel_comm is False

            # Only _postprocess gathered; the adapter did not double-gather last-token hidden states.
            mock_model_gather.assert_called_once()
            mock_adapter_gather.assert_not_called()

            gathered = fake_sp_gather(sharded_hidden_states)
            last_tokens = gathered[[1, 3]]
            expected_base = torch.matmul(last_tokens, base_output_layer.weight.t())
            expected_adapter = torch.matmul(torch.matmul(last_tokens, lora_in_weight.t()), lora_out_weight.t())
            expected_logits = (expected_base + expected_adapter).transpose(0, 1).contiguous()
            torch.testing.assert_close(logits, expected_logits)
            assert not torch.allclose(logits, expected_base.transpose(0, 1).contiguous())

            # Once sequence_parallel is restored to True, normal forwards gather through the adapter again.
            sp_output, _ = wrapped_output_layer(sharded_hidden_states)
            assert observed_base_sp == [False, True]
            mock_adapter_gather.assert_called_once()
            assert sp_output.shape == (4, 1, vocab_size)

    def test_base_linear_forward_simple(self, mock_linear_simple, simple_adapter):
        """Test base_linear_forward with simple return pattern."""
        wrapper = ConcreteAdapterWrapper(mock_linear_simple, simple_adapter)
        x = torch.randn(5, 10)

        linear_output, bias, layernorm_output = wrapper.base_linear_forward(x)

        assert isinstance(linear_output, torch.Tensor)
        assert bias is None
        assert torch.equal(layernorm_output, x)  # Should be input when no layernorm

    def test_base_linear_forward_with_bias(self, mock_linear_bias, simple_adapter):
        """Test base_linear_forward with bias return pattern."""
        wrapper = ConcreteAdapterWrapper(mock_linear_bias, simple_adapter)
        x = torch.randn(5, 10)

        linear_output, bias, layernorm_output = wrapper.base_linear_forward(x)

        assert isinstance(linear_output, torch.Tensor)
        assert bias is not None
        assert torch.equal(layernorm_output, x)

    def test_base_linear_forward_with_layernorm(self, mock_linear_layernorm, simple_adapter):
        """Test base_linear_forward with layernorm output pattern."""
        wrapper = ConcreteAdapterWrapper(mock_linear_layernorm, simple_adapter)
        x = torch.randn(5, 10)

        linear_output, bias, layernorm_output = wrapper.base_linear_forward(x)

        assert isinstance(linear_output, torch.Tensor)
        assert bias is None
        assert not torch.equal(layernorm_output, x)  # Should be different from input

    def test_base_linear_forward_full_pattern(self, mock_linear_full, simple_adapter):
        """Test base_linear_forward with full return pattern."""
        wrapper = ConcreteAdapterWrapper(mock_linear_full, simple_adapter)
        x = torch.randn(5, 10)

        linear_output, bias, layernorm_output = wrapper.base_linear_forward(x)

        assert isinstance(linear_output, torch.Tensor)
        assert bias is not None
        assert not torch.equal(layernorm_output, x)

    def test_base_linear_forward_tensor_return(self, simple_adapter):
        """Test base_linear_forward with a bare tensor return (plain nn.Linear path)."""

        class TensorLinear(nn.Module):
            """Mock linear module that returns a tensor instead of a tuple."""

            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(10, 10))
                self.bias = None

            def forward(self, x):
                """Return a tensor instead of a tuple."""
                return torch.matmul(x, self.weight.t())

        wrapper = ConcreteAdapterWrapper(TensorLinear(), simple_adapter)
        x = torch.randn(5, 10)

        linear_output, bias, layernorm_output = wrapper.base_linear_forward(x)

        assert isinstance(linear_output, torch.Tensor)
        assert bias is None
        assert torch.equal(layernorm_output, x)
        assert not wrapper._base_returns_tuple

    def test_base_linear_forward_invalid_return(self, simple_adapter):
        """Test base_linear_forward rejects a return that is neither a tensor nor a tuple."""

        class InvalidLinear(nn.Module):
            """Mock linear module that returns a non-tensor, non-tuple value."""

            def forward(self, x):
                """Return an int instead of a tensor or tuple."""
                return 0

        wrapper = ConcreteAdapterWrapper(InvalidLinear(), simple_adapter)
        x = torch.randn(5, 10)

        with pytest.raises(AssertionError):
            wrapper.base_linear_forward(x)

    def test_state_dict_includes_both_modules(self, mock_linear_simple, simple_adapter):
        """Test that state_dict includes both wrapped module and adapter."""
        wrapper = ConcreteAdapterWrapper(mock_linear_simple, simple_adapter)

        state_dict = wrapper.state_dict()

        # Check that wrapped module parameters are included (without to_wrap prefix)
        assert "weight" in state_dict
        assert "bias" in state_dict

        # Check that adapter parameters are included with prefix
        assert "adapter.weight" in state_dict
        assert "adapter.bias" in state_dict

    def test_state_dict_with_custom_prefix(self, mock_linear_simple, simple_adapter):
        """Test state_dict with custom prefix."""
        wrapper = ConcreteAdapterWrapper(mock_linear_simple, simple_adapter)

        state_dict = wrapper.state_dict(prefix="custom_")

        # Check that custom prefix is applied
        assert "custom_weight" in state_dict
        assert "custom_adapter.weight" in state_dict

    def test_state_dict_with_existing_destination(self, mock_linear_simple, simple_adapter):
        """Test state_dict with existing destination dictionary."""
        wrapper = ConcreteAdapterWrapper(mock_linear_simple, simple_adapter)
        destination = {"existing_key": torch.tensor([1.0])}

        result = wrapper.state_dict(destination=destination)

        assert result is destination
        assert "existing_key" in result
        assert "weight" in result
        assert "adapter.weight" in result

    def test_sharded_state_dict(self, mock_linear_simple, simple_adapter):
        """Test sharded_state_dict functionality."""
        # Mock the sharded_state_dict methods on the modules
        mock_linear_simple.sharded_state_dict = Mock(return_value={"linear_shard": "value1"})
        simple_adapter.sharded_state_dict = Mock(return_value={"adapter_shard": "value2"})

        wrapper = ConcreteAdapterWrapper(mock_linear_simple, simple_adapter)

        result = wrapper.sharded_state_dict(prefix="test_")

        assert "linear_shard" in result
        assert "adapter_shard" in result
        mock_linear_simple.sharded_state_dict.assert_called_once_with("test_", (), None)
        simple_adapter.sharded_state_dict.assert_called_once_with("test_adapter.", (), None)

    def test_sharded_state_dict_skips_mamba_metadata_for_non_mixer_in_proj(self, mock_linear_simple):
        """Test that non-Mamba in_proj adapters do not request Mamba metadata."""
        mock_linear_simple.sharded_state_dict = Mock(return_value={"linear_shard": "value1"})
        adapter = MockParallelLinearAdapter("decoder.layers.0.self_attention.in_proj")
        adapter.sharded_state_dict = Mock(return_value={"adapter_shard": "value2"})

        with (
            patch("megatron.bridge.peft.adapter_wrapper.ParallelLinearAdapter", MockParallelLinearAdapter),
            patch(
                "megatron.bridge.peft.adapter_wrapper._compute_mamba_dim_info", return_value={"dummy": 1}
            ) as mock_dim,
        ):
            wrapper = ConcreteAdapterWrapper(mock_linear_simple, adapter)
            result = wrapper.sharded_state_dict(prefix="test_")

        assert "linear_shard" in result
        assert "adapter_shard" in result
        mock_dim.assert_not_called()
        adapter.sharded_state_dict.assert_called_once_with("test_adapter.", (), None)

    def test_sharded_state_dict_adds_mamba_metadata_for_mixer_in_proj(self, mock_linear_simple):
        """Test that Mamba mixer.in_proj adapters request Mamba metadata."""
        mock_linear_simple.sharded_state_dict = Mock(return_value={"linear_shard": "value1"})
        adapter = MockParallelLinearAdapter("decoder.layers.0.mixer.in_proj")
        adapter.sharded_state_dict = Mock(return_value={"adapter_shard": "value2"})

        with (
            patch("megatron.bridge.peft.adapter_wrapper.ParallelLinearAdapter", MockParallelLinearAdapter),
            patch(
                "megatron.bridge.peft.adapter_wrapper._compute_mamba_dim_info", return_value={"dummy": 1}
            ) as mock_dim,
        ):
            wrapper = ConcreteAdapterWrapper(mock_linear_simple, adapter)
            result = wrapper.sharded_state_dict(prefix="test_")

        assert "linear_shard" in result
        assert "adapter_shard" in result
        mock_dim.assert_called_once_with(mock_linear_simple)
        adapter.sharded_state_dict.assert_called_once_with("test_adapter.", (), None, mamba_dim_info={"dummy": 1})

    def test_forward_integration(self, mock_linear_simple, simple_adapter):
        """Test full forward pass integration."""
        wrapper = ConcreteAdapterWrapper(mock_linear_simple, simple_adapter)
        x = torch.randn(5, 10)

        output, bias = wrapper(x)

        assert isinstance(output, torch.Tensor)
        assert output.shape == (5, 10)
        # bias should be None for simple pattern
        assert bias is None

    @pytest.mark.parametrize("pattern", ["simple", "with_bias", "with_layernorm", "full"])
    def test_base_linear_forward_all_patterns(self, simple_adapter, pattern):
        """Test base_linear_forward with all return patterns."""
        mock_linear = MockLinear(pattern)
        wrapper = ConcreteAdapterWrapper(mock_linear, simple_adapter)
        x = torch.randn(5, 10)

        linear_output, bias, layernorm_output = wrapper.base_linear_forward(x)

        # All patterns should return valid tensors
        assert isinstance(linear_output, torch.Tensor)
        assert isinstance(layernorm_output, torch.Tensor)

        # Bias behavior depends on pattern
        if pattern in ["with_bias", "full"]:
            assert bias is not None
        else:
            assert bias is None

    def test_adapter_wrapper_is_abstract(self):
        """Test that AdapterWrapper cannot be instantiated directly."""
        linear = nn.Linear(10, 10)
        adapter = nn.Linear(10, 10)

        # This should work fine since ConcreteAdapterWrapper implements forward
        wrapper = ConcreteAdapterWrapper(linear, adapter)
        assert isinstance(wrapper, AdapterWrapper)

        # Test that the base class has the expected methods
        assert hasattr(AdapterWrapper, "base_linear_forward")
        assert hasattr(AdapterWrapper, "state_dict")
        assert hasattr(AdapterWrapper, "sharded_state_dict")

    def test_adapter_wrapper_enable_disable_toggle(self, mock_linear_simple, simple_adapter):
        """Test adapter output toggling via AdapterWrapper methods."""
        wrapper = LoRALinear(mock_linear_simple, simple_adapter)
        x = torch.randn(5, 10)

        base_output, _ = mock_linear_simple(x)
        enabled_output, _ = wrapper(x)
        expected = base_output + simple_adapter(x)
        assert torch.allclose(enabled_output, expected, atol=1e-6)

        wrapper.disable_adapter_layers()
        disabled_output, _ = wrapper(x)
        assert torch.allclose(disabled_output, base_output, atol=1e-6)

        wrapper.enable_adapter_layers()
        reenabled_output, _ = wrapper(x)
        assert torch.allclose(reenabled_output, enabled_output, atol=1e-6)

    def test_peft_disable_adapter_context_manager(self, mock_linear_simple, simple_adapter):
        """Test PEFT.disable_adapter restores adapter state."""
        peft = DummyPEFT()
        model = AdapterModel(mock_linear_simple, simple_adapter)
        x = torch.randn(5, 10)

        base_output, _ = mock_linear_simple(x)
        enabled_output = model(x)

        with peft.disable_adapter(model):
            disabled_output = model(x)
            assert torch.allclose(disabled_output, base_output, atol=1e-6)

        assert torch.allclose(model(x), enabled_output, atol=1e-6)

        with pytest.raises(RuntimeError):
            with peft.disable_adapter(model):
                raise RuntimeError("boom")

        assert torch.allclose(model(x), enabled_output, atol=1e-6)

    def test_peft_disable_adapter_context_manager_preserves_disabled_state(self, mock_linear_simple, simple_adapter):
        """Test PEFT.disable_adapter preserves an already disabled model."""
        peft = DummyPEFT()
        model = AdapterModel(mock_linear_simple, simple_adapter)
        x = torch.randn(5, 10)
        base_output, _ = mock_linear_simple(x)
        model.lora.disable_adapter_layers()

        with peft.disable_adapter(model):
            assert torch.allclose(model(x), base_output, atol=1e-6)

        assert torch.allclose(model(x), base_output, atol=1e-6)

    def test_lora_linear_combines_outputs_without_modifying_branch_storage(self, mock_linear_simple, simple_adapter):
        """Combining the LoRA branches must not modify either branch output."""
        wrapper = LoRALinear(mock_linear_simple, simple_adapter)
        base_outputs = []
        adapter_outputs = []
        mock_linear_simple.register_forward_hook(lambda _module, _inputs, output: base_outputs.append(output[0]))
        simple_adapter.register_forward_hook(lambda _module, _inputs, output: adapter_outputs.append(output))
        x = torch.randn(5, 10, requires_grad=True)

        output, _ = wrapper(x)
        output.square().sum().backward()

        assert output.data_ptr() != base_outputs[0].data_ptr()
        assert output.data_ptr() != adapter_outputs[0].data_ptr()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert mock_linear_simple.weight.grad is not None
        assert simple_adapter.weight.grad is not None

    def test_lora_linear_does_not_modify_custom_autograd_views(self):
        """Both linear branches can return views that forbid in-place updates."""

        base_output_refs = []
        base_storage_refs = []

        class ViewOutput(torch.autograd.Function):
            """Return a custom-autograd view like grouped linear."""

            @staticmethod
            def forward(ctx, tensor):
                """Return a view of the custom function input."""
                return tensor.view_as(tensor)

            @staticmethod
            def backward(ctx, grad_output):
                """Propagate the view gradient."""
                return grad_output

        class ViewLinear(MockLinear):
            """Mock grouped linear whose custom autograd function returns a view."""

            def forward(self, x, *args, **kwargs):
                """Return a Megatron-style tuple containing a custom-autograd view."""
                output, bias = super().forward(x, *args, **kwargs)
                output = ViewOutput.apply(output)
                base_output_refs.append(weakref.ref(output))
                base_storage_refs.append(weakref.ref(output.untyped_storage()))
                return output, bias

        class ViewAdapter(nn.Linear):
            """Mock adapter whose output projection returns a custom-autograd view."""

            def forward(self, x):
                """Return a custom-autograd view of the adapter output."""
                assert base_output_refs[-1]() is None
                assert base_storage_refs[-1]() is None
                return ViewOutput.apply(super().forward(x))

        base = ViewLinear("simple")
        adapter = ViewAdapter(10, 10)
        wrapper = LoRALinear(base, adapter)
        x = torch.randn(5, 10, requires_grad=True)

        output, _ = wrapper(x)
        output.square().sum().backward()

        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert base.weight.grad is not None
        assert adapter.weight.grad is not None

    def test_peft_enable_disable_adapter_layers_manual(self, mock_linear_simple, simple_adapter):
        """Test manual adapter enable/disable via PEFT helpers."""
        peft = DummyPEFT()
        model = AdapterModel(mock_linear_simple, simple_adapter)
        x = torch.randn(5, 10)

        base_output, _ = mock_linear_simple(x)
        enabled_output = model(x)

        peft.disable_adapter_layers(model)
        disabled_output = model(x)
        assert torch.allclose(disabled_output, base_output, atol=1e-6)

        peft.enable_adapter_layers(model)
        reenabled_output = model(x)
        assert torch.allclose(reenabled_output, enabled_output, atol=1e-6)


class TestPlainLinearShardedStateDict:
    """Sharded state dict for LoRALinear(nn.Linear, LinearAdapter) preserves all weights."""

    @pytest.fixture(autouse=True)
    def setup_dist(self, tmp_path):
        """Initialize a single-rank process group and model parallel for dist checkpointing."""
        import os

        import torch.distributed as dist
        from megatron.core import parallel_state

        if not dist.is_initialized():
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29531")
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("LOCAL_RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            backend = "nccl" if torch.cuda.is_available() else "gloo"
            dist.init_process_group(backend=backend, world_size=1, rank=0)

        if not parallel_state.model_parallel_is_initialized():
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                virtual_pipeline_model_parallel_size=None,
                context_parallel_size=1,
            )
        yield
        # leave global state intact for subsequent tests

    def _make_wrapped(self):
        from megatron.bridge.peft.lora_layers import LinearAdapter

        base = nn.Linear(6, 4, bias=True)
        adapter = LinearAdapter(base, dim=2, alpha=4)
        # Set distinct, non-zero values so we can detect loss on reload.
        with torch.no_grad():
            base.weight.fill_(0.3)
            base.bias.fill_(0.1)
            adapter.linear_in.weight.fill_(0.5)
            adapter.linear_out.weight.fill_(0.7)
        return LoRALinear(base, adapter)

    def test_sharded_state_dict_has_all_entries(self):
        """sharded_state_dict must include base + adapter params (not be empty)."""
        from megatron.core.dist_checkpointing.mapping import ShardedTensor

        wrapped = self._make_wrapped()
        ssd = wrapped.sharded_state_dict(prefix="layer0.")

        assert set(ssd.keys()) == {
            "layer0.weight",
            "layer0.bias",
            "layer0.adapter.linear_in.weight",
            "layer0.adapter.linear_out.weight",
        }
        for value in ssd.values():
            assert isinstance(value, ShardedTensor)

    def test_sharded_save_load_roundtrip_preserves_weights(self, tmp_path):
        """A real dist_checkpointing save -> load round-trip preserves trained LoRA matrices."""
        from megatron.core.dist_checkpointing import load, save

        wrapped = self._make_wrapped()
        prefix = "layer0."
        save_ssd = wrapped.sharded_state_dict(prefix=prefix)

        ckpt_dir = str(tmp_path / "plain_lora_ckpt")
        os.makedirs(ckpt_dir, exist_ok=True)
        save(save_ssd, ckpt_dir)

        # Build a fresh load-side sharded state dict on a new wrapper (uninitialized weights).
        rewrapped = self._make_wrapped()
        with torch.no_grad():
            rewrapped.to_wrap.weight.zero_()
            rewrapped.to_wrap.bias.zero_()
            rewrapped.adapter.linear_in.weight.zero_()
            rewrapped.adapter.linear_out.weight.zero_()
        load_ssd = rewrapped.sharded_state_dict(prefix=prefix)
        load(load_ssd, ckpt_dir)
        # dist_checkpointing.load populates each ShardedTensor's .data in place.
        rewrapped.load_state_dict({k.removeprefix(prefix): v.data for k, v in load_ssd.items()}, strict=False)

        assert torch.allclose(rewrapped.to_wrap.weight, wrapped.to_wrap.weight)
        assert torch.allclose(rewrapped.to_wrap.bias, wrapped.to_wrap.bias)
        assert torch.allclose(rewrapped.adapter.linear_in.weight, wrapped.adapter.linear_in.weight)
        assert torch.allclose(rewrapped.adapter.linear_out.weight, wrapped.adapter.linear_out.weight)
