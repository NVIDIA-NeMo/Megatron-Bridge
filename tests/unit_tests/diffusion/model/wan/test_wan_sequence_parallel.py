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

"""Sequence-parallel gradient checks for the Wan model.

Every TP rank runs the head on its local sequence shard, gathers the full sequence,
and computes the same full-sequence loss. The gather backward must therefore split
the replicated output gradient instead of reduce-scattering it, otherwise decoder
gradients are scaled by the TP size. Replicated parameters that consume local
sequence shards must sum their partial gradients across TP ranks, while replicated
parameters that consume the full sequence must average them.
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from megatron.core import parallel_state
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer
from torch import nn


_TP_SIZE = 2
_REPO_ROOT = Path(__file__).resolve().parents[5]


def _make_wan_config(*, sequence_parallel: bool, tensor_model_parallel_size: int = _TP_SIZE) -> TransformerConfig:
    config = TransformerConfig(
        num_layers=1,
        hidden_size=4,
        num_attention_heads=2,
        tensor_model_parallel_size=tensor_model_parallel_size,
        sequence_parallel=sequence_parallel,
    )
    config.freq_dim = 4
    config.in_channels = 4
    config.out_channels = 1
    config.patch_spatial = 1
    config.patch_temporal = 1
    config.text_dim = 4
    config.crossattn_emb_size = 4
    return config


class _DummyTransformerBlock(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.input_tensor = None

    def set_input_tensor(self, input_tensor):
        self.input_tensor = input_tensor

    def forward(self, hidden_states, **kwargs):
        return hidden_states


def _build_wan_model(monkeypatch, *, sequence_parallel: bool, pre_process: bool = True, post_process: bool = True):
    import megatron.bridge.diffusion.models.wan.wan_model as wan_model_module
    from megatron.bridge.diffusion.models.wan.wan_model import WanModel

    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(wan_model_module, "TransformerBlock", _DummyTransformerBlock, raising=False)
    return WanModel(
        config=_make_wan_config(sequence_parallel=sequence_parallel),
        pre_process=pre_process,
        post_process=post_process,
    )


@pytest.mark.unit
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_wan_forward_gather_splits_replicated_output_grad(monkeypatch, sequence_parallel):
    """The final SP gather must split the already-replicated loss gradient."""
    import megatron.bridge.diffusion.models.wan.wan_model as wan_model_module
    from megatron.bridge.diffusion.models.wan.wan_model import WanModel

    model = WanModel.__new__(WanModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=4, sequence_parallel=sequence_parallel)
    model.pre_process = False
    model.post_process = True
    model.out_channels = 1
    model.patch_size = (1, 1, 1)
    model.num_heads = 1
    model.timesteps_proj = nn.Identity()
    model.time_embedder = nn.Identity()
    model.time_proj_act_fn = nn.Identity()
    model.time_proj = nn.Linear(4, 24)
    model.text_embedding = nn.Linear(3, 4)
    model.rope_embeddings = lambda *args: None
    model.head = lambda x, e: x

    class RecordingDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_tensor = torch.zeros(2 if sequence_parallel else 4, 1, 4)

        def forward(self, hidden_states, **kwargs):
            return hidden_states

    model.decoder = RecordingDecoder()
    scatter_calls = []
    gather_calls = []

    def scatter(tensor, *args, **kwargs):
        scatter_calls.append(tensor)
        return tensor

    def gather(tensor, *args, **kwargs):
        gather_calls.append((tensor, args, kwargs))
        return tensor

    monkeypatch.setattr(wan_model_module.tensor_parallel, "scatter_to_sequence_parallel_region", scatter)
    monkeypatch.setattr(wan_model_module.tensor_parallel, "gather_from_sequence_parallel_region", gather)

    output = model(
        x=None,
        grid_sizes=[(1, 1, 4)],
        t=torch.zeros(1, 4),
        context=torch.zeros(2, 1, 3),
        packed_seq_params={"self_attention": SimpleNamespace(cu_seqlens_q_padded=torch.tensor([0, 4]))},
    )

    if sequence_parallel:
        assert len(scatter_calls) == 1
        assert len(gather_calls) == 1
        _, _, gather_kwargs = gather_calls[0]
        assert gather_kwargs.get("tensor_parallel_output_grad") is False
    else:
        assert not scatter_calls
        assert not gather_calls
    assert output.shape == (2 if sequence_parallel else 4, 1, 4)


@pytest.mark.unit
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_wan_model_tp_grad_flags_match_sequence_parallel(monkeypatch, sequence_parallel):
    """Replicated embedders average TP grads; local-shard consumers sum them under SP."""
    model = _build_wan_model(monkeypatch, sequence_parallel=sequence_parallel)

    full_sequence_params = list(model.text_embedding.parameters()) + list(model.patch_embedding.parameters())
    assert full_sequence_params
    for param in full_sequence_params:
        assert getattr(param, "average_gradients_across_tp_domain", False) is True
        assert getattr(param, "sum_gradients_across_tp_domain", False) is False

    local_shard_params = (
        list(model.time_embedder.parameters()) + list(model.time_proj.parameters()) + list(model.head.parameters())
    )
    assert local_shard_params
    for param in local_shard_params:
        if sequence_parallel:
            assert getattr(param, "sum_gradients_across_tp_domain", False) is True
            assert getattr(param, "average_gradients_across_tp_domain", False) is False
        else:
            assert getattr(param, "average_gradients_across_tp_domain", False) is True
            assert getattr(param, "sum_gradients_across_tp_domain", False) is False


@pytest.mark.unit
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_wan_layer_tp_grad_flags_match_sequence_parallel(monkeypatch, sequence_parallel):
    """Layer norm3 and AdaLN params see local sequence shards only under SP."""
    import megatron.bridge.diffusion.models.wan.wan_layer_spec as wan_layer_spec_module
    from megatron.bridge.diffusion.models.wan.wan_layer_spec import (
        WanLayerWithAdaLN,
        get_wan_block_with_transformer_engine_spec,
    )

    spec = get_wan_block_with_transformer_engine_spec()

    def fake_transformer_layer_init(
        self,
        config,
        submodules,
        layer_number=1,
        hidden_dropout=None,
        pg_collection=None,
        vp_stage=None,
        name=None,
    ):
        nn.Module.__init__(self)
        self.config = config

    def fake_build_module(module, *args, **kwargs):
        if "normalized_shape" in kwargs:
            return nn.LayerNorm(
                kwargs["normalized_shape"],
                eps=kwargs.get("eps", 1e-5),
                elementwise_affine=kwargs.get("elementwise_affine", True),
            )
        return nn.Identity()

    monkeypatch.setattr(TransformerLayer, "__init__", fake_transformer_layer_init)
    monkeypatch.setattr(wan_layer_spec_module, "build_module", fake_build_module)

    layer = WanLayerWithAdaLN(
        config=_make_wan_config(sequence_parallel=sequence_parallel),
        submodules=spec.submodules,
        layer_number=1,
    )

    params = list(layer.norm3.parameters()) + list(layer.adaLN.parameters())
    assert params
    for param in params:
        if sequence_parallel:
            assert getattr(param, "sum_gradients_across_tp_domain", False) is True
            assert getattr(param, "average_gradients_across_tp_domain", False) is False
        else:
            assert getattr(param, "average_gradients_across_tp_domain", False) is True
            assert getattr(param, "sum_gradients_across_tp_domain", False) is False


@pytest.mark.unit
@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="Gloo is required for the two-rank sequence-parallel gradient check",
)
def test_wan_sequence_parallel_gradients_match_single_rank():
    """Two-rank Wan forward/backward must reproduce single-rank gradients."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            str(_TP_SIZE),
            str(Path(__file__).resolve()),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def _run_worker() -> None:
    import megatron.core.tensor_parallel as mcore_tensor_parallel
    from diffusers.models.embeddings import TimestepEmbedding
    from megatron.core.tensor_parallel.layers import RowParallelLinear
    from torch.distributed.device_mesh import init_device_mesh

    import megatron.bridge.diffusion.models.wan.wan_model as wan_model_module
    from megatron.bridge.diffusion.models.common.dit_embeddings import ParallelTimestepEmbedding
    from megatron.bridge.diffusion.models.wan.wan_model import WanModel

    torch.distributed.init_process_group("gloo")
    try:
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        assert world_size == _TP_SIZE
        mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("tp",))
        tp_group = mesh.get_group()

        with (
            patch.object(parallel_state, "get_pipeline_model_parallel_world_size", return_value=1),
            patch.object(wan_model_module, "TransformerBlock", _DummyTransformerBlock),
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            torch.manual_seed(0)
            model = WanModel(
                config=_make_wan_config(sequence_parallel=True),
                pre_process=False,
                post_process=True,
            )
            torch.manual_seed(0)
            reference_model = WanModel(
                config=_make_wan_config(sequence_parallel=False, tensor_model_parallel_size=1),
                pre_process=False,
                post_process=True,
            )

        class ShardedDecoder(nn.Module):
            def __init__(self, linear, input_tensor):
                super().__init__()
                self.linear = linear
                self.input_tensor = input_tensor

            def forward(self, hidden_states, **kwargs):
                return self.linear(hidden_states)[0]

        class FullDecoder(nn.Module):
            def __init__(self, linear, input_tensor):
                super().__init__()
                self.linear = linear
                self.input_tensor = input_tensor

            def forward(self, hidden_states, **kwargs):
                return self.linear(hidden_states)

        class NoRoPE(nn.Module):
            def forward(self, *args):
                return None

        hidden_size = 4
        full_weight = (
            torch.arange(hidden_size * hidden_size, dtype=torch.float32).reshape(hidden_size, hidden_size) / 16
        )
        full_input = torch.arange(4 * hidden_size, dtype=torch.float32).reshape(4, 1, hidden_size) / 16

        decoder_config = TransformerConfig(
            num_layers=1,
            hidden_size=hidden_size,
            num_attention_heads=2,
            tensor_model_parallel_size=world_size,
            sequence_parallel=True,
            params_dtype=torch.float32,
            use_cpu_initialization=True,
            gradient_accumulation_fusion=False,
        )
        decoder_linear = RowParallelLinear(
            hidden_size,
            hidden_size,
            config=decoder_config,
            init_method=decoder_config.init_method,
            bias=False,
            input_is_parallel=True,
            skip_bias_add=True,
            tp_group=tp_group,
        )
        with torch.no_grad():
            decoder_linear.weight.copy_(full_weight.chunk(world_size, dim=1)[rank])

        model.decoder = ShardedDecoder(
            decoder_linear,
            full_input.chunk(world_size, dim=-1)[rank].contiguous(),
        )
        reference_linear = nn.Linear(hidden_size, hidden_size, bias=False)
        with torch.no_grad():
            reference_linear.weight.copy_(full_weight)
        reference_model.decoder = FullDecoder(reference_linear, full_input)
        model.rope_embeddings = NoRoPE()
        reference_model.rope_embeddings = NoRoPE()

        context = torch.arange(2 * hidden_size, dtype=torch.float32).reshape(2, 1, hidden_size) / 16
        timesteps = torch.tensor([0.5])
        packed_seq_params = {"self_attention": SimpleNamespace(cu_seqlens_q_padded=torch.tensor([0, 4]))}

        gather_kwargs = []
        original_gather = mcore_tensor_parallel.gather_from_sequence_parallel_region
        original_scatter = mcore_tensor_parallel.scatter_to_sequence_parallel_region

        def guard_gradient_gather(tensor, *args, **kwargs):
            gather_kwargs.append(dict(kwargs))
            kwargs.setdefault("group", tp_group)
            return original_gather(tensor, *args, **kwargs)

        def guard_scatter(tensor, *args, **kwargs):
            kwargs.setdefault("group", tp_group)
            return original_scatter(tensor, *args, **kwargs)

        with (
            patch.object(mcore_tensor_parallel, "gather_from_sequence_parallel_region", guard_gradient_gather),
            patch.object(mcore_tensor_parallel, "scatter_to_sequence_parallel_region", guard_scatter),
            patch.object(torch.cuda, "current_device", return_value=torch.device("cpu")),
            patch.object(ParallelTimestepEmbedding, "forward", TimestepEmbedding.forward),
        ):
            output = model(
                x=None,
                grid_sizes=[(1, 1, 4)],
                t=timesteps,
                context=context,
                packed_seq_params=packed_seq_params,
            )
            output.square().mean().backward()

            reference_output = reference_model(
                x=None,
                grid_sizes=[(1, 1, 4)],
                t=timesteps,
                context=context,
                packed_seq_params=packed_seq_params,
            )
            reference_output.square().mean().backward()

        assert gather_kwargs
        assert gather_kwargs[0].get("tensor_parallel_output_grad") is False
        torch.testing.assert_close(output, reference_output, atol=1e-5, rtol=1e-5)

        for _name, param in model.named_parameters():
            if param.grad is None:
                continue
            if param is decoder_linear.weight:
                continue
            if getattr(param, "average_gradients_across_tp_domain", False):
                torch.distributed.all_reduce(param.grad, op=torch.distributed.ReduceOp.SUM, group=tp_group)
                param.grad.div_(world_size)
            elif (model.config.sequence_parallel and getattr(param, "sequence_parallel", False)) or getattr(
                param, "sum_gradients_across_tp_domain", False
            ):
                torch.distributed.all_reduce(param.grad, op=torch.distributed.ReduceOp.SUM, group=tp_group)

        reference_params = dict(reference_model.named_parameters())
        for name, param in model.named_parameters():
            reference_param = reference_params[name]
            if param.grad is None:
                assert reference_param.grad is None
                continue
            if param is decoder_linear.weight:
                expected_grad = reference_param.grad.chunk(world_size, dim=1)[rank]
            else:
                expected_grad = reference_param.grad
            torch.testing.assert_close(param.grad, expected_grad, atol=1e-5, rtol=1e-5)
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    _run_worker()
