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

import pytest

from megatron.bridge.models.ernie.modeling_ernie55.checkpoint_topk import (
    current_checkpoint_topk_cache,
    with_checkpoint_topk_cache,
)


def test_overlapping_microbatch_checkpoints_of_the_same_layer():
    layer = object()

    def layer_call(record=None):
        cache = current_checkpoint_topk_cache()
        if record is None:
            return cache[layer]
        cache[layer] = record

    first = with_checkpoint_topk_cache(layer_call)
    second = with_checkpoint_topk_cache(layer_call)
    first(record=1)
    second(record=2)
    assert current_checkpoint_topk_cache() is None
    assert second() == 2
    assert first() == 1
    assert first() == 1


def test_nested_cache_restored_even_on_error():
    def failed():
        assert not current_checkpoint_topk_cache()
        raise RuntimeError("failed checkpoint")

    def outer():
        current_checkpoint_topk_cache()["outer"] = True
        with pytest.raises(RuntimeError, match="failed checkpoint"):
            with_checkpoint_topk_cache(failed)()
        assert current_checkpoint_topk_cache() == {"outer": True}

    with_checkpoint_topk_cache(outer)()
    assert current_checkpoint_topk_cache() is None


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("method", ["uniform", "block"])
def test_full_recompute_wraps_only_checkpointed_chunks(monkeypatch, method, enabled):
    from types import SimpleNamespace

    import torch
    from megatron.core import recompute
    from torch.utils.checkpoint import checkpoint

    from megatron.bridge.models.ernie.ernie55_config import Ernie55TransformerConfig

    class Config(SimpleNamespace):
        wrap_full_recompute = Ernie55TransformerConfig.wrap_full_recompute

    events = []

    class Layer(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            cache = current_checkpoint_topk_cache()
            factor = hidden_states.detach().clone()
            if cache is not None:
                if torch.is_grad_enabled():
                    saved, _, _ = cache[self]
                    torch.testing.assert_close(saved, factor, rtol=0, atol=0)
                else:
                    assert self not in cache
                    cache[self] = (factor, factor, factor)
            events.append((cache is not None, torch.is_grad_enabled()))
            return hidden_states * factor

    def cpu_checkpoint(function, _config, _tp_group, *args, **kwargs):
        return checkpoint(function, *args, use_reentrant=True)

    monkeypatch.setattr(recompute, "precision_aware_checkpoint", cpu_checkpoint)
    stack = SimpleNamespace(
        config=Config(
            ernie_reuse_checkpoint_topk=enabled,
            enable_mhc_connections=False,
            fp8=False,
            fp4=False,
            distribute_saved_activations=False,
            recompute_method=method,
            recompute_num_layers=1,
        ),
        pg_collection=SimpleNamespace(tp=None),
        num_layers_per_pipeline_rank=2,
        layers=[Layer(), Layer()],
    )

    xs = [torch.tensor([a], requires_grad=True) for a in (2.0, 3.0)]
    outputs = [
        recompute.checkpointed_forward(
            stack,
            x,
            attention_mask=None,
            context=None,
            context_mask=None,
            rotary_pos_emb=None,
            attention_bias=None,
            packed_seq_params=None,
            use_inner_quantization_context=False,
        )
        for x in xs
    ]
    for output in reversed(outputs):
        output.sum().backward()
    assert current_checkpoint_topk_cache() is None
    for x in xs:
        torch.testing.assert_close(x.grad, x.detach() ** 3)
    checkpoints = 4 if method == "uniform" else 2
    assert events.count((True, False)) == (checkpoints if enabled else 0)
    assert events.count((True, True)) == (checkpoints if enabled else 0)
