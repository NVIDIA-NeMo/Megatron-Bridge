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
"""One optimizer update: the same across parallel layouts and across gather modes."""

import os

import pytest
import torch

from megatron.bridge.engine import AdamParams
from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks
from tests.functional_tests.test_groups.engine.functional.reduced import (
    OVERLAP_PARAM_GATHER,
    SEQ_LENGTH,
    VOCAB_SIZE,
)


@pytest.mark.parametrize("mtp_detach_heads", [True, False], ids=["detached_mtp", "coupled_mtp"])
def test_update_equals_the_base_layout(make_recipe, build, work_dir, layout, request, mtp_detach_heads):
    """The whole training path in another layout (forward, backward through pipeline stages or over
    tensor-parallel ranks, gradient reduction, optimizer) gives the update of the base layout.

    The "base" run saves the loss, the gradient norms and a fixed sample of every exported weight tensor
    after one update; the other layouts compare. A detached MTP head's gradient norm is compared too: the
    head's gradient and its divisor must not depend on the layout. With a coupled head the head's loss
    also trains the main model.

    Pipeline stages only change where the layers run, so their update matches almost bit for bit. Tensor
    parallelism changes the arithmetic and with it some expert choices: its loss and gradient norm are
    close, and its weights are not compared.

    The MoE load-balancing loss is off: it uses a running average of the tokens per expert over the
    microbatches of an update, so its gradient depends on how the packs are spread over data-parallel
    replicas, and the layouts have different numbers of replicas on 4 GPUs.
    """
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    recipe = make_recipe(mtp_detach_heads=mtp_detach_heads, overrides={"model.moe_aux_loss_coeff": 0.0})
    engine = build(recipe, checks.PackReplayEngine)
    summary = engine.forward_backward(datums)
    result = engine.optim_step(AdamParams(learning_rate=2e-5, weight_decay=0.1))
    assert result["update_successful"]
    samples = {}
    for name, tensor in engine.export(streaming=True):  # every rank drains the stream; all hold full tensors
        flat = tensor.flatten()
        samples[name] = flat[:: max(1, flat.numel() // 65536)].float().cpu()
    state = {
        "loss_sum": summary.loss_sum,
        "tokens": summary.num_loss_tokens,
        "grad_norm": result["grad_norm"],
        "mtp_grad_norm": result.get("mtp_grad_norm"),  # reported for a detached head only
        "samples": samples,
    }
    reference_file = os.path.join(work_dir, "reference", f"update-{request.node.callspec.id}.pt")
    if layout == "base":
        checks.on_rank0(lambda: torch.save(state, reference_file))
        return
    assert os.path.exists(reference_file), "run the base layout first, with the same --engine-work-dir"
    reference = torch.load(reference_file)
    changed = sum(int((samples[name] != reference["samples"][name]).sum()) for name in samples)
    total = sum(values.numel() for values in samples.values())
    loss_gap = abs(state["loss_sum"] - reference["loss_sum"]) / reference["loss_sum"]
    norm_gap = abs(state["grad_norm"] - reference["grad_norm"]) / reference["grad_norm"]
    head_norm_gap = 0.0
    if mtp_detach_heads:
        head_norm_gap = abs(state["mtp_grad_norm"] - reference["mtp_grad_norm"]) / reference["mtp_grad_norm"]
    print_rank_0(
        f"[update] loss_sum {state['loss_sum']:.4f} vs {reference['loss_sum']:.4f}; gradient norm differs by "
        f"{norm_gap:.2e}, the head's by {head_norm_gap:.2e}; {changed} of {total} sampled weights differ"
    )
    assert samples.keys() == reference["samples"].keys()
    assert state["tokens"] == reference["tokens"]
    if layout == "tp2":
        assert loss_gap < 1e-3
        assert norm_gap < 2e-2 and head_norm_gap < 2e-2
    else:
        assert norm_gap < 1e-5
        assert head_norm_gap < 1e-5
        assert changed / total <= 1e-5


@pytest.mark.layouts("base")
def test_overlapped_param_gather_gives_the_same_updates(make_recipe, build):
    """``ddp.overlap_param_gather`` changes when the new weights are gathered, never their values.

    After an update each rank holds only its share of the new weights; with the option the gather that
    completes them runs during the next forward pass. Two updates on an engine with the option and on one
    without, then a scoring call, which reads the weights of the last update.
    """
    datums = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    adam = AdamParams(learning_rate=2e-5, weight_decay=0.1)
    plain = build(make_recipe(), checks.PackReplayEngine)
    overlapped = build(make_recipe(overrides=OVERLAP_PARAM_GATHER), checks.PackReplayEngine)
    for update in (1, 2):
        norms = []
        for engine in (plain, overlapped):
            engine.forward_backward(datums)
            norms.append(engine.optim_step(adam)["grad_norm"])
        norm_gap = abs(norms[0] - norms[1]) / norms[0]
        print_rank_0(f"[overlap] update {update}: gradient norm {norms[0]:.6f} vs {norms[1]:.6f} ({norm_gap:.2e})")
        assert norm_gap < 1e-4
    _, changed = checks.update_difference(checks.master_params(plain), checks.master_params(overlapped), lr=2e-5)
    scores = [engine.forward_only(datums).logprobs for engine in (plain, overlapped)]
    score_gap = checks.score_difference(*scores)
    print_rank_0(f"[overlap] {changed:.3e} of the weights differ after two updates; scores differ by {score_gap:.2e}")
    assert changed < 1e-5
    assert score_gap < 1e-3
