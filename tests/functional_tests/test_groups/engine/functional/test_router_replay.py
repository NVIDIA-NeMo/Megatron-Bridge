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
"""Router replay: the MoE routers use the expert choices a Datum carries (``routed_experts``) instead of
their own. In RL the generation backend records them; here they are synthetic or the policy's own."""

import math
import os
from dataclasses import replace

import pytest
import torch
from megatron.core.tensor_parallel import gather_from_sequence_parallel_region
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.router_replay import RouterReplay, RouterReplayAction

from megatron.bridge.engine import AdamParams, Datum, TrainingEngine
from megatron.bridge.engine.batching import all_gather_dp, unpack_sequences, unshard_from_cp
from megatron.bridge.engine.schedule import run_forward_only, uses_mrope
from megatron.bridge.utils.common_utils import print_rank_0
from tests.functional_tests.test_groups.engine import checks
from tests.functional_tests.test_groups.engine.functional.reduced import SEQ_LENGTH, VOCAB_SIZE


# The load-balancing loss is off: it adds a gradient that does not come from the replayed routing.
REPLAY = {"router_replay": True, "model.moe_aux_loss_coeff": 0.0}


def _with_synthetic_routing(datums: list[Datum], engine: TrainingEngine, *, seed: int = 0) -> list[Datum]:
    """Copies of ``datums`` with seeded random expert choices: ``[tokens, MoE layers, top-k]``, distinct
    experts per token and layer. The same on every rank and in every layout."""
    model = engine.recipe.model
    layers, experts, topk = len(engine.router_replay_layers), int(model.num_moe_experts), int(model.moe_router_topk)
    generator = torch.Generator().manual_seed(seed)
    return [
        replace(
            datum,
            routed_experts=torch.rand(datum.num_tokens, layers, experts, generator=generator).topk(topk).indices,
        )
        for datum in datums
    ]


def _with_own_routing(engine: TrainingEngine, datums: list[Datum]) -> list[Datum]:
    """Copies of ``datums`` with the routing the engine's own routers choose in a scoring pass.

    The routers record per rank, in the order they see the tokens. The record is brought back to one
    tensor per Datum: sequence-parallel slices and pipeline stages are joined, then the context-parallel
    cut and the packing are undone.
    """
    microbatches = engine.preprocess(datums, training=False)
    engine.check_microbatches(microbatches)
    assert len(microbatches) == 1, "recording needs one microbatch per rank"
    microbatch = microbatches[0]
    groups = engine.process_groups
    state = engine._router_replay
    for router in state.routers:
        router.set_router_replay_action(RouterReplayAction.RECORD)
    try:
        run_forward_only(
            engine.model,
            microbatches,
            pg_collection=groups,
            mrope=uses_mrope(engine.recipe.model),
            mtp_target_scope=engine.recipe.mtp_target_scope,
        )
        if state.routers:
            recorded = torch.stack([router.recorded_topk_idx for router in state.routers], dim=1)
            if groups.tp.size() > 1 and engine.recipe.model.sequence_parallel:
                recorded = gather_from_sequence_parallel_region(
                    recorded, tensor_parallel_output_grad=False, group=groups.tp
                )
        else:
            # A pipeline stage without MoE layers records nothing; it still joins the gather below.
            topk = int(engine.recipe.model.moe_router_topk)
            recorded = torch.empty((microbatch.input_ids.shape[1], 0, topk), dtype=torch.int64, device="cuda")
        if groups.pp.size() > 1:
            stages: list[torch.Tensor | None] = [None] * groups.pp.size()
            torch.distributed.all_gather_object(stages, recorded.cpu(), group=groups.pp)
            recorded = torch.cat(stages, dim=1).to("cuda")
    finally:
        state.clear()
        for router in state.routers:
            router.recorded_topk_idx = None
    full = unshard_from_cp(microbatch, recorded, groups.cp)
    entries = all_gather_dp(unpack_sequences(microbatch, full, local_only=False), groups.dp)
    by_index = {entry.index: entry.values.to(torch.int64).cpu() for entry in entries}
    return [replace(datum, routed_experts=by_index[index]) for index, datum in enumerate(datums)]


def test_given_routing_is_replayed(make_recipe, build, work_dir, layout):
    """Scoring uses the routing a Datum carries: other routing gives other scores, the same routing the
    same scores, the routing stays with its Datum when the caller's list is reversed, and pipeline stages
    and tensor parallelism replay it like the base layout."""
    engine = build(make_recipe(overrides=REPLAY), checks.PackReplayEngine, trainable=False)
    plain = checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    datums = _with_synthetic_routing(plain, engine)

    native = engine.forward_only(plain).logprobs
    replayed = engine.forward_only(datums).logprobs
    repeat_gap = checks.score_difference(replayed, engine.forward_only(datums).logprobs)
    native_gap = checks.score_difference(replayed, native)
    other = engine.forward_only(_with_synthetic_routing(plain, engine, seed=1)).logprobs
    other_gap = checks.score_difference(replayed, other)

    # With the packs held fixed, every rank runs the same rows for the reversed list.
    engine.replay_when_scoring = True
    forward = engine.forward_only(datums).logprobs
    order_gap = checks.score_difference(forward, engine.forward_only(datums[::-1]).logprobs[::-1])
    engine.replay_when_scoring = False

    print_rank_0(
        f"[router replay] {len(engine.router_replay_layers)} MoE layers; mean NLL native "
        f"{checks.mean_nll(plain, native):.6f}, replayed {checks.mean_nll(plain, replayed):.6f}; replayed scores "
        f"differ from native by {native_gap:.3e}, from another routing by {other_gap:.3e}, from a repeat by "
        f"{repeat_gap:.3e}, from the reversed list by {order_gap:.3e}"
    )
    assert repeat_gap == 0.0
    assert native_gap > 1e-2
    assert other_gap > 1e-2
    assert order_gap == 0.0

    reference_file = os.path.join(work_dir, "reference", "router-replay-scores.pt")
    if layout == "base":
        checks.on_rank0(lambda: torch.save([values.float().cpu() for values in replayed], reference_file))
        return
    assert os.path.exists(reference_file), "run the base layout first, with the same --engine-work-dir"
    reference = torch.load(reference_file)
    layout_gap = checks.score_difference(replayed, reference)
    print_rank_0(f"[router replay] replayed scores differ from the base layout's by {layout_gap:.3e}")
    if layout == "tp2":
        # Tensor parallelism changes the arithmetic; with the expert choices fixed the mean barely moves.
        assert abs(checks.mean_nll(plain, replayed) / checks.mean_nll(plain, reference) - 1) < 5e-3
    else:
        assert layout_gap < 1e-3


# With virtual pipeline stages a rank needs several microbatches per call; recording takes one.
@pytest.mark.layouts("base", "pp2", "tp2")
def test_own_routing_reproduces_the_native_scores(make_recipe, build):
    """The routing the routers choose themselves, recorded and replayed, gives the native scores. A
    routing that reached the routers in another token order would not."""
    engine = build(make_recipe(overrides=REPLAY), trainable=False)
    packs = engine.parallel_info["dp_size"]
    plain = checks.synthetic_datums(packs, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE)
    native = engine.forward_only(plain).logprobs
    own = _with_own_routing(engine, plain)
    gap = checks.score_difference(engine.forward_only(own).logprobs, native)
    synthetic = engine.forward_only(_with_synthetic_routing(plain, engine)).logprobs
    synthetic_gap = checks.score_difference(synthetic, native)
    print_rank_0(
        f"[router replay] replaying the engine's own routing differs from native by {gap:.3e} "
        f"(synthetic routing: {synthetic_gap:.3e})"
    )
    assert gap < 1e-3


def test_training_replays_the_routing(make_recipe, build, monkeypatch):
    """Training with replayed routing: the training forward computes the logprobs scoring does, every
    router replays once in the forward and once in the recomputed MoE block of the backward, the gradient
    is repeatable, and it is the same with and without that recompute."""
    engine = build(make_recipe(overrides=REPLAY), checks.PackReplayEngine)
    engine.replay_when_scoring = True  # scoring and training run the same rows
    datums = _with_synthetic_routing(checks.synthetic_datums(4, seq_length=SEQ_LENGTH, vocab_size=VOCAB_SIZE), engine)
    for index, (datum, logprobs) in enumerate(zip(datums, engine.forward_only(datums).logprobs)):
        old = logprobs.detach().cpu().float()
        datum.old_logprobs = old
        datum.reference_logprobs = old.clone()
        datum.rollout_logprobs = old.clone()
        # +1 / -1 so the policy gradient does not vanish while the ratio is 1.
        datum.advantages = torch.full_like(old, 1.0 if index % 2 == 0 else -1.0)
    active_tokens = sum(int(datum.loss_mask.sum()) for datum in datums)
    kwargs = {"clip_low": 0.2, "clip_high": 0.2, "kl_beta": 0.0, "tis_coef": 1.5}

    counts: dict[str, int] = {}
    original = RouterReplay.get_replay_topk

    def counting(self, *args, **keywords):
        # A router without an action routes natively (the MTP head's router is not replayed).
        if self.router_replay_action is not None:
            counts[self.router_replay_action.name] = counts.get(self.router_replay_action.name, 0) + 1
        return original(self, *args, **keywords)

    monkeypatch.setattr(RouterReplay, "get_replay_topk", counting)

    def train(recompute: bool) -> dict:
        for chunk in engine.model:
            for module in chunk.modules():
                if isinstance(module, MoELayer):
                    module.moe_layer_recompute = recompute
        counts.clear()
        output = engine.forward_backward(datums, loss_fn="ppo_clip", loss_kwargs=kwargs)
        step = engine.optim_step(AdamParams(learning_rate=0.0))
        routers = len(engine._router_replay.routers)
        microbatches = counts.get("REPLAY_FORWARD", 0) // max(routers, 1)
        expected_backward = counts.get("REPLAY_FORWARD", 0) if recompute else 0
        wrong = torch.tensor(
            int(
                counts.get("REPLAY_BACKWARD", 0) != expected_backward
                or counts.get("REPLAY_FORWARD", 0) != routers * microbatches
                or (routers > 0 and microbatches == 0)
            ),
            device="cuda",
        )
        torch.distributed.all_reduce(wrong)
        return {
            "loss_sum": output.loss_sum,
            "logprob_gap": output.metrics["abs_logprob_diff_sum"] / active_tokens,
            "grad_norm": step["grad_norm"],
            "updated": step["update_successful"],
            "ranks_with_wrong_router_calls": int(wrong.item()),
            "router_calls_on_rank_0": dict(counts),
        }

    first = train(recompute=True)
    repeat = train(recompute=True)
    plain = train(recompute=False)
    print_rank_0(f"[router replay] training with recompute {first}; repeated {repeat}; without recompute {plain}")
    for run in (first, repeat, plain):
        assert run["updated"] and math.isfinite(run["grad_norm"]) and run["grad_norm"] > 0
        assert run["ranks_with_wrong_router_calls"] == 0
    assert first["logprob_gap"] < 1e-6
    assert abs(repeat["grad_norm"] / first["grad_norm"] - 1) < 1e-3
    # Recompute replays the same experts, so the forward loss is the same; the gradient differs by the
    # recompute's own rounding (the order in which expert outputs are combined).
    assert plain["loss_sum"] == first["loss_sum"]
    assert abs(plain["grad_norm"] / first["grad_norm"] - 1) < 1e-2
