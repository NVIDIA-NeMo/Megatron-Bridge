from types import SimpleNamespace

import pytest
import torch
from megatron.core.distributed import DistributedDataParallel
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.transformer.moe.moe_logging import MoEMetricsTracker, get_moe_metrics_tracker
from megatron.core.transformer.moe.router import Router
from megatron.core.transformer.moe.router_replay import RouterReplay

from megatron.bridge.engine import AdamParams, Datum, ForwardBackwardOutput, TrainingEngine, topology_from_recipe
from megatron.bridge.engine.accumulation import AccumulationWindow
from megatron.bridge.engine.batching import MicrobatchMapping, SequenceMapping, local_sample_count
from megatron.bridge.engine.datum import NormalizationPolicy, PreparedMicrobatch
from megatron.bridge.engine.engine import (
    Topology,
    _build_frozen_model,
    _freeze_moe_routers,
    _release_ddp_autograd_refs,
    _SharedRuntime,
)
from megatron.bridge.engine.optim import zero_gradients
from megatron.bridge.engine.recipes import check_supported, data_parallel_size
from megatron.bridge.engine.router_replay import RouterReplayState


def _recipe_like() -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            virtual_pipeline_model_parallel_size=None,
            context_parallel_size=8,
            expert_model_parallel_size=16,
            expert_tensor_parallel_size=1,
            vocab_size=248320,
            seq_length=131072,
        ),
        ddp=SimpleNamespace(use_megatron_fsdp=False),
        dist=SimpleNamespace(
            lazy_mpu_init=False, use_megatron_fsdp=False, use_torch_fsdp2=False, use_decentralized_pg=False
        ),
        batch_layout="thd",
        pad_to_max_length=False,
        mtp_target_scope="primary",
    )


def _unbuilt_engine(trainable: bool = True, closed: bool = False) -> TrainingEngine:
    engine = TrainingEngine.__new__(TrainingEngine)
    engine._trainable = trainable
    engine._closed = closed
    engine._output_head = "lm"
    engine._resident = True
    engine._offloaded_bytes = 0
    engine._moe_metrics_tracker = MoEMetricsTracker()
    engine._router_replay = RouterReplayState([])
    engine._runtime = SimpleNamespace(topology=Topology(1, 1, 1, None, 1, 1, None, False))
    return engine


def _datums() -> list[Datum]:
    return [Datum(input_ids=torch.arange(3), target_ids=torch.arange(1, 4), loss_mask=torch.ones(3))]


def _prepared(mapping) -> PreparedMicrobatch:
    ids = torch.arange(4).unsqueeze(0)
    return PreparedMicrobatch(
        input_ids=ids,
        target_ids=ids,
        position_ids=ids,
        loss_mask=torch.ones(1, 4),
        padding_mask=torch.zeros(1, 4, dtype=torch.bool),
        packed_seq_params=None,
        mapping=mapping,
    )


def test_router_replay_layers_use_the_recipes_layer_index():
    RouterReplay.clear_global_router_replay_instances()
    try:
        routers = [RouterReplay() for _ in range(3)]
        for router, number in zip(routers, (2, 4, 6)):
            router.layer_number = number
        engine = _unbuilt_engine()
        engine._router_replay = RouterReplayState(routers)
        engine._recipe = SimpleNamespace(router_replay=True, router_replay_layer_index=None)
        assert engine.router_replay_layers == [1, 3, 5]

        engine._recipe.router_replay_layer_index = lambda layer: layer // 2
        assert engine.router_replay_layers == [0, 1, 2]

        engine._recipe.router_replay_layer_index = lambda layer: 0
        with pytest.raises(ValueError, match="router_replay_layer_index"):
            engine.router_replay_layers

        engine._recipe.router_replay = False
        assert engine.router_replay_layers == []
    finally:
        RouterReplay.clear_global_router_replay_instances()


def test_check_supported_accepts_detached_mtp():
    recipe = _recipe_like()
    recipe.model.mtp_detach_heads = True
    recipe.model.mtp_num_layers = 1
    with pytest.raises(ValueError, match="mtp_normalize_loss_by_main_tokens"):
        check_supported(recipe)
    recipe.model.mtp_normalize_loss_by_main_tokens = True
    check_supported(recipe)


def test_check_supported_accepts_baseline_shape():
    check_supported(_recipe_like())


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: setattr(r.dist, "lazy_mpu_init", True), "lazy_mpu_init"),
        (lambda r: setattr(r.dist, "use_torch_fsdp2", True), "FSDP"),
        (lambda r: setattr(r.ddp, "use_megatron_fsdp", True), "FSDP"),
        (lambda r: setattr(r.model, "gtp_weight_remat_size", 2), "GTP"),
        (lambda r: setattr(r.model, "expert_gtp_weight_remat_size", 2), "GTP"),
        (lambda r: setattr(r.model, "vocab_size", None), "vocab_size"),
        (lambda r: setattr(r.model, "seq_length", None), "seq_length"),
        (lambda r: setattr(r, "batch_layout", "sbhd"), "batch_layout"),
        (lambda r: setattr(r, "mtp_target_scope", "response"), "mtp_target_scope"),
        (lambda r: setattr(r, "freeze_moe_router", True), "freeze_moe_router needs an MoE model"),
    ],
)
def test_check_supported_rejects_each_violation(mutate, message):
    recipe = _recipe_like()
    mutate(recipe)
    with pytest.raises(ValueError, match=message):
        check_supported(recipe)


def _pipeline_recipe_like() -> SimpleNamespace:
    recipe = _recipe_like()
    recipe.model.pipeline_model_parallel_size = 2
    recipe.pad_to_max_length = True
    return recipe


def test_check_supported_accepts_pipeline_parallelism_with_padded_packs():
    check_supported(_pipeline_recipe_like())


def test_check_supported_accepts_virtual_pipeline_stages():
    recipe = _pipeline_recipe_like()
    recipe.model.virtual_pipeline_model_parallel_size = 2
    check_supported(recipe)


def test_check_supported_accepts_content_sized_packs_with_variable_transfers():
    recipe = _pipeline_recipe_like()
    recipe.pad_to_max_length = False
    recipe.model.variable_seq_lengths = True
    recipe.router_replay = True
    recipe.model.num_moe_experts = 256
    check_supported(recipe)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: setattr(r, "pad_to_max_length", False), "pad_to_max_length"),
        (
            lambda r: (
                setattr(r.model, "virtual_pipeline_model_parallel_size", 2),
                setattr(r.model, "microbatch_group_size_per_vp_stage", 1),
            ),
            "microbatch_group_size_per_vp_stage",
        ),
    ],
)
def test_check_supported_rejects_unsupported_pipeline_modes(mutate, message):
    recipe = _pipeline_recipe_like()
    recipe.model.num_moe_experts = 256
    mutate(recipe)
    with pytest.raises(ValueError, match=message):
        check_supported(recipe)


def _pipeline_engine(monkeypatch, *, last_stage: bool) -> TrainingEngine:
    engine = _unbuilt_engine()
    stage = SimpleNamespace(rank=lambda: 1 if last_stage else 0, size=lambda: 2)
    engine._runtime = SimpleNamespace(
        topology=Topology(16, 1, 2, None, 4, 8, None, False), pg_collection=SimpleNamespace(pp=stage)
    )
    engine._model = []
    engine._recipe = SimpleNamespace(model=SimpleNamespace(), mtp_target_scope="primary")
    engine.preprocess = lambda data, training: ["mb"]
    engine.check_microbatches = lambda microbatches: None
    engine.postprocess_forward_only = lambda mbs, scores, gather_output: "scores"
    monkeypatch.setattr("megatron.bridge.engine.engine.run_forward_only", lambda model, mbs, **kwargs: [])
    # Stand-in for the collective: the last stage's value arrives everywhere.
    monkeypatch.setattr("megatron.bridge.engine.engine.broadcast_from_last_stage", lambda value, group: "scores")
    return engine


def test_forward_only_with_pipeline_stages_delivers_the_last_stages_scores(monkeypatch):
    last = _pipeline_engine(monkeypatch, last_stage=True)
    first = _pipeline_engine(monkeypatch, last_stage=False)
    # Only the last stage has scores to postprocess; without the broadcast the others return None.
    assert last.forward_only(_datums(), broadcast_output=False) == "scores"
    assert first.forward_only(_datums(), broadcast_output=False) is None
    assert first.forward_only(_datums()) == "scores"


def test_training_with_pipeline_stages_counts_on_the_last_stage_and_shares_totals_at_optim_step(monkeypatch):
    summary = ForwardBackwardOutput(loss_sum=6.0, num_loss_tokens=12, num_samples=3)
    engines = {}
    for last_stage in (True, False):
        engine = engines[last_stage] = _pipeline_engine(monkeypatch, last_stage=last_stage)
        engine._recipe.ddp = SimpleNamespace(overlap_grad_reduce=False)
        engine._window = AccumulationWindow()
        engine.postprocess_forward_backward = lambda mbs, loss_sum, tokens, metrics: summary
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.run_forward_backward",
        lambda model, mbs, loss_method, **kwargs: (torch.tensor(6.0), torch.tensor(12), {}),
    )
    # Stand-in for the collective: the last stage's value arrives everywhere.
    monkeypatch.setattr("megatron.bridge.engine.engine.broadcast_from_last_stage", lambda value, group: summary)
    last, first = engines[True], engines[False]
    assert last.forward_backward(_datums(), broadcast_output=False) is summary
    assert first.forward_backward(_datums(), broadcast_output=False) is None
    assert first.forward_backward(_datums()) is summary
    # The first stage's window is open but holds no counts until optim_step delivers the totals.
    assert (last._window.num_loss_tokens, last._window.num_samples) == (12, 3)
    assert first._window.is_open and first._window.num_loss_tokens == 0

    first._model, first._optimizer, first._step, first._warned_unscaled_aux = [], None, 0, False
    first._finalize_model_grads_func = None
    first._recipe.model = SimpleNamespace()
    scales = []
    monkeypatch.setattr("megatron.bridge.engine.engine.broadcast_from_last_stage", lambda value, group: (12, 3, 6.0))
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.finalize_and_step",
        lambda model, optimizer, *, finalize_model_grads_func, scale, adam_params: (
            scales.append(scale) or (True, 1.0, 0)
        ),
    )
    monkeypatch.setattr("megatron.bridge.engine.engine.zero_gradients", lambda model, optimizer: None)
    result = first.optim_step(AdamParams(1e-5))
    assert scales == [1.0 / 12] and result["num_loss_tokens"] == 12.0 and result["loss_sum"] == 6.0


def test_data_parallel_size_and_topology(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "16")
    recipe = _recipe_like()
    assert data_parallel_size(recipe) == 2
    assert topology_from_recipe(recipe) == Topology(16, 1, 1, None, 8, 16, 1, False)
    recipe.model.context_parallel_size = 4
    assert topology_from_recipe(recipe) != topology_from_recipe(_recipe_like())
    recipe.model.context_parallel_size = 3
    with pytest.raises(ValueError, match="not a multiple of the recipe's minimum GPU count 48"):
        data_parallel_size(recipe)


def test_constructor_by_name_resolves_applies_overrides_then_initializes(monkeypatch):
    import megatron.bridge.engine.engine as engine_module

    resolved = SimpleNamespace(optimizer=SimpleNamespace(lr=2e-5), router_replay=False)
    seen = {}
    monkeypatch.setattr(
        engine_module,
        "resolve_recipe",
        lambda model, **kwargs: seen.update(model=model, **kwargs) or resolved,
    )
    monkeypatch.setattr(
        TrainingEngine, "_init_from_recipe", lambda self, recipe, **kwargs: seen.update(recipe=recipe, init=kwargs)
    )

    TrainingEngine(
        "/models/qwen35",
        seq_length=32768,
        checkpoint_path="/ckpt",
        hardware="GB300",
        overrides={"optimizer.lr": 1e-6, "router_replay": True},
        trainable=False,
    )

    assert seen["model"] == "/models/qwen35"
    assert (seen["seq_length"], seen["hardware"], seen["hf_revision"]) == (32768, "GB300", None)
    assert seen["recipe"] is resolved
    assert (resolved.optimizer.lr, resolved.router_replay) == (1e-6, True)
    assert seen["init"]["checkpoint_path"] == "/ckpt"
    assert seen["init"]["trainable"] is False
    assert seen["init"]["output_head"] == "lm"


def test_loss_dispatch_resolves_predefined_and_subclass_methods():
    class MyEngine(TrainingEngine):
        def my_loss(self, batch, output):
            return torch.zeros(())

    engine = MyEngine.__new__(MyEngine)
    assert engine.resolve_loss_method("cross_entropy").__func__ is TrainingEngine.cross_entropy
    assert engine.resolve_loss_method("ppo_clip").__func__ is TrainingEngine.ppo_clip
    assert engine.resolve_loss_method("my_loss")(None, None).item() == 0.0


class _LogitsEngine(TrainingEngine):
    def logits_loss(self, batch, output, scale=1.0):
        return torch.zeros(())


def test_forward_backward_passes_return_logits_to_the_schedule(monkeypatch):
    engine = _unbuilt_engine()
    engine.__class__ = _LogitsEngine
    engine._recipe = SimpleNamespace(
        model=SimpleNamespace(mtp_num_layers=0),
        ddp=SimpleNamespace(overlap_grad_reduce=False),
        mtp_target_scope="primary",
    )
    engine._runtime.pg_collection = SimpleNamespace(dp_cp=None, dp=None)
    engine._model = []
    engine._window = AccumulationWindow()
    engine.preprocess = lambda data, training: [_prepared(mapping=object())]
    engine.check_microbatches = lambda microbatches: None
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group=None: None)
    seen = []
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.run_forward_backward",
        lambda model, mbs, loss_method, **kwargs: (
            seen.append(kwargs["return_logits"]) or (torch.tensor(6.0), torch.tensor(3), {})
        ),
    )
    engine.forward_backward(_datums())
    engine.forward_backward(_datums(), loss_fn="logits_loss")
    engine.forward_backward(_datums(), loss_fn="logits_loss", loss_kwargs={"scale": 2.0}, return_logits=True)
    assert seen == [False, False, True]

    engine._output_head = "value"
    with pytest.raises(ValueError, match="value-head engine has no logits"):
        engine.forward_backward(_datums(), loss_fn="logits_loss", return_logits=True)
    engine._output_head = "lm"
    engine._recipe.model.vision_config = object()
    with pytest.raises(NotImplementedError, match="multimodal"):
        engine.forward_backward(_datums(), loss_fn="logits_loss", return_logits=True)
    with pytest.raises(NotImplementedError, match="return_logits"):
        engine.forward_only(_datums(), return_logits=True)


@pytest.mark.parametrize(
    "name",
    ["optim_step", "close", "recipe", "preprocess", "postprocess", "_build", "", "does_not_exist", "normalization"],
)
def test_loss_dispatch_rejects_reserved_private_and_unknown_names(name):
    engine = _unbuilt_engine()
    with pytest.raises(ValueError):
        engine.resolve_loss_method(name)


def test_forward_backward_runs_pipeline_and_opens_window(monkeypatch):
    engine = _unbuilt_engine()
    with pytest.raises(ValueError, match="loss method"):
        engine.forward_backward(_datums(), loss_fn="nope")
    calls = []
    engine._recipe = SimpleNamespace(
        model=SimpleNamespace(), ddp=SimpleNamespace(overlap_grad_reduce=False), mtp_target_scope="primary"
    )
    engine._runtime.pg_collection = None
    engine._model = []
    engine._window = AccumulationWindow()
    engine.preprocess = lambda data, training: calls.append(("preprocess", training)) or ["mb"]
    engine.check_microbatches = lambda microbatches: calls.append(("check", microbatches))
    engine.postprocess_forward_backward = lambda mbs, loss_sum, tokens, metrics: ForwardBackwardOutput(
        loss_sum=float(loss_sum),
        num_loss_tokens=int(tokens),
        metrics={k: float(v) for k, v in metrics.items()},
        num_samples=2,
    )
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.run_forward_backward",
        lambda model, mbs, loss_method, **kwargs: (
            calls.append(("run", kwargs["mrope"]))
            or (
                torch.tensor(6.0),
                torch.tensor(3),
                {"clipped_tokens": torch.tensor(1.0)},
            )
        ),
    )
    out = engine.forward_backward(_datums())
    assert out == ForwardBackwardOutput(
        loss_sum=6.0, num_loss_tokens=3, metrics={"clipped_tokens": 1.0}, num_samples=2
    )
    assert calls == [("preprocess", True), ("check", ["mb"]), ("run", False)]
    assert engine._window.is_open and engine._window.num_loss_tokens == 3 and engine._window.num_samples == 2


def test_postprocess_forward_backward_keeps_large_token_counts_exact(monkeypatch):
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(model=SimpleNamespace(), mtp_target_scope="primary")
    engine._runtime.pg_collection = SimpleNamespace(dp_cp=None, dp=None)
    reduced = []
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group=None: reduced.append(tensor.dtype))
    foreign = [_prepared(mapping=object())]
    count = 2**24 + 1
    out = engine.postprocess_forward_backward(foreign, torch.tensor(1.5), torch.tensor(count, dtype=torch.int64), {})
    assert out == ForwardBackwardOutput(loss_sum=1.5, num_loss_tokens=count)  # counts unknown -> None
    assert reduced == [torch.float64]
    metrics = {"b": torch.tensor(2.0), "a": torch.tensor(1.0)}
    out = engine.postprocess_forward_backward(foreign, torch.tensor(1.5), torch.tensor(4), metrics)
    assert out.metrics == {"a": 1.0, "b": 2.0} and out.num_loss_tokens == 4
    # A coupled MTP head gets its count too.
    engine._recipe.model = SimpleNamespace(mtp_num_layers=1, mtp_detach_heads=False)
    out = engine.postprocess_forward_backward(foreign, torch.tensor(1.5), torch.tensor(4), metrics)
    assert out.num_mtp_tokens == 4 and out.metrics == {"a": 1.0, "b": 2.0}
    assert out.num_samples is None
    assert reduced == [torch.float64] * 3  # one float64 collective per call


def test_local_sample_count_reads_the_default_mapping_only():
    assert local_sample_count([_prepared(mapping=object())]) is None
    two = MicrobatchMapping(
        segments=[SequenceMapping(index=0, offset=0, length=2), SequenceMapping(index=1, offset=2, length=2)],
        total_tokens=4,
        cp_indices=torch.arange(4),
    )
    filler = MicrobatchMapping(segments=[], total_tokens=0, cp_indices=torch.tensor([]), filler=True)
    assert local_sample_count([_prepared(mapping=two), _prepared(mapping=filler)]) == 2


def test_unknown_sample_count_under_sample_mean_discards_the_window(monkeypatch):
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(
        model=SimpleNamespace(), ddp=SimpleNamespace(overlap_grad_reduce=False), mtp_target_scope="primary"
    )
    engine._runtime.pg_collection = None
    engine._model = []
    engine._optimizer = None
    engine._window = AccumulationWindow()
    engine.preprocess = lambda data, training: [_prepared(mapping=object())]
    engine.check_microbatches = lambda microbatches: None
    engine.postprocess_forward_backward = lambda mbs, loss_sum, tokens, metrics: ForwardBackwardOutput(
        loss_sum=float(loss_sum), num_loss_tokens=int(tokens)
    )
    ran = []
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.run_forward_backward",
        lambda model, mbs, loss_method, **kwargs: ran.append(1) or (torch.tensor(6.0), torch.tensor(3), {}),
    )
    monkeypatch.setattr("megatron.bridge.engine.engine.zero_gradients", lambda model, optimizer: None)
    engine.normalization = NormalizationPolicy.SAMPLE_MEAN
    with pytest.raises(ValueError, match="needs num_samples"):
        engine.forward_backward(_datums())
    assert ran == [1] and not engine._window.is_open  # the call ran; its window was discarded
    engine.normalization = NormalizationPolicy.TOKEN_MEAN
    engine.forward_backward(_datums())
    assert ran == [1, 1] and engine._window.num_samples == 0


def test_overlap_grad_reduce_is_an_explicit_placeholder():
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(ddp=SimpleNamespace(overlap_grad_reduce=True))
    with pytest.raises(NotImplementedError, match="overlap_grad_reduce"):
        engine.forward_backward(_datums())


def test_unnormalized_step_with_aux_losses_warns_once_and_proceeds(monkeypatch, caplog):
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(model=SimpleNamespace(mtp_num_layers=1, mtp_detach_heads=False))
    engine._model = []
    engine._optimizer = None
    engine._window = AccumulationWindow()
    engine._warned_unscaled_aux = False
    engine._finalize_model_grads_func = lambda model, num_tokens: None
    engine._step = 0
    engine.normalization = NormalizationPolicy.NONE
    scales = []
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.finalize_and_step",
        lambda model, optimizer, *, finalize_model_grads_func, scale, adam_params: (
            scales.append(scale) or (True, 1.0, 0)
        ),
    )
    monkeypatch.setattr("megatron.bridge.engine.engine.zero_gradients", lambda model, optimizer: None)
    for _ in range(2):
        engine._window.add(num_loss_tokens=10, num_samples=1, loss_sum=1.0)
        with caplog.at_level("WARNING", logger="megatron.bridge.engine.engine"):
            engine.optim_step(AdamParams(1e-5))
    assert scales == [None, None]  # nothing normalized by the engine
    assert sum("mtp_grad_scale_func" in record.message for record in caplog.records) == 1


def test_a_detached_mtp_head_is_divided_by_its_own_token_count(monkeypatch):
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(
        model=SimpleNamespace(mtp_num_layers=1, mtp_detach_heads=True),
        ddp=SimpleNamespace(overlap_grad_reduce=False),
        mtp_target_scope="all_valid",
    )
    engine._runtime.pg_collection = SimpleNamespace(dp_cp=None, dp=None)
    engine._model = []
    engine._optimizer = SimpleNamespace(grad_norms_by_group={"mtp": 0.5})
    engine._window = AccumulationWindow()
    engine._warned_unscaled_aux = False
    engine._finalize_model_grads_func = None
    engine._step = 0
    padded = _prepared(mapping=object())
    padded.padding_mask[0, 3] = True
    engine.preprocess = lambda data, training: [_prepared(mapping=object()), padded]
    engine.check_microbatches = lambda microbatches: None
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group=None: None)
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.run_forward_backward",
        lambda model, mbs, loss_method, **kwargs: (torch.tensor(6.0), torch.tensor(3), {"m": torch.tensor(2.0)}),
    )
    out = engine.forward_backward(_datums())
    # Every non-padded position, not the 3 primary ones; the metric keeps its own slot.
    assert out.num_mtp_tokens == 7 and out.metrics == {"m": 2.0}
    assert engine._window.num_mtp_tokens == 7

    head_factors = []
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.scale_gradient_group",
        lambda model, group, factor: head_factors.append((group, factor)),
    )
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.finalize_and_step",
        lambda model, optimizer, *, finalize_model_grads_func, scale, adam_params: (True, 1.0, 0),
    )
    monkeypatch.setattr("megatron.bridge.engine.engine.zero_gradients", lambda model, optimizer: None)
    result = engine.optim_step(AdamParams(1e-5))
    # Everything is then scaled by 1/3 (primary tokens); the head ends at 1/7.
    assert head_factors == [("mtp", pytest.approx(3 / 7))]
    assert result["mtp_grad_norm"] == 0.5 and result["grad_norm"] == 1.0

    # A custom postprocess that leaves the head's count out discards the window.
    engine.postprocess_forward_backward = lambda mbs, loss_sum, tokens, metrics: ForwardBackwardOutput(
        loss_sum=float(loss_sum), num_loss_tokens=int(tokens), num_samples=2
    )
    with pytest.raises(ValueError, match="num_mtp_tokens"):
        engine.forward_backward(_datums())
    assert not engine._window.is_open


def test_optim_step_requires_open_window():
    engine = _unbuilt_engine()
    engine._window = AccumulationWindow()
    with pytest.raises(RuntimeError, match="without a preceding forward_backward"):
        engine.optim_step(AdamParams(1e-5))


def test_forward_only_runs_preprocess_check_then_postprocess(monkeypatch):
    engine = _unbuilt_engine()
    calls = []
    engine.preprocess = lambda data, training: calls.append(("preprocess", training)) or ["mb"]
    engine.check_microbatches = lambda microbatches: calls.append(("check", microbatches))
    engine.postprocess_forward_only = lambda mbs, logprobs, gather_output: (
        calls.append(("post", gather_output)) or "out"
    )
    engine._runtime.pg_collection = None
    engine._model = []
    # A builder-backed config carries position_embedding_type itself; the built model's config does not.
    engine._recipe = SimpleNamespace(
        model=SimpleNamespace(position_embedding_type="mrope"), mtp_target_scope="primary"
    )
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.run_forward_only",
        lambda model, mbs, pg_collection, mrope, mtp_target_scope, output_head, router_replay: (
            calls.append(("run", mrope)) or [output_head]
        ),
    )
    assert engine.forward_only(_datums(), gather_output=False) == "out"
    assert calls == [("preprocess", False), ("check", ["mb"]), ("run", True), ("post", False)]
    # Each compute call installs the engine's own MoE metrics tracker (per-layer buffers differ per model).
    assert get_moe_metrics_tracker() is engine._moe_metrics_tracker


def test_check_microbatches_passes_the_replayable_shape(monkeypatch):
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(
        batch_layout="thd", model=SimpleNamespace(vocab_size=100, moe_router_topk=8, num_moe_experts=256)
    )
    engine._runtime.pg_collection = SimpleNamespace(dp=None)
    seen = {}
    monkeypatch.setattr("megatron.bridge.engine.engine.check_microbatches", lambda mbs, **kwargs: seen.update(kwargs))
    # Recipe without router_replay: routing cannot be replayed, whatever routers exist.
    engine._recipe.router_replay = False
    engine.check_microbatches(["mb"])
    assert seen["routed_shape"] is None and seen["num_experts"] == 256
    # With the knob on, the shape is (replayable routers, topk).
    engine._recipe.router_replay = True
    engine._router_replay = SimpleNamespace(num_layers=40)
    engine.check_microbatches(["mb"])
    assert seen["routed_shape"] == (40, 8)
    with pytest.raises(ValueError, match="no microbatches"):
        engine.check_microbatches([])


@pytest.mark.parametrize(("count", "nearest"), [(1, "per replica: 2"), (3, "2 or 4"), (5, "4 or 6")])
def test_check_microbatches_explains_the_count_virtual_pipeline_stages_need(monkeypatch, count, nearest):
    # Two pipeline stages with two virtual stages each; Megatron groups the microbatches by two.
    engine = _unbuilt_engine()
    engine._runtime = SimpleNamespace(
        topology=Topology(16, 1, 2, 2, 8, 8, None, False),
        pg_collection=SimpleNamespace(dp=SimpleNamespace(size=lambda: 1)),
    )
    engine._recipe = SimpleNamespace(
        batch_layout="thd", router_replay=False, model=SimpleNamespace(vocab_size=100, variable_seq_lengths=True)
    )
    engine._model = ["chunk", "chunk"]
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.get_model_config",
        lambda chunk: SimpleNamespace(microbatch_group_size_per_vp_stage=2),
    )
    monkeypatch.setattr("megatron.bridge.engine.engine.check_microbatches", lambda mbs, **kwargs: None)
    with pytest.raises(ValueError, match=nearest):
        engine.check_microbatches(["mb"] * count)
    engine.check_microbatches(["mb"] * 4)


def test_value_head_engine_defaults_to_value_loss_and_rejects_export(monkeypatch):
    engine = _unbuilt_engine()
    engine._output_head = "value"
    engine._recipe = SimpleNamespace(
        model=SimpleNamespace(), ddp=SimpleNamespace(overlap_grad_reduce=False), mtp_target_scope="primary"
    )
    engine._runtime.pg_collection = None
    engine._model = []
    engine._window = AccumulationWindow()
    engine.preprocess = lambda data, training: ["mb"]
    engine.check_microbatches = lambda microbatches: None
    engine.postprocess_forward_backward = lambda mbs, loss_sum, tokens, metrics: ForwardBackwardOutput(
        float(loss_sum), int(tokens), num_samples=1
    )
    seen = []
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.run_forward_backward",
        lambda model, mbs, loss_method, **kwargs: (
            seen.append((loss_method.__func__, kwargs["output_head"])) or (torch.tensor(1.0), torch.tensor(2), {})
        ),
    )
    engine.forward_backward(_datums())
    assert seen == [(TrainingEngine.value_loss, "value")]
    with pytest.raises(NotImplementedError, match="value-head"):
        engine.export(path="/x")


def test_from_recipe_validates_output_head():
    with pytest.raises(ValueError, match="output_head"):
        TrainingEngine.from_recipe(_recipe_like(), output_head="reward")


def test_frozen_engine_rejects_training_apis():
    engine = _unbuilt_engine(trainable=False)
    with pytest.raises(RuntimeError, match="trainable=False"):
        engine.forward_backward(_datums())
    with pytest.raises(RuntimeError, match="trainable=False"):
        engine.optim_step(None)


def test_closed_engine_rejects_calls():
    engine = _unbuilt_engine(closed=True)
    with pytest.raises(RuntimeError, match="closed"):
        engine.forward_only(_datums())
    with pytest.raises(RuntimeError, match="closed"):
        engine.cpu()


def test_offloaded_engine_rejects_compute_and_state_calls(monkeypatch):
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(ddp=SimpleNamespace(), optimizer=SimpleNamespace())
    engine._optimizer = None
    engine._model = []
    engine._window = AccumulationWindow()
    engine._pending_save = None
    engine._host_state = None
    moves = []
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.offload_to_cpu", lambda *a, **k: moves.append(("cpu", k)) or 1234
    )
    monkeypatch.setattr("megatron.bridge.engine.engine.reload_to_cuda", lambda *a, **k: moves.append(("cuda", k)) or 0)
    assert engine.device == "cuda" and engine.offloaded_bytes == 0
    assert engine.cpu() is engine and engine.device == "cpu"
    assert engine.offloaded_bytes == 1234
    engine.cpu()  # idempotent: no second move
    assert moves == [("cpu", {"keep_gradients": False})]
    for call in (
        lambda: engine.forward_only(_datums()),
        lambda: engine.forward_backward(_datums()),
        lambda: engine.optim_step(None),
        lambda: engine.zero_grad(),
        lambda: engine.save_state("x"),
        lambda: engine.load_state("x"),
        lambda: engine.export(),
    ):
        with pytest.raises(RuntimeError, match="cuda\\(\\) first"):
            call()
    assert engine.cuda() is engine and engine.device == "cuda" and engine.offloaded_bytes == 0
    engine.cuda()
    assert moves == [("cpu", {"keep_gradients": False}), ("cuda", {})]


def test_cpu_rejects_unsupported_modes_before_moving(monkeypatch):
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(ddp=SimpleNamespace(nccl_ub=True), optimizer=SimpleNamespace())
    engine._optimizer = None
    engine._model = []
    monkeypatch.setattr("megatron.bridge.engine.engine.offload_to_cpu", lambda *a, **k: pytest.fail("moved"))
    with pytest.raises(NotImplementedError, match="nccl_ub"):
        engine.cpu()
    assert engine.device == "cuda"


def test_cpu_rejects_an_open_window_when_mxfp8_gathers_share_the_gradient_buffer(monkeypatch):
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(
        ddp=SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=True, overlap_param_gather=True),
        optimizer=SimpleNamespace(),
    )
    engine._model = []
    engine._pending_save = None
    engine._optimizer = None
    engine._host_state = None
    engine._window = AccumulationWindow()
    engine._window.add(num_loss_tokens=10, num_samples=1, loss_sum=1.0)
    moves = []
    monkeypatch.setattr("megatron.bridge.engine.engine.offload_to_cpu", lambda *a, **k: moves.append(k) or 0)
    with pytest.raises(NotImplementedError, match="open accumulation window"):
        engine.cpu()
    assert engine.device == "cuda" and moves == []
    engine._window = AccumulationWindow()  # between updates the same recipe moves
    engine.cpu()
    assert engine.device == "cpu" and moves == [{"keep_gradients": False}]


def test_overlapped_param_gathers_finish_before_weights_are_read_or_moved(monkeypatch):
    events = []
    overlapped, plain = (DistributedDataParallel.__new__(DistributedDataParallel) for _ in range(2))
    for chunk in (overlapped, plain):
        torch.nn.Module.__init__(chunk)  # cpu() walks the chunks' parameters
    overlapped.use_forward_hook, plain.use_forward_hook = True, False
    overlapped.start_param_sync = lambda force_sync: events.append(("gather", force_sync))
    plain.start_param_sync = lambda force_sync: pytest.fail("this chunk does not overlap its gathers")
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(ddp=SimpleNamespace(), optimizer=SimpleNamespace())
    engine._model = [overlapped, plain]
    engine._optimizer = SimpleNamespace(prepare_model_params_for_param_sync=lambda: events.append("prepare"))
    engine._window = AccumulationWindow()
    engine._pending_save = None
    engine._host_state = None
    engine._step = 0
    engine._peft = None
    engine._async_checkpoint_state = None
    engine._export_state = object()
    engine._runtime.pg_collection = None
    target = "megatron.bridge.engine.engine."
    monkeypatch.setattr(target + "save_engine_state", lambda *a, **k: events.append("save") or SimpleNamespace())
    monkeypatch.setattr(target + "load_engine_state", lambda *a, **k: events.append("load") or (0, None))
    monkeypatch.setattr(target + "export_hf_weights", lambda *a, **k: events.append("export"))
    monkeypatch.setattr(target + "offload_to_cpu", lambda *a, **k: events.append("cpu") or 0)
    engine.save_state("/a")
    engine.load_state("/a")
    engine.export(path="/a")
    engine.cpu()
    gather = ["prepare", ("gather", True)]
    assert events == gather + ["save"] + gather + ["load"] + gather + ["export"] + gather + ["cpu"]


def test_forward_backward_tells_the_schedule_which_call_starts_an_update(monkeypatch):
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(
        model=SimpleNamespace(mtp_num_layers=0),
        ddp=SimpleNamespace(overlap_grad_reduce=False),
        mtp_target_scope="primary",
    )
    engine._runtime.pg_collection = SimpleNamespace(dp_cp=None, dp=None)
    engine._model = []
    engine._window = AccumulationWindow()
    engine.preprocess = lambda data, training: [_prepared(mapping=object())]
    engine.check_microbatches = lambda microbatches: None
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda tensor, group=None: None)
    first_calls = []
    monkeypatch.setattr(
        "megatron.bridge.engine.engine.run_forward_backward",
        lambda model, mbs, loss_method, **kwargs: (
            first_calls.append(kwargs["first_call_of_update"]) or (torch.tensor(6.0), torch.tensor(3), {})
        ),
    )
    engine.forward_backward(_datums())
    engine.forward_backward(_datums())
    assert first_calls == [True, False]


def _zeroed_chunk(events, *, load_balancing="none", modules=()):
    config = SimpleNamespace(moe_router_enable_expert_bias=False, moe_router_load_balancing_type=load_balancing)
    return SimpleNamespace(
        config=config, modules=lambda: list(modules), zero_grad_buffer=lambda: events.append("zero buffer")
    )


def test_zero_gradients_clears_the_routers_counts_of_the_dropped_window():
    # Megatron clears these when gradients are finalized; a window dropped by zero_grad has no finalization.
    events = []
    router = SimpleNamespace(reset_global_aux_loss_tracker=lambda: events.append("reset router counts"))
    chunk = _zeroed_chunk(events, load_balancing="global_aux_loss", modules=[router])
    zero_gradients([chunk], None)
    assert events == ["zero buffer", "reset router counts"]


def test_zero_gradients_stages_the_weights_after_zeroing():
    events = []
    chunk = _zeroed_chunk(events)
    optimizer = DistributedOptimizer.__new__(DistributedOptimizer)
    optimizer.is_stub_optimizer = False
    optimizer.ddp_config = SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=True, overlap_param_gather=True)
    optimizer.zero_grad = lambda: events.append("zero grad")
    optimizer._copy_main_params_to_param_buffer = lambda: events.append("stage")
    zero_gradients([chunk], optimizer)
    assert events == ["zero buffer", "zero grad", "stage"]


def test_zero_gradients_skips_a_stub_optimizer():
    # A rank whose parameters are all frozen gets a stub optimizer, which has no weights to copy.
    events = []
    chunk = _zeroed_chunk(events)
    optimizer = DistributedOptimizer.__new__(DistributedOptimizer)
    optimizer.is_stub_optimizer = True
    optimizer.zero_grad = lambda: events.append("zero grad")
    zero_gradients([chunk], optimizer)
    assert events == ["zero buffer", "zero grad"]


def test_export_rejects_an_open_window_when_mxfp8_gathers_share_the_gradient_buffer():
    engine = _unbuilt_engine()
    engine._recipe = SimpleNamespace(
        ddp=SimpleNamespace(reuse_grad_buf_for_mxfp8_param_ag=True, overlap_param_gather=True)
    )
    engine._peft = None
    engine._export_state = object()
    engine._window = AccumulationWindow()
    engine._window.add(num_loss_tokens=10, num_samples=1, loss_sum=1.0)
    with pytest.raises(NotImplementedError, match="open accumulation window"):
        engine.export(path="/a")


def test_release_removes_forward_hooks_of_modules_no_longer_in_the_model():
    # Switching LoRA adapters off and on rebuilds ModuleList containers; the old ones still hold a hook.
    removed = []
    chunk = DistributedDataParallel.__new__(DistributedDataParallel)
    chunk.remove_forward_pre_hook_handles = {object(): SimpleNamespace(remove=lambda: removed.append(1))}
    chunk.grad_accs = [object()]
    _release_ddp_autograd_refs(chunk)
    assert removed == [1] and not chunk.remove_forward_pre_hook_handles and not chunk.grad_accs


def test_shared_runtime_tracks_attached_engines():
    runtime = _SharedRuntime(Topology(1, 1, 1, None, 1, 1, None, False), pg_collection=None)
    a, b = _unbuilt_engine(), _unbuilt_engine()
    runtime.attach(a)
    runtime.attach(b)
    assert runtime.num_engines == 2
    runtime.detach(a)
    runtime.detach(a)
    assert runtime.num_engines == 1


def test_frozen_engine_builds_through_bridge_without_ddp(monkeypatch):
    calls = []

    def build(cfg, pg_collection, *, wrap_with_ddp):
        calls.append((cfg, pg_collection, wrap_with_ddp))
        return [torch.nn.Linear(2, 2)]

    monkeypatch.setattr("megatron.bridge.engine.engine._build_distributed_model", build)
    recipe = SimpleNamespace(model=object())
    model = _build_frozen_model(recipe, "pg")
    assert calls == [(recipe, "pg", False)]
    assert not any(parameter.requires_grad for parameter in model[0].parameters())


class _StubRouter(Router):
    def __init__(self, is_mtp_layer: bool) -> None:
        torch.nn.Module.__init__(self)
        self.is_mtp_layer = is_mtp_layer
        self.weight = torch.nn.Parameter(torch.zeros(2, 2))

    def routing(self, logits):
        return logits

    def forward(self, input):
        return input


def test_freeze_moe_routers_fixes_only_the_main_models_router_weights():
    chunk = torch.nn.Module()
    chunk.main_router = _StubRouter(is_mtp_layer=False)
    chunk.mtp_router = _StubRouter(is_mtp_layer=True)
    chunk.linear = torch.nn.Linear(2, 2)
    assert _freeze_moe_routers([chunk]) == [chunk]
    assert not chunk.main_router.weight.requires_grad
    assert chunk.mtp_router.weight.requires_grad and chunk.linear.weight.requires_grad
