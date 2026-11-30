# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Regression tests for optimizer selection, DDP layout and checkpoint state."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.config import (
    DistributedDataParallelConfig,
    OptimizerConfig,
    _validate_and_sync_distributed_optimizer_settings,
)
from megatron.bridge.training.setup import _build_distributed_model
from megatron.bridge.training.utils.optimizer_utils import (
    normalize_optimizer_config,
    uses_distributed_optimizer,
    uses_layer_wise_optimizer,
    uses_padded_layer_wise_layout,
)


pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["muon", "dist_muon", "adaptive_muon", "soap", "lion"])
@pytest.mark.parametrize("source", ["optimizer", "ddp", "layerwise"])
def test_distributed_emerging_optimizer_normalization(name, source):
    cfg = SimpleNamespace(
        optimizer=OptimizerConfig(
            optimizer=name,
            use_distributed_optimizer=source == "optimizer",
            use_layer_wise_distributed_optimizer=source == "layerwise",
        ),
        ddp=DistributedDataParallelConfig(use_distributed_optimizer=source == "ddp"),
    )
    for _ in range(2):
        _validate_and_sync_distributed_optimizer_settings(cfg)
        cfg.optimizer.finalize()
        assert cfg.optimizer.optimizer == name.removeprefix("dist_")
        assert cfg.optimizer.use_layer_wise_distributed_optimizer
        assert not cfg.optimizer.use_distributed_optimizer
        assert not cfg.ddp.use_distributed_optimizer
        assert uses_distributed_optimizer(cfg.optimizer)


@pytest.mark.parametrize("name", ["adam", "sgd", "muon", "lion"])
def test_replicated_optimizer_stays_replicated(name):
    cfg = OptimizerConfig(optimizer=name, use_distributed_optimizer=False)
    normalize_optimizer_config(cfg)
    assert not uses_distributed_optimizer(cfg)


@pytest.mark.parametrize("name", ["adam", "sgd"])
def test_adam_and_sgd_keep_ordinary_distribution(name):
    cfg = SimpleNamespace(
        optimizer=OptimizerConfig(optimizer=name),
        ddp=DistributedDataParallelConfig(use_distributed_optimizer=True),
    )
    _validate_and_sync_distributed_optimizer_settings(cfg)
    assert cfg.optimizer.use_distributed_optimizer
    assert cfg.ddp.use_distributed_optimizer
    assert not uses_layer_wise_optimizer(cfg.optimizer)


@pytest.mark.parametrize("name", ["adam", "sgd", "dist_adam"])
def test_reject_layerwise_adam_or_sgd(name):
    cfg = OptimizerConfig(optimizer=name, use_layer_wise_distributed_optimizer=True)
    with pytest.raises(ValueError, match="Layer-wise distribution requires"):
        cfg.finalize()


@pytest.mark.parametrize("name", ["muonn", "dist_muonn"])
def test_reject_unknown_optimizer_before_distribution_is_changed(name):
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        cfg = OptimizerConfig(optimizer=name, use_distributed_optimizer=True)
        cfg.finalize()


def test_setup_optimizer_normalizes_dist_muon_without_container_validation():
    from megatron.core.optimizer import OptimizerConfig as MCoreOptimizerConfig

    from megatron.bridge.training.config import SchedulerConfig
    from megatron.bridge.training.optim import setup_optimizer

    optimizer_config = MCoreOptimizerConfig(optimizer="dist_muon")
    override_provider = Mock()
    override_provider.build_config_overrides.return_value = None
    model = Mock()

    with (
        patch("megatron.bridge.training.optim.get_model_config", return_value=SimpleNamespace(use_mup=False)),
        patch("megatron.bridge.training.optim.get_megatron_optimizer", return_value=Mock()) as factory,
        patch("megatron.bridge.training.optim.OptimizerParamScheduler"),
    ):
        setup_optimizer(
            optimizer_config,
            SchedulerConfig(),
            model,
            optimizer_config_override_provider=override_provider,
        )

    assert optimizer_config.optimizer == "muon"
    assert optimizer_config.use_layer_wise_distributed_optimizer
    assert not optimizer_config.use_distributed_optimizer
    assert factory.call_args.kwargs["config"] is optimizer_config


def test_reject_layerwise_optimizer_step_overlap():
    cfg = OptimizerConfig(optimizer="dist_muon", overlap_param_gather_with_optimizer_step=True)
    with pytest.raises(ValueError, match="overlap_param_gather_with_optimizer_step"):
        cfg.finalize()


@pytest.mark.parametrize("name,layerwise", [("dist_muon", False), ("muon", True)])
@pytest.mark.parametrize("overlap", [False, True])
def test_layerwise_overlap_configuration(name, layerwise, overlap):
    provider = GPTModelProvider(num_layers=2, hidden_size=128, num_attention_heads=4)
    optimizer = OptimizerConfig(optimizer=name, use_layer_wise_distributed_optimizer=layerwise)
    ddp = DistributedDataParallelConfig(use_distributed_optimizer=False, overlap_param_gather=not overlap)
    comm = CommOverlapConfig(
        tp_comm_overlap=False,
        data_parallel_size=2,
        overlap_param_gather=overlap,
        overlap_grad_reduce=overlap,
    )
    comm.finalize()
    comm.setup(provider, optimizer, ddp)
    assert ddp.overlap_param_gather is overlap
    assert optimizer.overlap_param_gather is overlap
    assert ddp.overlap_grad_reduce is overlap


def _configured_padded_layout(optimizer):
    """Read the layout selected by the fixture across both Core configuration formats."""
    if hasattr(optimizer, "use_layer_wise_param_layout"):
        return optimizer.use_layer_wise_param_layout
    return optimizer.layer_wise_param_layout == "padded"


@pytest.mark.parametrize("builder", [False, True])
@pytest.mark.parametrize("name,layerwise", [("adam", False), ("sgd", False), ("muon", True), ("dist_muon", False)])
@pytest.mark.parametrize("param_layout", [None, False, True])
def test_model_setup_forwards_layerwise_layout(builder, name, layerwise, param_layout):
    from megatron.core.optimizer import OptimizerConfig as MCoreOptimizerConfig

    from megatron.bridge.models.gpt.gpt_builder import GPTModelConfig
    from megatron.bridge.models.transformer_config import TransformerConfig
    from megatron.bridge.training.config import DistributedInitConfig

    model = (
        GPTModelConfig(
            transformer=TransformerConfig(num_layers=2, hidden_size=128, num_attention_heads=4), vocab_size=1024
        )
        if builder
        else Mock()
    )
    model.freeze_base_model_for_mtp = False
    optimizer_kwargs = dict(optimizer=name, use_layer_wise_distributed_optimizer=layerwise)
    optimizer = (
        MCoreOptimizerConfig(**optimizer_kwargs)
        if param_layout is None
        else OptimizerConfig(**optimizer_kwargs, use_layer_wise_param_layout=param_layout)
    )
    cfg = SimpleNamespace(
        model=model,
        ddp=DistributedDataParallelConfig(),
        optimizer=optimizer,
        dist=DistributedInitConfig(),
        rng=SimpleNamespace(data_parallel_random_init=False),
    )
    with (
        patch("megatron.bridge.training.setup.configure_gtp_remat"),
        patch("megatron.bridge.training.setup.classify_gtp_remat_chains"),
    ):
        if builder:
            with patch.object(type(model), "get_builder_cls") as factory:
                _build_distributed_model(cfg, Mock())
                kwargs = factory.return_value.return_value.build_distributed_models.call_args.kwargs
        else:
            _build_distributed_model(cfg, Mock())
            kwargs = model.provide_distributed_model.call_args.kwargs
    assert kwargs["use_layer_wise_distributed_optimizer"] is (name not in ("adam", "sgd"))
    expected_padded = _configured_padded_layout(optimizer)
    if builder and hasattr(MCoreOptimizerConfig, "layer_wise_param_layout"):
        assert kwargs["layer_wise_param_layout"] == ("padded" if expected_padded else "compact")
        assert "use_layer_wise_param_layout" not in kwargs
    else:
        assert kwargs["use_layer_wise_param_layout"] is expected_padded


@pytest.mark.parametrize("name,layerwise", [("adam", False), ("muon", True)])
@pytest.mark.parametrize("param_layout", [None, False, True])
@pytest.mark.parametrize("layout_override", [None, False, True])
def test_mimo_setup_preserves_layout_override_with_core_optimizer_config(
    name: str, layerwise: bool, param_layout: bool | None, layout_override: bool | None
) -> None:
    from megatron.core.optimizer import OptimizerConfig as MCoreOptimizerConfig

    from megatron.bridge.training.setup_megatron_mimo import setup_megatron_mimo

    optimizer_kwargs = dict(optimizer=name, use_layer_wise_distributed_optimizer=layerwise)
    optimizer = (
        MCoreOptimizerConfig(**optimizer_kwargs)
        if param_layout is None
        else OptimizerConfig(**optimizer_kwargs, use_layer_wise_param_layout=param_layout)
    )
    cfg = SimpleNamespace(
        model=Mock(),
        optimizer=optimizer,
        ddp=DistributedDataParallelConfig(),
        rng=SimpleNamespace(seed=1234),
    )
    # Stop at model construction: this unit test checks config forwarding, not distributed setup.
    with (
        patch("megatron.bridge.training.setup_megatron_mimo.dist.get_rank", return_value=0),
        patch("megatron.core.num_microbatches_calculator._GLOBAL_NUM_MICROBATCHES_CALCULATOR", Mock()),
        patch(
            "megatron.bridge.models.megatron_mimo.build_megatron_mimo_model",
            side_effect=RuntimeError("model construction reached"),
        ) as build,
        pytest.raises(RuntimeError, match="model construction reached"),
    ):
        setup_megatron_mimo(SimpleNamespace(cfg=cfg), use_layer_wise_param_layout=layout_override)

    expected_layout = layout_override if layout_override is not None else _configured_padded_layout(optimizer)
    assert build.call_args.kwargs["use_layer_wise_param_layout"] is expected_layout
    assert build.call_args.kwargs["use_layer_wise_distributed_optimizer"] is layerwise


@pytest.mark.parametrize("name,distributed", [("adam", False), ("adam", True), ("sgd", False), ("muon", False)])
def test_non_layerwise_optimizer_uses_native_default_layout(name, distributed):
    cfg = OptimizerConfig(optimizer=name, use_distributed_optimizer=distributed)
    cfg.finalize()
    assert not uses_padded_layer_wise_layout(cfg)
    if hasattr(cfg, "layer_wise_param_layout"):
        assert cfg.layer_wise_param_layout == "padded"
        with pytest.raises(ValueError, match="requires the layer-wise distributed optimizer"):
            OptimizerConfig(
                optimizer=name, use_distributed_optimizer=distributed, layer_wise_param_layout="compact"
            ).finalize()


@pytest.mark.parametrize("padded", [False, True])
def test_layerwise_optimizer_and_native_builder_agree(padded):
    import inspect

    from megatron.core.optimizer import OptimizerConfig as MCoreOptimizerConfig
    from megatron.training.models.hybrid import HybridModelBuilder

    from megatron.bridge.models.model_provider import build_distributed_models

    optimizer = OptimizerConfig(optimizer="dist_muon", use_layer_wise_param_layout=padded)
    optimizer.finalize()
    config = Mock()
    factory = config.get_builder_cls.return_value
    build_distributed_models(config, Mock(), mixed_precision_wrapper=None, use_layer_wise_param_layout=padded)
    kwargs = factory.return_value.build_distributed_models.call_args.kwargs
    inspect.signature(HybridModelBuilder.build_distributed_models).bind_partial(None, **kwargs)
    if hasattr(MCoreOptimizerConfig, "layer_wise_param_layout"):
        assert (
            kwargs["layer_wise_param_layout"]
            == optimizer.layer_wise_param_layout
            == ("padded" if padded else "compact")
        )
    else:
        assert kwargs["use_layer_wise_param_layout"] is optimizer.use_layer_wise_param_layout is padded


@pytest.mark.parametrize(
    "kwargs",
    [
        {"layer_wise_param_layout": "compact", "use_layer_wise_param_layout": True},
        {"layer_wise_param_layout": "other"},
    ],
)
def test_builder_rejects_invalid_layout_options(kwargs):
    from megatron.bridge.models.model_provider import build_distributed_models

    with pytest.raises(ValueError, match="layout"):
        build_distributed_models(Mock(), Mock(), **kwargs)


def test_provider_forwards_layerwise_layout_to_get_model():
    provider = GPTModelProvider(num_layers=2, hidden_size=128, num_attention_heads=4)
    with (
        patch("torch.distributed.is_initialized", return_value=True),
        patch("megatron.bridge.models.model_provider.get_model", return_value=[]) as build,
    ):
        provider.provide_distributed_model(
            ddp_config=DistributedDataParallelConfig(),
            pg_collection=Mock(),
            use_layer_wise_distributed_optimizer=True,
        )
    assert build.call_args.kwargs["use_layer_wise_distributed_optimizer"] is True
    assert build.call_args.kwargs["use_layer_wise_param_layout"] is False


@pytest.mark.parametrize("name", ["muon", "dist_muon", "adaptive_muon", "lion", "soap"])
def test_layerwise_layout_defaults_to_compact_after_normalization(name: str) -> None:
    cfg = SimpleNamespace(
        optimizer=OptimizerConfig(optimizer=name, use_distributed_optimizer=True),
        ddp=DistributedDataParallelConfig(use_distributed_optimizer=True),
    )
    _validate_and_sync_distributed_optimizer_settings(cfg)
    cfg.optimizer.finalize()
    assert cfg.optimizer.use_layer_wise_distributed_optimizer
    assert not cfg.optimizer.use_layer_wise_param_layout
    assert not cfg.ddp.use_distributed_optimizer


@pytest.mark.parametrize(
    "name,layerwise,ordinary,expected",
    [
        ("adam", False, True, True),
        ("adam", False, False, False),
        ("dist_muon", False, False, True),
        ("muon", True, False, True),
        ("muon", False, False, False),
    ],
)
def test_checkpoint_metadata_tracks_both_distributed_implementations(name, layerwise, ordinary, expected):
    from megatron.bridge.training.checkpointing import _build_sharded_state_dict_metadata
    from megatron.bridge.training.config import CheckpointConfig

    optimizer = OptimizerConfig(
        optimizer=name, use_layer_wise_distributed_optimizer=layerwise, use_distributed_optimizer=ordinary
    )
    assert uses_distributed_optimizer(optimizer) is expected
    metadata = _build_sharded_state_dict_metadata(uses_distributed_optimizer(optimizer), CheckpointConfig())
    assert ("distrib_optim_sharding_type" in metadata) is expected


@pytest.mark.parametrize("name", ["muon", "dist_muon"])
def test_reject_multiple_layerwise_optimizer_instances(name):
    cfg = SimpleNamespace(
        optimizer=OptimizerConfig(optimizer=name, use_layer_wise_distributed_optimizer=True),
        ddp=DistributedDataParallelConfig(num_distributed_optimizer_instances=2),
    )
    with pytest.raises(ValueError, match="num_distributed_optimizer_instances=1"):
        _validate_and_sync_distributed_optimizer_settings(cfg)


@pytest.mark.parametrize("name", ["muon", "dist_muon"])
@pytest.mark.parametrize("backend", ["torch", "megatron_ddp"])
def test_reject_emerging_optimizer_fsdp_before_model_construction(name, backend):
    from megatron.bridge.recipes.gpt.vanilla_gpt import vanilla_gpt_pretrain_config

    cfg = vanilla_gpt_pretrain_config()
    cfg.optimizer.optimizer = name
    cfg.dist.use_torch_fsdp2 = backend == "torch"
    cfg.ddp.use_megatron_fsdp = backend == "megatron_ddp"
    with pytest.raises(ValueError, match="do not support Megatron-FSDP or Torch-FSDP2"):
        cfg.validate()


@pytest.mark.parametrize("name", ["muon", "dist_muon", "adam", "sgd"])
@pytest.mark.parametrize("source", ["optimizer", "ddp", "both"])
@pytest.mark.parametrize("override", [False, True, None])
def test_runtime_overlap_override_precedes_layerwise_validation(name, source, override):
    """Validate resolved overlap settings, not the inherited recipe value."""
    from megatron.bridge.recipes.gpt.vanilla_gpt import vanilla_gpt_pretrain_config
    from megatron.bridge.training.config import runtime_config_update

    cfg = vanilla_gpt_pretrain_config()
    cfg.optimizer.optimizer = name
    cfg.train.global_batch_size = 4
    cfg.model.num_layers = 2
    cfg.model.hidden_size = 128
    cfg.model.num_attention_heads = 4
    cfg.optimizer.use_distributed_optimizer = source in ("optimizer", "both")
    cfg.ddp.use_distributed_optimizer = source in ("ddp", "both")
    cfg.optimizer.overlap_param_gather_with_optimizer_step = True
    # Megatron Core only accepts optimizer-step overlap together with param-gather overlap.
    cfg.ddp.overlap_param_gather = True
    cfg.comm_overlap = (
        CommOverlapConfig(tp_comm_overlap=False, overlap_param_gather_with_optimizer_step=override)
        if override is not None
        else None
    )
    layerwise = name in ("muon", "dist_muon")
    with patch("megatron.bridge.training.config.get_world_size_safe", return_value=2):
        if layerwise and override is not False:
            with pytest.raises(ValueError, match="overlap_param_gather_with_optimizer_step"):
                runtime_config_update(cfg)
            return
        runtime_config_update(cfg)

    assert cfg.optimizer.optimizer == name.removeprefix("dist_")
    assert cfg.optimizer.use_layer_wise_distributed_optimizer is layerwise
    assert cfg.optimizer.use_distributed_optimizer is not layerwise
    assert cfg.ddp.use_distributed_optimizer is not layerwise
    assert cfg.optimizer.overlap_param_gather_with_optimizer_step is (override is not False)


@pytest.mark.parametrize(
    "name,source",
    [
        (name, source)
        for name in ("muon", "dist_muon", "adaptive_muon", "soap", "lion", "adam", "sgd")
        for source in ("optimizer", "ddp", "layerwise")
        if source != "layerwise" or name not in ("adam", "sgd")
    ],
)
@pytest.mark.parametrize("dp_size", [1, 8])
@pytest.mark.parametrize("ddp_bucket", [None, 40000000])
@pytest.mark.parametrize("bucket_override", [None, 16000000])
def test_overlap_bucket_policy(name, source, dp_size, ddp_bucket, bucket_override):
    """LayerWise retains Core/DDP buckets; ordinary DistOpt applies its overlap preset."""
    ordinary = name in ("adam", "sgd")
    optimizer = OptimizerConfig(
        optimizer=name,
        use_distributed_optimizer=source == "optimizer",
        use_layer_wise_distributed_optimizer=source == "layerwise",
    )
    ddp = DistributedDataParallelConfig(use_distributed_optimizer=source == "ddp", bucket_size=ddp_bucket)
    overlap = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=dp_size, bucket_size=bucket_override)
    overlap.finalize()
    model = GPTModelProvider(num_layers=2, hidden_size=128, num_attention_heads=4)
    overlap.setup(model, optimizer, ddp)
    expected = (128 * 1024 * 1024 if dp_size > 1 else None) if ordinary else ddp_bucket
    assert ddp.bucket_size == (bucket_override if bucket_override is not None else expected)


@pytest.mark.parametrize("name", ["muon", "dist_muon"])
@pytest.mark.parametrize("overlap_grad_reduce", [False, True])
def test_layerwise_explicit_gradient_overlap_is_honored(name, overlap_grad_reduce):
    optimizer = OptimizerConfig(optimizer=name, use_layer_wise_distributed_optimizer=True)
    ddp = DistributedDataParallelConfig(overlap_grad_reduce=not overlap_grad_reduce)
    overlap = CommOverlapConfig(tp_comm_overlap=False, data_parallel_size=8, overlap_grad_reduce=overlap_grad_reduce)
    overlap.finalize()
    overlap.setup(GPTModelProvider(num_layers=2, hidden_size=128, num_attention_heads=4), optimizer, ddp)
    assert ddp.overlap_grad_reduce is overlap_grad_reduce


@pytest.mark.parametrize(
    "name,source",
    [
        (name, source)
        for name in ("muon", "dist_muon", "adaptive_muon", "soap", "lion", "adam", "sgd")
        for source in ("optimizer", "ddp", "layerwise")
        if source != "layerwise" or name not in ("adam", "sgd")
    ],
)
@pytest.mark.parametrize("dp_size,cp_size", [(1, 1), (1, 2), (8, 1)])
@pytest.mark.parametrize("ddp_overlap", [False, True])
@pytest.mark.parametrize("overlap_override", [None, False, True])
def test_gradient_overlap_preserves_layerwise_defaults(name, source, dp_size, cp_size, ddp_overlap, overlap_override):
    """DP1 can still reduce across CP ranks; unset LayerWise options retain DDP settings."""
    optimizer = OptimizerConfig(
        optimizer=name,
        use_distributed_optimizer=source == "optimizer",
        use_layer_wise_distributed_optimizer=source == "layerwise",
    )
    ddp = DistributedDataParallelConfig(use_distributed_optimizer=source == "ddp", overlap_grad_reduce=ddp_overlap)
    overlap = CommOverlapConfig(
        tp_comm_overlap=False, data_parallel_size=dp_size, overlap_grad_reduce=overlap_override
    )
    overlap.finalize()
    model = GPTModelProvider(num_layers=2, hidden_size=128, num_attention_heads=4, context_parallel_size=cp_size)
    overlap.setup(model, optimizer, ddp)
    expected = dp_size > 1 if name in ("adam", "sgd") else ddp_overlap
    assert ddp.overlap_grad_reduce is (expected if overlap_override is None else overlap_override)
