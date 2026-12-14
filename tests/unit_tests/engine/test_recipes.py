import copy
import inspect
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch
import yaml
from megatron.core.quantization.quant_config import MatchContext, RecipeConfig
from megatron.training.models.base import ModelConfig
from transformers import AutoConfig, NemotronHConfig, Qwen3_5MoeConfig, Qwen3_5MoeTextConfig

import megatron.bridge.engine.recipes as recipes
from megatron.bridge import AutoBridge
from megatron.bridge.engine.recipes import nemotronh, qwen35, registry
from megatron.bridge.engine.recipes.base import (
    data_parallel_size,
    finalize_recipe,
    is_multimodal,
    keep_boundary_layers_bf16,
    min_gpus,
)
from megatron.bridge.engine.recipes.registry import (
    RecipeEntry,
    apply_recipe_overrides,
    detect_hardware,
    resolve_recipe,
)
from megatron.bridge.engine.schedule import uses_mrope


def _recipe(tp=1, pp=1, cp=8, ep=16, etp=1):
    return SimpleNamespace(
        model=SimpleNamespace(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=pp,
            context_parallel_size=cp,
            expert_model_parallel_size=ep,
            expert_tensor_parallel_size=etp,
        )
    )


@pytest.mark.parametrize(
    "parallelism, expected",
    [
        (dict(tp=1, pp=1, cp=8, ep=16, etp=1), 16),  # the Qwen3.5 recipe: EP grid is the larger one
        (dict(tp=2, pp=2, cp=1, ep=1, etp=None), 4),  # dense: ETP defaults to TP
        (dict(tp=1, pp=1, cp=8, ep=4, etp=1), 8),  # EP grid fits in the dense grid
        (dict(tp=2, pp=1, cp=4, ep=16, etp=1), 16),  # lcm(8, 16)
        (dict(tp=1, pp=2, cp=3, ep=4, etp=1), 24),  # lcm(6, 8)
    ],
)
def test_min_gpus_is_the_lcm_of_both_rank_grids(parallelism, expected):
    assert min_gpus(_recipe(**parallelism)) == expected


@pytest.mark.parametrize("world_size, dp", [(16, 2), (32, 4), (64, 8)])
def test_data_parallel_size_scales_with_multiples_of_the_unit(monkeypatch, world_size, dp):
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    assert data_parallel_size(_recipe()) == dp


@pytest.mark.parametrize("world_size", [8, 24])
def test_data_parallel_size_rejects_world_sizes_below_or_off_the_unit(monkeypatch, world_size):
    monkeypatch.setenv("WORLD_SIZE", str(world_size))
    with pytest.raises(ValueError, match="minimum GPU count 16"):
        data_parallel_size(_recipe())


def _entry(name, hardware=("GB300",), max_seq_length=131072, signature=None):
    calls = []

    def build(*, hf_path, hf_revision, seq_length):
        calls.append((hf_path, hf_revision, seq_length))
        return SimpleNamespace(name=name, hf_path=hf_path, seq_length=seq_length, calls=calls)

    return RecipeEntry(
        name=name,
        model_type="toy_moe",
        signature=signature if signature is not None else {"num_hidden_layers": 4},
        hardware=hardware,
        max_seq_length=max_seq_length,
        build=build,
    )


def _patch_registry(monkeypatch, entries, config=None):
    monkeypatch.setattr(registry, "REGISTRY", tuple(entries))
    config = config or SimpleNamespace(model_type="toy_moe", num_hidden_layers=4)
    monkeypatch.setattr(registry.AutoConfig, "from_pretrained", lambda *a, **k: config)


def test_resolve_recipe_takes_the_smallest_bucket_covering_seq_length(monkeypatch):
    short = _entry("short", max_seq_length=32768)
    long = _entry("long", max_seq_length=131072)
    _patch_registry(monkeypatch, [long, short])

    recipe = resolve_recipe("/models/toy", seq_length=20000, hardware="GB300")
    assert recipe.name == "short"
    assert recipe.calls == [("/models/toy", None, 20000)]  # the user's length, not the bucket

    assert resolve_recipe("/models/toy", seq_length=32768, hardware="GB300").name == "short"
    assert resolve_recipe("/models/toy", seq_length=32769, hardware="GB300").name == "long"


def test_resolve_recipe_reads_the_text_config_of_a_multimodal_wrapper(monkeypatch):
    text_config = SimpleNamespace(model_type="toy_moe", num_hidden_layers=4)
    wrapper = SimpleNamespace(model_type="toy_vl", text_config=text_config)
    _patch_registry(monkeypatch, [_entry("only")], config=wrapper)
    assert resolve_recipe("/models/toy-vl", seq_length=1024, hardware="GB300").name == "only"


@pytest.mark.parametrize(
    "kwargs, config, message",
    [
        (
            dict(seq_length=1024, hardware="GB300"),
            SimpleNamespace(model_type="other"),
            "No recipe registered for model",
        ),
        (
            dict(seq_length=1024, hardware="GB300"),
            SimpleNamespace(model_type="toy_moe", num_hidden_layers=8),
            "No recipe registered for model",
        ),
        (dict(seq_length=1024, hardware="H100"), None, "verified on H100"),
        (dict(seq_length=200000, hardware="GB300"), None, "covers seq_length 200000"),
        (dict(seq_length=0, hardware="GB300"), None, "seq_length must be positive"),
    ],
)
def test_resolve_recipe_errors_name_the_missing_match(monkeypatch, kwargs, config, message):
    _patch_registry(monkeypatch, [_entry("only")], config=config)
    with pytest.raises(ValueError, match=message):
        resolve_recipe("/models/toy", **kwargs)


def test_resolve_recipe_detects_hardware_when_not_given(monkeypatch):
    _patch_registry(monkeypatch, [_entry("only")])
    monkeypatch.setattr(registry, "detect_hardware", lambda: "GB300")
    assert resolve_recipe("/models/toy", seq_length=1024).name == "only"


@pytest.mark.parametrize(
    "device_name, family",
    [("NVIDIA GB300", "GB300"), ("NVIDIA GB200", "GB200"), ("NVIDIA H100 80GB HBM3", "H100")],
)
def test_detect_hardware_matches_the_device_family(monkeypatch, device_name, family):
    monkeypatch.setattr(registry.torch.cuda, "get_device_properties", lambda index: SimpleNamespace(name=device_name))
    assert detect_hardware() == family


def test_detect_hardware_rejects_unknown_devices(monkeypatch):
    monkeypatch.setattr(registry.torch.cuda, "get_device_properties", lambda index: SimpleNamespace(name="NVIDIA T4"))
    with pytest.raises(ValueError, match="pass hardware="):
        detect_hardware()


def test_registry_entry_matches_the_qwen35_recipe_function():
    (entry,) = registry.REGISTRY
    assert entry.build.__name__ == entry.name
    assert entry.hardware == ("GB300",)
    assert entry.max_seq_length == 131072


@dataclass
class _Opt:
    lr: float = 2e-5


@dataclass
class _Recipe:
    optimizer: _Opt = field(default_factory=_Opt)
    router_replay: bool = False


def test_apply_recipe_overrides_sets_nested_fields():
    recipe = _Recipe()
    apply_recipe_overrides(recipe, {"optimizer.lr": 1e-6, "router_replay": True})
    assert recipe.optimizer.lr == 1e-6
    assert recipe.router_replay is True


@pytest.mark.parametrize("path", ["optimizer.lrr", "optimizerr.lr", "nope"])
def test_apply_recipe_overrides_rejects_unknown_paths(path):
    recipe = _Recipe()
    with pytest.raises(ValueError, match="Unknown recipe field"):
        apply_recipe_overrides(recipe, {path: 1})
    assert recipe == _Recipe()


# A tiny Qwen3.5 MoE text model with the 35B-A3B layout: three GatedDeltaNet layers per attention layer, MTP 1.
_TINY_QWEN35_TEXT = dict(
    vocab_size=512,
    hidden_size=64,
    num_hidden_layers=4,
    layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    full_attention_interval=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    attn_output_gate=True,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    num_experts=16,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    max_position_embeddings=8192,
    mtp_num_hidden_layers=1,
    rope_parameters={
        "mrope_interleaved": True,
        "mrope_section": [2, 1, 1],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000,
        "rope_type": "default",
    },
)


class _BuilderOnlyBridge:
    """Stands in for ``AutoBridge``: real builder-backed configs; the removed provider path fails the test."""

    def __init__(self, hf_config):
        self._hf_config = hf_config

    @classmethod
    def from_hf_config(cls, hf_config):
        return cls(hf_config)

    @classmethod
    def from_hf_pretrained(cls, hf_path, revision=None):
        return cls(AutoConfig.from_pretrained(hf_path, revision=revision))

    def get_model_config(self):
        return AutoBridge.from_hf_config(self._hf_config).get_model_config()

    def to_megatron_provider(self, load_weights=False):
        raise AssertionError("engine recipes must build builder-backed configs with get_model_config()")


def _assert_35b_a3b_execution_settings(model, seq_length):
    assert isinstance(model, ModelConfig)
    assert (model.seq_length, model.context_parallel_size, model.expert_model_parallel_size) == (seq_length, 8, 16)
    assert (model.gdn_kernel_backend, model.moe_flex_dispatcher_backend) == ("transformer_engine", "hybridep")
    assert model.recompute_modules == ["gdn_norm_out", "moe"]
    assert model.mtp_num_layers == 1


def test_qwen35_text_recipe_builds_a_builder_backed_config(monkeypatch, tmp_path):
    Qwen3_5MoeTextConfig(architectures=["Qwen3_5MoeForCausalLM"], **_TINY_QWEN35_TEXT).save_pretrained(tmp_path)
    monkeypatch.setattr(qwen35, "AutoBridge", _BuilderOnlyBridge)
    recipe = qwen35.qwen35_text_35b_a3b_rl_16gpu_gb200_bf16(hf_path=str(tmp_path), seq_length=4096)
    _assert_35b_a3b_execution_settings(recipe.model, 4096)
    # The MTP head is detached by default, with its loss left as a sum for the engine to divide.
    assert recipe.model.mtp_detach_heads and recipe.model.mtp_normalize_loss_by_main_tokens
    coupled = qwen35.qwen35_text_35b_a3b_rl_16gpu_gb200_bf16(
        hf_path=str(tmp_path), seq_length=4096, mtp_detach_heads=False
    )
    assert not coupled.model.mtp_detach_heads and not coupled.model.mtp_normalize_loss_by_main_tokens
    assert not is_multimodal(recipe)
    assert not uses_mrope(recipe.model)
    # TrainingEngine.from_recipe deep-copies the recipe; the copy must keep the outer config.
    _assert_35b_a3b_execution_settings(copy.deepcopy(recipe).model, 4096)
    # Every MoE position of Bridge's hybrid pattern maps back to its own HF layer.
    pattern = recipe.model.hybrid_layer_pattern.split("/")[0].replace("|", "")
    moe_layers = [index for index, symbol in enumerate(pattern) if symbol == "E"]
    hf_layers = [recipe.router_replay_layer_index(index) for index in moe_layers]
    assert hf_layers == list(range(_TINY_QWEN35_TEXT["num_hidden_layers"]))


def test_qwen35_vl_recipe_builds_a_builder_backed_config(monkeypatch, tmp_path):
    vision = dict(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=64,
        num_position_embeddings=64,
        deepstack_visual_indexes=[],
    )
    Qwen3_5MoeConfig(
        architectures=["Qwen3_5MoeForConditionalGeneration"], text_config=_TINY_QWEN35_TEXT, vision_config=vision
    ).save_pretrained(tmp_path)
    monkeypatch.setattr(qwen35, "AutoBridge", _BuilderOnlyBridge)
    recipe = qwen35.qwen35_vl_35b_a3b_rl_16gpu_gb200_bf16(hf_path=str(tmp_path), seq_length=4096)
    _assert_35b_a3b_execution_settings(recipe.model, 4096)
    assert is_multimodal(recipe)
    # The built model only carries the nested TransformerConfig, so M-RoPE must come from the recipe's config.
    assert uses_mrope(recipe.model)
    assert not hasattr(recipe.model.transformer, "position_embedding_type")
    # The vision-freeze overrides and LoRA's target scoping read these flags from the recipe's config.
    assert recipe.model.freeze_vision_model is False
    assert recipe.model.vision_recompute_granularity == "full"


def _rules(quant_recipe):
    return [(matcher.pattern, matcher.config_key) for matcher in quant_recipe.matchers]


def _quant_recipe(unquantized=("bf16",)):
    configs = {name: {"training_recipe": {"override_quantized_autocast": True}} for name in unquantized}
    configs["mxfp8"] = {"training_recipe": {"fp8_quantization_recipe": "mxfp8"}}
    matchers = {"all": {"config": "mxfp8", "type": "glob", "pattern": "*", "enabled": True}}
    return RecipeConfig.from_config_dict({"configs": configs, "matchers": matchers})


def _boundary_model(quant_recipe, **overrides):
    settings = dict(
        quant_recipe=quant_recipe,
        first_last_layers_bf16=True,
        num_layers=6,
        num_layers_at_start_in_bf16=1,
        num_layers_at_end_in_bf16=2,
        pipeline_model_parallel_size=1,
    )
    return SimpleNamespace(**{**settings, **overrides})


def test_keep_boundary_layers_bf16_puts_one_rule_per_boundary_layer_first():
    quant_recipe = _quant_recipe()
    model = _boundary_model(quant_recipe)
    keep_boundary_layers_bf16(model)
    boundary = [("*.layers.0.*", "bf16"), ("*.layers.4.*", "bf16"), ("*.layers.5.*", "bf16")]
    assert _rules(quant_recipe) == [*boundary, ("*", "mxfp8")]
    # The first match wins: a boundary layer's modules are BF16, every other module follows the recipe.
    for path, key in [
        ("decoder.layers.5.mlp.linear_fc1", "bf16"),
        ("decoder.layers.3.mlp.linear_fc1", "mxfp8"),
        ("decoder.layers.50.mlp.linear_fc1", "mxfp8"),
    ]:
        assert quant_recipe.match_to_config_key(MatchContext(module_path=path, layer_number=None)) == key
    # Rules that are already there are not added again.
    keep_boundary_layers_bf16(model)
    assert _rules(quant_recipe) == [*boundary, ("*", "mxfp8")]


def test_keep_boundary_layers_bf16_follows_the_global_setting():
    quant_recipe = _quant_recipe()
    keep_boundary_layers_bf16(_boundary_model(quant_recipe, first_last_layers_bf16=False))
    assert _rules(quant_recipe) == [("*", "mxfp8")]
    keep_boundary_layers_bf16(_boundary_model(None))  # no per-module recipe: nothing to edit
    # The only unquantized settings block is used whatever its name; two of them are ambiguous.
    named = _quant_recipe(unquantized=("plain",))
    keep_boundary_layers_bf16(_boundary_model(named, num_layers_at_start_in_bf16=0, num_layers_at_end_in_bf16=1))
    assert _rules(named) == [("*.layers.5.*", "plain"), ("*", "mxfp8")]
    with pytest.raises(ValueError, match="quantizes nothing"):
        keep_boundary_layers_bf16(_boundary_model(_quant_recipe(unquantized=("plain", "other"))))
    with pytest.raises(ValueError, match="pipeline"):
        keep_boundary_layers_bf16(_boundary_model(_quant_recipe(), pipeline_model_parallel_size=2))


# The ten per-module rules of the Lightning MXFP8 recipe, in match order.
_LIGHTNING_RULES = [
    ("*mtp*", "bf16"),
    ("*mlp.experts*linear_fc[12]", "mxfp8"),
    ("*mlp.linear_fc[12]", "mxfp8"),
    ("*mlp.shared_experts.linear_fc[12]", "mxfp8"),
    ("*mlp.fc[12]_latent_proj", "mxfp8"),
    ("*self_attention.linear_qkv", "mxfp8"),
    ("*self_attention.linear_proj", "mxfp8"),
    ("*mixer.in_proj", "bf16"),
    ("*mixer.out_proj", "mxfp8"),
    ("*", "bf16"),
]


def _tiny_nemotron_h_config():
    # A small Nemotron-H MoE model with one MTP block: eight layers, so the last four are 4 to 7.
    config = NemotronHConfig(
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        mamba_num_heads=8,
        mamba_head_dim=32,
        ssm_state_size=16,
        n_groups=2,
        chunk_size=256,
        n_routed_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        moe_shared_expert_intermediate_size=256,
        vocab_size=1024,
        hybrid_override_pattern="MEM*EM-E",
        num_hidden_layers=8,
        num_nextn_predict_layers=1,
        mtp_hybrid_override_pattern="*E",
        max_position_embeddings=8192,
        dtype="bfloat16",
    )
    config.architectures = ["NemotronHForCausalLM"]
    return config


def _lightning_recipe(monkeypatch, config=None, **kwargs):
    loads = []
    config = config or _tiny_nemotron_h_config()
    monkeypatch.setattr(
        nemotronh.AutoConfig, "from_pretrained", lambda path, **options: loads.append((path, options)) or config
    )
    recipe = nemotronh.nemotron_3_5_lightning_text_rl_16gpu_mxfp8(hf_path="/models/lightning", **kwargs)
    assert loads == [("/models/lightning", {"revision": None})]
    return recipe


def test_lightning_recipe_builds_the_mxfp8_execution_settings(monkeypatch):
    recipe = _lightning_recipe(monkeypatch, seq_length=4096)
    model = recipe.model
    assert isinstance(model, ModelConfig)
    assert (model.seq_length, model.tensor_model_parallel_size, model.context_parallel_size) == (4096, 4, 4)
    assert (model.expert_model_parallel_size, model.expert_tensor_parallel_size) == (16, 1)
    assert min_gpus(recipe) == 16
    assert model.sequence_parallel and model.logit_dtype is torch.float32
    assert (model.mtp_num_layers, model.mtp_detach_heads, model.mtp_normalize_loss_by_main_tokens) == (5, True, True)
    assert (model.moe_router_load_balancing_type, model.moe_shared_expert_overlap) == ("none", False)
    assert (model.recompute_granularity, model.recompute_method, model.recompute_num_layers) == ("full", "uniform", 1)
    assert _rules(model.quant_recipe) == _LIGHTNING_RULES
    # Global precision lives in the MixedPrecisionConfig: finalize_recipe copies it over the model's fields.
    precision = recipe.mixed_precision
    assert (precision.fp8, precision.fp8_recipe, precision.fp8_param_gather) == ("e4m3", "mxfp8", True)
    assert precision.reuse_grad_buf_for_mxfp8_param_ag and not precision.grad_reduce_in_fp32
    assert precision.first_last_layers_bf16
    assert (precision.num_layers_at_start_in_bf16, precision.num_layers_at_end_in_bf16) == (0, 4)
    assert recipe.optimizer.use_precision_aware_optimizer and recipe.optimizer.adam_beta2 == 0.999
    assert recipe.router_replay and recipe.freeze_moe_router
    assert not recipe.pad_to_max_length
    assert recipe.router_replay_layer_index is None and recipe.te_precision_config_file is None
    # TrainingEngine.from_recipe deep-copies the recipe; the copy must keep the per-module rules.
    assert _rules(copy.deepcopy(recipe).model.quant_recipe) == _LIGHTNING_RULES


def test_lightning_recipe_validates_its_inputs(monkeypatch):
    with pytest.raises(ValueError, match="divisible by 1024"):
        nemotronh.nemotron_3_5_lightning_text_rl_16gpu_mxfp8(hf_path="/models/lightning", seq_length=4000)
    with pytest.raises(ValueError, match="max_position_embeddings"):
        _lightning_recipe(monkeypatch, seq_length=16384)
    with pytest.raises(ValueError, match="Nemotron-H"):
        _lightning_recipe(monkeypatch, config=SimpleNamespace(model_type="qwen3_5_moe_text"), seq_length=4096)


def test_finalize_recipe_states_the_bf16_boundary_layers_in_the_lightning_rules(monkeypatch, tmp_path):
    boundary = [(f"*.layers.{layer}.*", "bf16") for layer in (4, 5, 6, 7)]
    recipe = _lightning_recipe(monkeypatch, seq_length=4096)
    finalize_recipe(recipe)
    model = recipe.model
    assert _rules(model.quant_recipe) == [*boundary, *_LIGHTNING_RULES]
    assert (model.fp8, model.fp8_recipe, model.fp8_param) == ("e4m3", "mxfp8", True)
    assert model.first_last_layers_bf16 and model.num_layers_at_end_in_bf16 == 4
    assert recipe.ddp.fp8_param_gather and not recipe.ddp.grad_reduce_in_fp32
    assert model.moe_enable_routing_replay and model.calculate_per_token_loss

    # A file replaces the Python default; the boundary layers are stated in front of its rules too.
    precision_file = tmp_path / "precision.yaml"
    precision_file.write_text(
        yaml.safe_dump(
            {
                "configs": {
                    "bf16": {"training_recipe": {"override_quantized_autocast": True}},
                    "mxfp8": {"training_recipe": {"fp8_quantization_recipe": "mxfp8"}},
                },
                "matchers": {"all": {"config": "mxfp8", "type": "glob", "pattern": "*", "enabled": True}},
            }
        )
    )
    recipe = _lightning_recipe(monkeypatch, seq_length=4096)
    apply_recipe_overrides(recipe, {"te_precision_config_file": str(precision_file)})
    finalize_recipe(recipe)
    assert _rules(recipe.model.quant_recipe) == [*boundary, ("*", "mxfp8")]


# _TINY_QWEN35_TEXT with enough GatedDeltaNet heads for the recipes' CP 8, which the engine validation checks.
_TINY_QWEN35_TEXT_CP8 = {**_TINY_QWEN35_TEXT, "linear_num_key_heads": 8, "linear_num_value_heads": 16}

# Every recipe the package exports: a function that takes ``hf_path`` and returns a ``TrainingRecipe``.
_RECIPE_NAMES = sorted(
    name
    for name, function in vars(recipes).items()
    if inspect.isfunction(function)
    and "hf_path" in inspect.signature(function).parameters
    and inspect.signature(function).return_annotation in ("TrainingRecipe", recipes.TrainingRecipe)
)


def _tiny_qwen35_text_source(monkeypatch, path):
    Qwen3_5MoeTextConfig(architectures=["Qwen3_5MoeForCausalLM"], **_TINY_QWEN35_TEXT_CP8).save_pretrained(path)
    monkeypatch.setattr(qwen35, "AutoBridge", _BuilderOnlyBridge)


def _tiny_qwen35_vl_source(monkeypatch, path):
    vision = dict(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=64,
        num_position_embeddings=64,
        deepstack_visual_indexes=[],
    )
    Qwen3_5MoeConfig(
        architectures=["Qwen3_5MoeForConditionalGeneration"], text_config=_TINY_QWEN35_TEXT_CP8, vision_config=vision
    ).save_pretrained(path)
    monkeypatch.setattr(qwen35, "AutoBridge", _BuilderOnlyBridge)


def _tiny_lightning_source(monkeypatch, path):
    monkeypatch.setattr(nemotronh.AutoConfig, "from_pretrained", lambda path, **options: _tiny_nemotron_h_config())


# How each recipe gets a small HF config of its model family. A new recipe needs an entry here.
_TINY_HF_SOURCES = {
    "qwen35_text_35b_a3b_rl_16gpu_gb200_bf16": _tiny_qwen35_text_source,
    "qwen35_vl_35b_a3b_rl_16gpu_gb200_bf16": _tiny_qwen35_vl_source,
    "nemotron_3_5_lightning_text_rl_16gpu_mxfp8": _tiny_lightning_source,
}


@pytest.mark.parametrize("name", _RECIPE_NAMES)
def test_every_exported_recipe_builds_and_passes_the_engine_validation(monkeypatch, tmp_path, name):
    assert name in _TINY_HF_SOURCES, f"add a small HF config for the new recipe {name} to _TINY_HF_SOURCES"
    _TINY_HF_SOURCES[name](monkeypatch, tmp_path)
    recipe = getattr(recipes, name)(hf_path=str(tmp_path), seq_length=4096)
    # The engine deep-copies a recipe and finalizes the copy before it builds anything.
    recipe = copy.deepcopy(recipe)
    finalize_recipe(recipe)
    monkeypatch.setenv("WORLD_SIZE", str(min_gpus(recipe)))
    assert data_parallel_size(recipe) >= 1
    assert recipe.model.seq_length == 4096 and recipe.model.calculate_per_token_loss
