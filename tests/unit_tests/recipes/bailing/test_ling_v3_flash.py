import importlib
import os
from types import SimpleNamespace

import pytest
import torch
from megatron.core.transformer.enums import AttnBackend

from megatron.bridge.models.bailing.bailing_moe3_bridge import BailingMoeV3Bridge
from megatron.bridge.training.config import MockGPTDatasetConfig, apply_environment_variables
from tests.unit_tests.models.bailing.test_bailing_moe3_bridge import _flash_config, requires_ling_mcore


pytestmark = [pytest.mark.unit, requires_ling_mcore]


_FLASH_RECIPE_NAMES = {
    "ling_v3_flash_sft_64gpu_h100_fsdp_256k_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_fsdp_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_fsdp_offload_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_pp4_bf16_config",
    "ling_v3_flash_sft_64gpu_h100_pp4_offload_bf16_config",
}
_TINY_RECIPE_NAMES = {
    "ling_v3_tiny_base_sft_8gpu_h100_bf16_config",
    "ling_v3_tiny_base_sft_config",
}


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize(
    ("recipe_name", "seq_length", "context_parallel_size"),
    [
        ("ling_v3_flash_sft_64gpu_h100_fsdp_bf16_config", 131072, 16),
        ("ling_v3_flash_sft_64gpu_h100_fsdp_256k_bf16_config", 262144, 32),
        ("ling_v3_flash_sft_64gpu_h100_fsdp_offload_bf16_config", 131072, 16),
    ],
)
def test_flash_sft_recipe_preserves_architecture_and_fsdp_contract(
    monkeypatch, local, recipe_name, seq_length, context_parallel_size
):
    module = importlib.import_module("megatron.bridge.recipes.bailing.h100.ling_v3_flash")
    source = _flash_config(
        expert_swiglu_limit_list=[0] * 35 + [4] * 7,
        share_expert_swiglu_limit_list=[0] * 34 + [5] * 6 + [7] * 2,
    )
    provider = BailingMoeV3Bridge().provider_bridge(SimpleNamespace(config=source))
    calls = []
    load_weights_calls = []

    class FakeBridge:
        @staticmethod
        def from_hf_pretrained(path, **kwargs):
            calls.append((path, kwargs))

            def to_provider(*, load_weights):
                load_weights_calls.append(load_weights)
                return provider

            return SimpleNamespace(to_megatron_provider=to_provider)

    monkeypatch.setattr(module, "AutoBridge", FakeBridge)
    if local:
        monkeypatch.setenv("LING_V3_FLASH_HF_PATH", "/offline/ling-flash")
    else:
        monkeypatch.delenv("LING_V3_FLASH_HF_PATH", raising=False)
    cfg = getattr(module, recipe_name)()
    expected_path = "/offline/ling-flash" if local else module.LING_V3_FLASH_HF_MODEL
    revision = {} if local else {"revision": module.LING_V3_FLASH_HF_REVISION}
    assert calls == [(expected_path, {"trust_remote_code": True, **revision})]
    assert load_weights_calls == [False]
    assert cfg.checkpoint.hf_trust_remote_code
    assert cfg.tokenizer.tokenizer_model == expected_path
    assert cfg.tokenizer.hf_tokenizer_kwargs == revision
    for config in (cfg.model, cfg.ddp, cfg.scheduler, cfg.train, cfg.checkpoint):
        assert set(vars(config)) <= set(config.__dataclass_fields__)
    assert cfg.model.expert_swiglu_limit_list == source.expert_swiglu_limit_list
    assert cfg.model.share_expert_swiglu_limit_list == source.share_expert_swiglu_limit_list
    assert cfg.model.pipeline_model_parallel_size == cfg.model.tensor_model_parallel_size == 1
    assert cfg.model.context_parallel_size == context_parallel_size
    assert cfg.model.expert_tensor_parallel_size == 1
    assert cfg.model.attention_backend is None
    assert cfg.model.expert_model_parallel_size == 16
    assert cfg.ddp.use_megatron_fsdp and cfg.ddp.megatron_fsdp_version == 1
    assert (
        cfg.ddp.data_parallel_sharding_strategy
        == cfg.ddp.expert_data_parallel_sharding_strategy
        == "optim_grads_params"
    )
    assert cfg.ddp.megatron_fsdp_main_params_dtype == cfg.ddp.megatron_fsdp_main_grads_dtype == torch.float32
    assert cfg.checkpoint.ckpt_format == "fsdp_dtensor"
    assert cfg.checkpoint.strict_fsdp_dtensor_load is True
    assert cfg.checkpoint.load_rng is True
    assert cfg.checkpoint.save_rng is True
    assert cfg.checkpoint.save_optim is True
    assert cfg.checkpoint.load_optim is True
    assert cfg.checkpoint.save_interval == 50
    assert cfg.train.global_batch_size == 128 and cfg.train.micro_batch_size == 1
    assert cfg.train.train_iters == 100
    assert isinstance(cfg.dataset, MockGPTDatasetConfig)
    assert cfg.model.seq_length == cfg.dataset.seq_length == seq_length
    assert cfg.dataset.create_attention_mask is False
    assert cfg.dataset.skip_getting_attention_mask_from_dataset is True
    assert cfg.dataset.split == "1,0,0"
    assert cfg.validation.eval_iters == 0
    assert cfg.checkpoint.load is None and cfg.checkpoint.save is None
    assert cfg.model.cp_comm_type == "a2a+p2p"
    assert cfg.model.hierarchical_context_parallel_sizes == [8, context_parallel_size // 8]
    assert cfg.dist.use_decentralized_pg is False
    assert cfg.model.linear_cp_mode == "chunkwise"
    assert cfg.model.linear_cp_layout is None
    assert cfg.model.attention_cp_layout == "zigzag"
    assert cfg.model.mtp_loss_scaling_factor == 0.1
    assert cfg.model.bias_activation_fusion is True
    assert cfg.model.gradient_accumulation_fusion is False
    assert cfg.ddp.suggested_communication_unit_size is None
    assert cfg.env_vars["CUDA_DEVICE_MAX_CONNECTIONS"] != "1"
    assert cfg.env_vars["NVTE_USE_CUTLASS_GROUPED_GEMM"] == "1"
    assert cfg.env_vars["NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK"] == "0"

    for name in cfg.env_vars:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    apply_environment_variables(cfg)
    assert os.environ["NVTE_USE_CUTLASS_GROUPED_GEMM"] == "1"
    assert os.environ["NVTE_CUTLASS_GROUPED_GEMM_WARN_FALLBACK"] == "0"
    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "0")
    apply_environment_variables(cfg)
    assert os.environ["NVTE_USE_CUTLASS_GROUPED_GEMM"] == "0"

    # Finalization must retain the complete HF architecture, including MTP.
    cfg.model.finalize()
    assert cfg.model.attention_backend == AttnBackend.auto
    assert cfg.model.linear_cp_layout == "zigzag"
    assert cfg.model.attention_cp_layout == "zigzag"
    assert cfg.model._linear_cp_layout_explicit is False
    assert cfg.model.experimental_attention_variant == "kda"
    assert cfg.model.gdn_pre_gated_delta_rule_fusion is True
    assert cfg.model.gdn_gated_output_norm_fusion is True
    main_pattern, mtp_pattern = cfg.model.hybrid_layer_pattern.split("/")
    assert len(main_pattern) == cfg.model.num_layers == 2 * source.num_hidden_layers
    assert "|" not in main_pattern and mtp_pattern == "+E"
    assert cfg.model.q_lora_rank is None
    assert cfg.model.init_model_with_meta_device
    assert (cfg.model.moe_token_dispatcher_type, cfg.model.moe_flex_dispatcher_backend) == ("flex", "hybridep")
    assert cfg.model.moe_flex_dispatcher_num_sms == 8
    assert cfg.model.moe_hybridep_num_sms is None
    assert cfg.model.moe_deepep_num_sms is None
    assert cfg.model.moe_permute_fusion is True
    assert cfg.model.moe_router_fusion is True
    assert cfg.model.moe_router_force_load_balancing is True
    assert cfg.model.moe_permute_fusion_into_hybridep is False
    assert cfg.model.moe_expert_capacity_factor is None
    assert cfg.model.moe_expert_rank_capacity_factor is None
    assert cfg.model.recompute_granularity == "selective"
    assert cfg.model.recompute_method is None and cfg.model.recompute_num_layers is None
    exported = BailingMoeV3Bridge.megatron_to_hf_config(cfg.model)
    for field in (
        "num_hidden_layers",
        "num_nextn_predict_layers",
        "expert_swiglu_limit_list",
        "share_expert_swiglu_limit_list",
    ):
        assert exported[field] == getattr(source, field)


def test_flash_base_defaults_to_ring_cp_and_full_recomputation(monkeypatch):
    module = importlib.import_module("megatron.bridge.recipes.bailing.h100.ling_v3_flash")
    provider = BailingMoeV3Bridge().provider_bridge(SimpleNamespace(config=_flash_config()))

    def from_hf_pretrained(*args, **kwargs):
        def to_provider(*, load_weights):
            assert load_weights is False
            return provider

        return SimpleNamespace(to_megatron_provider=to_provider)

    monkeypatch.setattr(module, "AutoBridge", SimpleNamespace(from_hf_pretrained=from_hf_pretrained))
    cfg = module._ling_v3_flash_sft_base_config()
    cfg.model.finalize()
    assert cfg.model.cp_comm_type == "p2p"
    assert cfg.model.hierarchical_context_parallel_sizes is None
    assert (cfg.model.recompute_granularity, cfg.model.recompute_method, cfg.model.recompute_num_layers) == (
        "full",
        "uniform",
        1,
    )
    assert cfg.model.fine_grained_activation_offloading is False
    assert cfg.model.offload_modules == []


@pytest.mark.parametrize(
    ("recipe_name", "stage_blocks", "recompute_modules", "offload_modules"),
    [
        (
            "ling_v3_flash_sft_64gpu_h100_fsdp_bf16_config",
            (42,),
            ["gdn", "moe", "mla_up_proj", "layernorm"],
            [],
        ),
        (
            "ling_v3_flash_sft_64gpu_h100_fsdp_offload_bf16_config",
            (42,),
            ["gdn", "moe_act", "layernorm", "mla_up_proj"],
            ["expert_fc1", "moe_act", "attn_norm", "mlp_norm"],
        ),
        (
            "ling_v3_flash_sft_64gpu_h100_pp4_bf16_config",
            (12, 12, 12, 6),
            ["gdn", "moe", "mla_up_proj", "layernorm"],
            [],
        ),
        (
            "ling_v3_flash_sft_64gpu_h100_pp4_offload_bf16_config",
            (12, 12, 12, 6),
            ["gdn", "moe_act", "layernorm", "mla_up_proj"],
            ["expert_fc1", "moe_act"],
        ),
    ],
)
def test_flash_selective_recipes_finalize(monkeypatch, recipe_name, stage_blocks, recompute_modules, offload_modules):
    module = importlib.import_module("megatron.bridge.recipes.bailing.h100.ling_v3_flash")
    provider = BailingMoeV3Bridge().provider_bridge(SimpleNamespace(config=_flash_config()))
    source_pattern = provider.hybrid_layer_pattern

    def from_hf_pretrained(*args, **kwargs):
        def to_provider(*, load_weights):
            assert load_weights is False
            return provider

        return SimpleNamespace(to_megatron_provider=to_provider)

    monkeypatch.setattr(module, "AutoBridge", SimpleNamespace(from_hf_pretrained=from_hf_pretrained))
    cfg = getattr(module, recipe_name)()
    assert set(vars(cfg.model)) <= set(cfg.model.__dataclass_fields__)
    cfg.model.finalize()
    assert cfg.model.attention_backend == AttnBackend.auto
    assert cfg.model.linear_cp_layout == "zigzag"
    assert cfg.model.attention_cp_layout == "zigzag"
    assert cfg.model._linear_cp_layout_explicit is False
    assert cfg.model.experimental_attention_variant == "kda"
    assert cfg.model.gdn_pre_gated_delta_rule_fusion is True
    assert cfg.model.gdn_gated_output_norm_fusion is True

    assert cfg.model.recompute_granularity == "selective"
    assert cfg.model.recompute_method is None and cfg.model.recompute_num_layers is None
    assert cfg.model.recompute_modules == recompute_modules
    assert cfg.model.fine_grained_activation_offloading is bool(offload_modules)
    assert cfg.model.offload_modules == offload_modules
    if offload_modules:
        assert cfg.model.activation_offload_fraction == 1.0
        assert cfg.env_vars["NVTE_CPU_OFFLOAD_V1"] == "1"
    assert cfg.model.cpu_offloading is False
    assert cfg.model.overlap_moe_expert_parallel_comm is False
    assert cfg.model.moe_shared_expert_overlap is True
    assert cfg.model.pipeline_model_parallel_size == len(stage_blocks)
    assert cfg.model.virtual_pipeline_model_parallel_size is None
    assert cfg.model.tensor_model_parallel_size == cfg.model.expert_tensor_parallel_size == 1
    assert cfg.model.context_parallel_size == cfg.model.expert_model_parallel_size == 16
    assert cfg.model.seq_length == cfg.dataset.seq_length == 131072
    assert isinstance(cfg.dataset, MockGPTDatasetConfig)
    assert cfg.train.micro_batch_size == 1 and cfg.train.global_batch_size == 128
    assert cfg.train.manual_gc is True and cfg.train.manual_gc_interval == 5
    is_fsdp = len(stage_blocks) == 1
    assert cfg.ddp.use_megatron_fsdp is is_fsdp
    assert cfg.model.init_model_with_meta_device is is_fsdp
    if is_fsdp:
        assert cfg.model.cp_comm_type == "a2a+p2p"
        assert cfg.model.hierarchical_context_parallel_sizes == [8, 2]
        assert cfg.dist.use_decentralized_pg is False
    else:
        assert cfg.model.cp_comm_type == "p2p"
        assert cfg.model.hierarchical_context_parallel_sizes is None
        assert cfg.dist.distributed_timeout_minutes == 30
        assert cfg.model.overlap_p2p_comm is False and cfg.model.batch_p2p_comm is True
        assert cfg.ddp.overlap_grad_reduce is True and cfg.ddp.overlap_param_gather is True
    assert cfg.checkpoint.ckpt_format == ("fsdp_dtensor" if is_fsdp else "torch_dist")
    expected_sharding = "optim_grads_params" if is_fsdp else "no_shard"
    assert (
        cfg.ddp.data_parallel_sharding_strategy == cfg.ddp.expert_data_parallel_sharding_strategy == expected_sharding
    )
    main_pattern, mtp_pattern = cfg.model.hybrid_layer_pattern.split("/")
    assert main_pattern.replace("|", "") == source_pattern
    assert tuple(len(stage) // 2 for stage in main_pattern.split("|")) == stage_blocks
    assert cfg.model.num_layers == len(main_pattern.replace("|", "")) == 84
    assert mtp_pattern == "+E"
    assert cfg.model.mtp_num_layers == 1 and cfg.model.mtp_loss_scaling_factor == 0.1


@pytest.mark.parametrize(
    "module_name",
    [
        "megatron.bridge.recipes.bailing.h100.ling_v3_flash",
        "megatron.bridge.recipes.bailing.h100",
        "megatron.bridge.recipes.bailing",
        "megatron.bridge.recipes",
    ],
)
def test_flash_recipe_exports_and_preserves_tiny(module_name):
    module = importlib.import_module(module_name)
    flash = importlib.import_module("megatron.bridge.recipes.bailing.h100.ling_v3_flash")
    flash_names = {
        name for name, value in vars(module).items() if name.startswith("ling_v3_flash_") and callable(value)
    }
    assert flash_names == _FLASH_RECIPE_NAMES
    for name in _FLASH_RECIPE_NAMES:
        assert getattr(module, name) is getattr(flash, name)
    if hasattr(module, "__all__"):
        assert {name for name in module.__all__ if name.startswith("ling_v3_flash_")} == _FLASH_RECIPE_NAMES

    if module is not flash:
        tiny = importlib.import_module("megatron.bridge.recipes.bailing.h100.ling_v3_tiny_base")
        tiny_names = {
            name for name, value in vars(module).items() if name.startswith("ling_v3_tiny_") and callable(value)
        }
        assert tiny_names == _TINY_RECIPE_NAMES
        for name in _TINY_RECIPE_NAMES:
            assert getattr(module, name) is getattr(tiny, name)
