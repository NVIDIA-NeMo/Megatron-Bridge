# Unified Megatron Migration Guide

Use this guide to move model conversions, training recipes, and LoRA adapters from standalone Megatron Bridge to [Megatron-LM](https://github.com/NVIDIA/Megatron-LM).

## 1. Bridge

### 1.1 Folder structure

Keep each model variant’s bridge, `modeling/` files, and recipes together. When you add a recipe, put `recipes/` directly inside the variant directory. For example, DeepSeek V3’s H100 recipes live in `megatron/bridge/models/deepseek/deepseek_v3/recipes/h100/`.

Selected paths for DeepSeek V3 and V4

```text
megatron/bridge/
├── conversion/
├── hf_pretrained/
└── models/
    └── deepseek/
        ├── deepseek_v3/
        │   ├── deepseek_v3_bridge.py
        │   ├── modeling/
        │   │   └── attention.py
        │   └── recipes/
        │       └── h100/
        │           ├── deepseek_v3.py
        │           └── moonlight.py
        └── deepseek_v4/
            └── deepseek_v4_bridge.py
```

See [DeepSeek directory](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/bridge/models/deepseek) and [DeepSeek V3 H100 recipes](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/bridge/models/deepseek/deepseek_v3/recipes/h100).

### 1.2 Imports and entry points

Keep `from megatron.bridge import AutoBridge`. Both repositories expose this import. Some import paths changed to simplify the folder structure.

| Standalone Megatron Bridge | Megatron-LM |
| --- | --- |
| `megatron.bridge.models.conversion`, `.models.hf_pretrained`, `.models.decorators` | `megatron.bridge.conversion`, `megatron.bridge.hf_pretrained`, `megatron.bridge.decorators` |
| `scripts/conversion/run_conversion.py` | `examples/bridge/conversion/run_conversion.py` for HF checkpoint import and export |
| `scripts/training/run_recipe.py` | `examples/bridge/recipes/run_recipe.py` for native Megatron-LM training recipes |

### 1.3 Building and converting a model

When porting a model or conversion script, update how you construct the model and select its weights.

1. **Use a model config and builder.** Replace provider-based calls with `bridge.get_model_config()`. In a recipe, assign the result to `cfg.model`. To build a model and load its Hugging Face weights directly, call `bridge.get_model(model_cfg, load_weights=True)`.
2. **Use the `text_only` API for VLMs.** To convert the language model from a supported vision-language checkpoint, use `AutoBridge.from_hf_pretrained(hf_path, text_only=True)`. For the full vision-language model, leave `text_only` at its default of `False`.

## 2. Training

### 2.1 Config container system

Megatron-LM carries forward Bridge’s config container system. A training recipe still returns a Python object with sections such as `cfg.train`, `cfg.optimizer`, and `cfg.checkpoint`. You can override those sections before calling `pretrain()`. When porting a Bridge training recipe, return `PretrainConfigContainer` from `megatron.training.config`. Megatron-LM also provides a separate `InferenceConfigContainer` for inference setup.

Start from a native recipe for your model family. Use the table to port your configuration overrides.

| In a Bridge recipe | In a Megatron-LM training recipe |
| --- | --- |
| `cfg.model` in a provider-based Hybrid recipe is a `HybridModelProvider`, a subclass of `TransformerConfig`. | `cfg.model` is a `HybridModelConfig` that contains a `TransformerConfig` at `cfg.model.transformer`. The builder uses this config to construct the model. |
| `cfg.dataset` | Put dataset settings in `cfg.data.dataset` and loader settings in `cfg.data.dataloader`. For example, `cfg.dataset.num_workers` becomes `cfg.data.dataloader.num_workers`. |
| `cfg.peft` for LoRA | Set `cfg.model.peft` to the native LoRA config. |
| `cfg.ft.enable_ft_package` | Use `cfg.fault_tolerance.enable_ft_package` to enable fault monitoring. The section exists by default with monitoring disabled. |
| `cfg.optimizer_config_override_provider` | Omit the default provider. Megatron-LM training builds Core’s standard parameter-group overrides itself and adds μP overrides when enabled. If your Bridge recipe supplied a custom provider, the native recipe has no equivalent hook. Code that constructs its own optimizer can pass the override mapping to `get_megatron_optimizer(..., config_overrides=...)`. [Optimizer setup](https://github.com/NVIDIA/Megatron-LM/blob/fcaf7f31ed1cee7049d06acba8214c54c61d3849/megatron/training/training.py#L2745-L2766) |
| `cfg.straggler` | Keep this section for the built-in GPU straggler detector. To enable it, set `cfg.straggler = StragglerDetectionConfig(log_straggler=True)` using the class from `megatron.training.config`. Both loops read `disable_straggler_on_startup` to set its initial state. [Detector setup](https://github.com/NVIDIA/Megatron-LM/blob/fcaf7f31ed1cee7049d06acba8214c54c61d3849/megatron/training/training.py#L4934-L4945) |
| `cfg.nvrx_straggler` | Bridge uses a separate NVIDIA Resiliency Extension manager to compute relative and individual GPU performance scores. Megatron-LM’s recipe loop integrates the built-in detector only. It has no config equivalent for NVRx reporting intervals or score thresholds. [Bridge NVRx manager](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/52a2f9ff63abc8ab1e5547f5048ed008a8ff3ea0/src/megatron/bridge/training/nvrx_straggler.py#L53) |
| `cfg.tensor_inspect` | Bridge initializes NVIDIA DL Framework Inspect around model construction and advances it each training step. Megatron-LM’s recipe loop has no corresponding inspector hooks or config field. Recipes that depend on those tensor statistics need a separate inspector integration. [Bridge tensor inspector](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/52a2f9ff63abc8ab1e5547f5048ed008a8ff3ea0/src/megatron/bridge/training/tensor_inspect.py) |
| `cfg.inprocess_restart` | NVRx deprecated in-process restart in 0.6.0 and removed it in 0.7.1. Megatron-LM’s legacy `--inprocess-restart` flag depends on that removed API. When migrating a recipe, use `ft_launcher` for in-job restart. [NVRx release notes](https://nvidia.github.io/nvidia-resiliency-ext/release-notes.html#nvidia-resiliency-extension-v0-7-1) |

#### Sequence lengths

**Fixed-length training (BSHD).** In standalone Bridge, recipes set `cfg.dataset.seq_length` and `cfg.model.seq_length` to the same value. Bridge validates that they match for its built-in GPT and GPT SFT datasets. In Megatron-LM, set `cfg.data.dataset.sequence_length` for the GPT dataset and `cfg.model.transformer.max_seq_length_per_sample` for this run’s model input width. In ordinary fixed-length GPT pretraining, set both to the same value. The model’s positional capacity can be larger. [Bridge recipe](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/52a2f9ff63abc8ab1e5547f5048ed008a8ff3ea0/src/megatron/bridge/recipes/llama/h100/llama3.py#L60-L72) and [Bridge validation](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/52a2f9ff63abc8ab1e5547f5048ed008a8ff3ea0/src/megatron/bridge/training/config.py#L1997-L2016)

**Packed-Sequence Finetuning (THD).** For 2,048-token conversations in an 8,192-token pack, a standalone Bridge recipe can set both `seq_length` fields to 8,192 and use `cfg.dataset.offline_packing_specs` to set `packed_sequence_size=8192` and `max_single_sequence_length=2048`. In Megatron-LM, the ported Bridge dataset can express those limits separately. Set `cfg.data.dataset.seq_length=2048` and `cfg.data.dataset.offline_packing_specs.packed_sequence_size=8192`. An explicit `max_single_sequence_length` still overrides the per-conversation limit during pack preparation. Leave the model input width unset to inherit 8,192, or set it explicitly to the pack width for a fixed-shape native loader. [Bridge pack preparation](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/52a2f9ff63abc8ab1e5547f5048ed008a8ff3ea0/src/megatron/bridge/data/builders/gpt_sft.py#L955-L963) and [Megatron-LM model width](https://github.com/NVIDIA/Megatron-LM/blob/980e90802db68d434d6a618d50739f4c92684d4a/megatron/training/config/container.py#L1325-L1328)

**When to validate.** Bridge’s `validate()` also derives values and finalizes several sections. In Megatron-LM you can call `cfg.validate()` repeatedly to check your edits. Pass the edited config to `pretrain()` and let framework startup call `cfg.finalize()` once to apply derived settings.

See [Bridge container](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/52a2f9ff63abc8ab1e5547f5048ed008a8ff3ea0/src/megatron/bridge/training/config.py#L1038), [Megatron-LM training container](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/training/config/container.py#L300), [Ported Llama recipe](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/bridge/models/llama/recipes/h100/llama.py#L61) and [Validation and finalization](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/training/config/container.py#L97-L118).

### 2.2 Global state

Bridge bundled configuration, training progress, and runtime services in `GlobalState`. Megatron-LM instead manages train state, configuration, and runtime services as global variables. For recipes, import `pretrain` from `megatron.training.api` and pass your `PretrainConfigContainer` as `cfg` in `pretrain(cfg, forward_step_func, callbacks=...)`. This entry point calls the lower-level `megatron.training.training.pretrain` training loop. When porting a forward step, drop the `state` parameter and access the specific object you need.

| In Bridge | In Megatron-LM |
| --- | --- |
| `state.cfg` | Use the supplied `cfg`, or `get_run_config()` inside the loop. |
| `state.train_state.step` | `get_train_state().iteration`. The serialized checkpoint key is still `step`. |
| `state.tokenizer` | `get_tokenizer()` |
| `state.timers` | `get_timers()` |
| `state.wandb_logger` | `get_wandb_writer()` |

Inside a callback, read training progress from `context.train_state`. Use `context.user_state` for your own data that needs to survive between callback invocations.

See [Runtime accessors](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/global_vars.py), [TrainState](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/state.py) and [CallbackContext](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/callbacks.py).

#### Async checkpoint worker

When porting a training recipe, remove the call to `state.initialize_async_checkpoint_worker()`. Megatron-LM’s `pretrain()` starts the persistent worker during training initialization when both settings below are enabled. Keep your checkpoint save directory and interval in `cfg.checkpoint`.

```python
cfg.checkpoint.async_save = True
cfg.checkpoint.use_persistent_ckpt_worker = True
```

Set the worker flag explicitly when migrating an async recipe. Bridge defaults it to `True`, while Megatron-LM defaults it to `False`. The training loop waits for pending saves and closes the worker on exit. A standalone converter that bypasses training initialization must manage its own worker if it saves asynchronously.

See [Worker startup](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/initialize.py) and [Async saves and shutdown](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/training/async_utils.py).

### 2.3 Training startup

If your recipe calls `pretrain()`, let it initialize distributed training, choose the embedding ranks, and set up rerun checks.

#### Distributed groups and random seeds

Bridge’s `torch_dist_init(...)` takes the model, distributed, and RNG configs separately. In Megatron-LM, `initialize_megatron(training=True)` reads the registered run config and initializes process groups, random seeds, and training services. It normally returns a `ProcessGroupCollection`. A custom launcher that needs only distributed setup has no direct replacement with Bridge’s signature. The Megatron-LM training initializer also has no switch for Bridge’s `use_decentralized_pg=True` path. [Initialization contract](https://github.com/NVIDIA/Megatron-LM/blob/1d2c98d1d7881b3423df812df22302258ef21a81/megatron/training/initialize.py#L76-L105)

#### Embedding ranks

For GPT and Hybrid recipes, remove `_resolve_embedding_ranks_fn(recipe.model, None)`. Megatron-LM automatically includes the first pipeline rank, the last rank when input and output weights are tied, and any multi-token prediction (MTP) ranks. If your launcher needs a custom policy, pass `get_embedding_ranks` to the lower-level initializer. [Embedding rank policy](https://github.com/NVIDIA/Megatron-LM/blob/1d2c98d1d7881b3423df812df22302258ef21a81/megatron/training/initialize.py#L65-L79)

#### Rerun checks

Replace `init_rerun_state(RerunStateMachineConfig())` with settings on `cfg.rerun_state_machine`. Training startup calls Core’s `initialize_rerun_state_machine()` with the configured mode, error injector, and callbacks to save and restore RNG state. The Core function takes those individual inputs. The loss check reads `spiky_loss_factor` from the config. [Rerun setup](https://github.com/NVIDIA/Megatron-LM/blob/1d2c98d1d7881b3423df812df22302258ef21a81/megatron/training/initialize.py#L149-L167) and [Loss check](https://github.com/NVIDIA/Megatron-LM/blob/1d2c98d1d7881b3423df812df22302258ef21a81/megatron/training/forward_steps/llm_step.py#L196)

### 2.4 Building models

For a builder-backed training recipe, register your hook before calling `pretrain()`. Replace `_register_pre_wrap_hook(recipe.model, hook)` with the following line. The hook receives the list of local model chunks before distributed wrapping.

```python
recipe.model.pre_wrap_hooks.append(hook)
```

In a recipe, Megatron-LM’s `setup_model_and_optimizer()` handles the work of Bridge’s `_build_distributed_model(recipe, pg_collection)`, including passing DDP, FSDP, optimizer, and RNG settings to the builder and installing the configured PEFT hook. For a standalone build, pass the model config, process groups, and required builder options yourself. [Training setup](https://github.com/NVIDIA/Megatron-LM/blob/1d2c98d1d7881b3423df812df22302258ef21a81/megatron/training/training.py#L2586-L2648) and [Standalone builder](https://github.com/NVIDIA/Megatron-LM/blob/1d2c98d1d7881b3423df812df22302258ef21a81/megatron/bridge/conversion/model_builder.py#L75-L100)

#### Frozen reference model

For a standalone reference model used for evaluation, build the chunks without DDP, freeze their parameters, and set evaluation mode. Each operation controls a different behavior.

```python
from megatron.bridge.conversion.model_builder import build_distributed_models

chunks = build_distributed_models(recipe.model, pg_collection, wrap_with_ddp=False)
for chunk in chunks:
    chunk.requires_grad_(False)
    chunk.eval()
```

Inside a training recipe, `cfg.train.freeze_all_layers` installs a freeze hook before wrapping. Training setup decides separately whether to wrap the model with DDP. [Freezing and wrapping in training](https://github.com/NVIDIA/Megatron-LM/blob/1d2c98d1d7881b3423df812df22302258ef21a81/megatron/training/training.py#L2575-L2601)

### 2.5 Gradient synchronization

If you use Megatron-LM’s training loop, drop Bridge’s `_update_model_config_funcs(...)` call. Its responsibilities are split across training, the pipeline schedule, and adapter setup.

- **Gradient accumulation and overlap.** `train()` installs loss scaling and the applicable `no_sync_func`, `grad_sync_func`, and `param_sync_func`. Set `cfg.dist.align_grad_reduce` to control aligned gradient reduction. [Training sync setup](https://github.com/NVIDIA/Megatron-LM/blob/1d2c98d1d7881b3423df812df22302258ef21a81/megatron/training/training.py#L4845-L4874)
- **Process groups.** The pipeline schedule passes `pg_collection` when it calls the gradient finalizer. [Finalizer invocation](https://github.com/NVIDIA/Megatron-LM/blob/1d2c98d1d7881b3423df812df22302258ef21a81/megatron/core/pipeline_parallel/schedules.py#L904-L909)
- **PEFT.** For shared expert LoRA adapters that need expert-parallel gradient synchronization, `apply_lora()` installs the finalizer during adapter setup. The training loop preserves it. You can drop the separate `peft_enabled` argument. [LoRA finalizer](https://github.com/NVIDIA/Megatron-LM/blob/1d2c98d1d7881b3423df812df22302258ef21a81/megatron/training/peft/transform.py#L306-L322)

**If you drive forward/backward yourself,** building the distributed model alone leaves the training loop’s sync setup to your caller. Megatron-LM has no single reusable equivalent of `_update_model_config_funcs()`. Use the linked `train()` block to identify the callbacks your wrapper and overlap settings require.

## 3. LoRA

### 3.1 Megatron Core and Megatron Training

In Megatron Bridge, the PEFT implementation lived under `megatron/bridge/peft/`. Megatron-LM splits it across two packages. The modeling blocks, including adapter layers and projection wrappers, live in `megatron/core/transformer/peft/`. The recipe configuration and the model transformations that attach those adapters live in `megatron/training/peft/`.

Selected paths for LoRA in Megatron-LM

```text
megatron/
├── core/transformer/peft/
│   ├── adapters.py         # Low-rank adapter layers
│   ├── lora.py             # Linear and canonical projection wrappers
│   ├── expert_adapters.py  # Grouped expert adapters
│   └── shared_outer.py     # Factors shared across experts
└── training/peft/
    ├── config.py           # LoRAConfig for recipes
    ├── transform.py        # Match targets and install adapters
    └── utils.py            # Base loading and adapter checkpoint helpers
```

When porting a recipe, start with `megatron.training.peft.LoRAConfig`. Set it on `cfg.model.peft` and point `cfg.checkpoint.pretrained_checkpoint` at the native base checkpoint. Training restores the base weights, freezes them, and attaches Core’s adapter modules before distributed wrapping and optimizer construction.

See [Core adapter modules](https://github.com/NVIDIA/Megatron-LM/tree/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/core/transformer/peft) and [Training integration](https://github.com/NVIDIA/Megatron-LM/tree/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/training/peft).

#### Porting code that calls the LoRA object

Bridge’s `LoRA` object stores settings and transforms modules. In Megatron-LM, `LoRAConfig` stores the settings and `apply_lora()` performs the transform. If your recipe calls `pretrain()`, setting `cfg.model.peft` is enough. Training applies it once. If you build the model yourself, replace `lora(chunks, training=True)` with the call below before wrapping your base model chunks.

```python
from megatron.training.peft.transform import apply_lora

apply_lora(chunks, cfg.model.peft, pg_collection=pg_collection)
```

The function modifies the supplied chunks in place. It freezes the base and attaches fresh adapters. For a custom transform written as a Bridge `LoRA.transform()` override, port the module-replacement code separately. Megatron-LM’s application function does not dispatch to methods on the config. [Transform implementation](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/training/peft/transform.py#L259)

- **Temporarily disabling adapters.** Bridge offers `with lora.disable_adapter(model)`. In Megatron-LM, the Core adapter wrappers expose `disable_adapter_layers()` and `enable_adapter_layers()`. Code that needs a base-only forward pass must manage the affected wrappers and restore their previous states afterward. [Wrapper methods](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/core/transformer/peft/wrappers.py#L120)
- **Checkpoint selection.** Remove calls to `lora.set_params_to_save(model)` from recipe setup. Megatron-LM training builds the adapter checkpoint filter from the live model, including any additional trainable parameters. For resume, keep `cfg.checkpoint.pretrained_checkpoint` pointing to the base and `cfg.checkpoint.load` pointing to the adapter run. [Checkpoint selection](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/training/peft/utils.py#L113)

### 3.2 Canonical LoRA in LoRAConfig

Standalone Bridge recipes choose `LoRA` or `CanonicalLoRA`. In Megatron-LM, both use `LoRAConfig`. For ordinary LoRA, keep the default projection flags. To port the default `CanonicalLoRA()` targets on a dense gated transformer, enable both projection flags.

```python
from megatron.training.peft import LoRAConfig

cfg.model.peft = LoRAConfig(
    canonical_qkv_projections=True,
    canonical_mlp_projections=True,
)
```

The base QKV and gate/up projections stay fused. The first flag gives Q, K, and V independent adapter matrices. The second does the same for the gate and up projections of a dense gated MLP. The default targets also adapt the attention output and MLP down projections. Carry over any rank, alpha, dropout, or target overrides from your recipe.

You can enable the two flags independently. For example, to adapt just Q and V, use `LoRAConfig(canonical_qkv_projections=True, target_modules=["linear_q", "linear_v"])`.

See [Bridge CanonicalLoRA](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/52a2f9ff63abc8ab1e5547f5048ed008a8ff3ea0/src/megatron/bridge/peft/canonical_lora.py#L218) and [Megatron-LM LoRAConfig](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/training/peft/config.py).

#### Two recipe settings to check

- **Target selection.** If your Bridge recipe used only `exclude_modules` to adapt all other eligible linear layers, list the projections you intend to train in Megatron-LM’s `target_modules`. You can combine targets and exclusions, and exclusions take priority. Leaving targets at the Megatron-LM default selects QKV, attention output, FC1, and FC2. [Defaults](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/training/peft/config.py#L16) and [Matching rules](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/megatron/training/peft/utils.py#L23)
- **Transformer Engine fusion.** If your Bridge recipe set `lora.use_transformer_engine_op_fuser`, review the model-wide setting `cfg.model.transformer.use_transformer_engine_op_fuser`. Eligible native LoRA layers follow this setting. Keep it disabled when targeting grouped expert MLPs because whole-MLP fusion bypasses their adapter forwards. [Fusion and grouped experts](https://github.com/NVIDIA/Megatron-LM/blob/def813820c15b7f15211fdfb0e8caa14d51677de/docs/user-guide/peft.md#mixture-of-experts-adapters)

### 3.3 Exporting a LoRA adapter

Megatron Bridge and Megatron-LM use the same call to export a saved LoRA checkpoint. Start with the Hugging Face base model you fine-tuned.

```python
from megatron.bridge import AutoBridge

bridge = AutoBridge.from_hf_pretrained(hf_base)
bridge.export_adapter_ckpt(peft_checkpoint, output_dir)
```

Both write a standard Hugging Face PEFT adapter to `output_dir`, including `adapter_config.json` and `adapter_model.safetensors`. You can load either export with `PeftModel.from_pretrained(base_model, output_dir)`.

**Migration caveat.** Keep `run_config.yaml` with the input checkpoint. If an older Bridge checkpoint stores its adapter settings under the top-level `peft` key, use standalone Megatron Bridge to export it. For an Megatron-LM checkpoint, use Megatron-LM, which reads those settings from `model.peft`.

### 3.4 DoRA

DoRA has not been migrated to Megatron-LM. If you’d like to see DoRA in Megatron-LM, please [open a feature request on GitHub](https://github.com/NVIDIA/Megatron-LM/issues/new?template=feature_request.md).
