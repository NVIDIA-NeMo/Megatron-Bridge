# TrainingEngine: not implemented yet

Everything below is either rejected with `NotImplementedError` at the point of use or marked with a
`TODO(<tag>)` comment in the code. The tag names the item here. Supported today: construction by model
name or from a recipe, THD packing with CP sharding, `forward_only` logprobs and values,
`forward_backward` with the predefined losses (cross entropy, importance sampling, PPO clip, value
loss) and custom losses, gradient accumulation across calls, `optim_step`, synchronous and asynchronous
checkpoints, HF export (directory and streaming), `cpu()`/`cuda()`, rollout routing replay for MoE
models, losses on the raw logits, LoRA on the policy (adapter-only checkpoints, merged or adapter-only export), several engines
sharing one runtime.

## Construction and recipes

- **Registry coverage.** `recipes/registry.py` holds one entry: Qwen3.5-35B-A3B on GB300 up to 131072
  tokens (TP1 CP8 EP16, 16 GPUs minimum). Other models, other GPU families (GB200, H100), and smaller
  context buckets with less context parallelism (fewer GPUs) need entries and a gate run each.
- **Megatron FSDP v2** (`TODO(mfsdp-v2)`, `recipes/base.py`): FSDP wrappers are rejected; the engine must
  zero and scale gradients through the optimizer, run the cross-replica reduction on demand, and support
  NCCL M2N refit (`prepare_rollout` / `connect_rollout` / `refit`) from FSDP-sharded parameters.
- **GTP weight rematerialization** (`TODO(gtp)`, `recipes/base.py`): a recipe that shards weights
  beyond tensor parallelism (`tensor_parallel_num_weight_shards`,
  `expert_tensor_parallel_num_weight_shards`) is rejected. It has never been run through the engine:
  forward, backward, checkpoints, export and `cpu()`/`cuda()` are untested with sharded weights, and
  Bridge configures GTP process-wide while the engine builds a policy and a frozen model in one process.

## Compute

- **Pipeline parallelism** is supported for `forward_only`, `forward_backward`, `optim_step`,
  `save_state`, `load_state`, `export`, `cpu()`/`cuda()` and router replay, with the value head and
  with LoRA (scores and the loss summary come from the last stage; `broadcast_output` copies them to
  the other stages, and `optim_step` shares the window totals). Content-sized packs
  (`pad_to_max_length=False`) need `model.variable_seq_lengths=True` on the recipe, so stages can
  exchange packs of different lengths. A value head and LoRA adapters are initialized differently than
  without PP, because Megatron seeds each pipeline stage separately.
- **Virtual pipeline stages** (`model.virtual_pipeline_model_parallel_size`) are supported for the same
  calls. Megatron's interleaved schedule sets a rule for the microbatch count of a call, on every
  data-parallel replica: at least `model.microbatch_group_size_per_vp_stage` (default: the pipeline
  size), with a remainder of 0 or at least the pipeline size when divided by it. The engine does not
  add packs to reach such a count; `forward_only` and `forward_backward` raise with the nearest valid
  counts, and the caller passes Datums that pack into one (`preprocess` returns the microbatches
  without running the model). Not run: `overlap_p2p_comm`, a group size other than the default, and
  recording the policy's own routing for router replay (the functional test
  `test_own_routing_reproduces_the_native_scores` needs one pack per call; replaying given routing is
  checked with virtual stages).
- **Gradient-reduce overlap** (`TODO(overlap)`): `ddp.overlap_grad_reduce=True` is rejected in
  `forward_backward`. Bucket reductions have to be deferred across accumulation calls.
- **Parameter-gather overlap** (`ddp.overlap_param_gather=True`) is supported: the all-gathers run
  during the next forward pass, and `save_state`, `load_state`, `export` and `cpu()` finish them first.
  Not run: `ddp.align_param_gather` (the pipeline schedule starts the gathers, once per
  `forward_backward` call), `optimizer.overlap_param_gather_with_optimizer_step`, pipeline parallelism
  with more than one data-parallel replica, and a value-head engine.
- **MXFP8 weights sharing the gradient buffer** (`ddp.reuse_grad_buf_for_mxfp8_param_ag`, set by
  `mixed_precision="bf16_with_mxfp8_mixed"`) are supported with `ddp.overlap_param_gather` off and on.
  With the overlap on, `export` in an open accumulation window raises (`TODO(mxfp8)`): finishing the
  gathers zeroes the buffer that holds the window's gradients. Not run with MXFP8: the policy and
  value losses, LoRA and pipeline parallelism.
- **Gradient accumulation with a quantized model** (FP8, MXFP8, FP4) and
  `gradient_accumulation_fusion` needs a Megatron Core whose schedules take
  `is_first_fwd_bwd_per_step`. On an older one, `forward_backward` raises for every call after the
  first of a window, because the first microbatch of each call would overwrite the weight gradients
  of the calls before it.
- **Dense `bshd` layout** (`TODO(bshd)`): `batch_layout="bshd"` raises in packing and CP sharding; only
  THD packing works.
- **Dynamic context parallelism** (`TODO(dynamic-cp)`): one CP degree per call; a per-microbatch degree
  would need planner, shard and unshard changes.
- **Packing algorithm choice** (`TODO(packing)`): first-fit decreasing only.
- **Tensor parallelism with sequence parallelism** (`model.tensor_model_parallel_size` above 1 with
  `model.sequence_parallel`): scoring, one update and router replay were run at TP 2, CP 4 on the
  Qwen3.5 text recipe. Megatron's fused Gated DeltaNet kernel needs a per-rank channel count that is a
  multiple of 8, and the layer splits its heads over the TP and CP ranks, so this model (32 value
  heads) trains only with TP times CP of at most 8: at TP 2, CP 8 the backward raises (scoring works).
  Not run at TP 2: gradient accumulation, checkpoints, export, LoRA, `cpu()`/`cuda()`, the value head
  and pipeline parallelism.
- **Losses on the raw logits** (`forward_backward(return_logits=True)`) are supported: the loss
  receives this rank's TP-sharded logits in `ModelOutput.logits` and no target logprobs. The model returns them through Megatron's `output_processor` argument, so the
  recipe's cross entropy does not run for such a call, and its options (for example an MXFP8 logits
  gradient) do not apply. The TP reduction of the normalizer and the memory of full-vocabulary
  operations are the loss's responsibility. The engine ships no scoring kernel;
  `tests/functional_tests/test_groups/engine/functional/logits_losses.py` carries one, adapted from Megatron RL's selective log-softmax
  and extended to K ids per position. Not supported: a value-head
  engine (raises) and the vision-language recipe (`TODO(multimodal)`). Not run with a logits loss:
  LoRA, pipeline parallelism, router replay and gradient accumulation over several calls.
- **Logits from `forward_only`** (`TODO(scoring-logits)`): `forward_only(return_logits=True)` raises. It
  is meant to return this rank's logits per microbatch (TP-sharded, on the device, with the packed
  microbatch that maps slots to Datums), so the caller computes entropy or scores at other token ids
  itself. They cannot be gathered per Datum across ranks, and the caller has to size the call: every
  microbatch's logits stay alive until it returns. It also needs an input-aligned MTP mask.
- **Detached MTP heads** (`model.mtp_detach_heads`, the default of the Qwen3.5 recipes) are divided at
  `optim_step` by the number of positions `mtp_target_scope` hands to the head, whatever the main
  gradients are divided by. That count is one target per sequence and MTP depth above the head's real
  target count, because the last tokens of a sequence have nothing to predict. Not run: more than one
  MTP depth, and detached heads on the vision-language recipe.

## Open investigations

- **Batch invariance: a sequence's logprobs depend on the pack it is scored in.** A sequence scored
  with other companions, at another place in a pack, or with another amount of pack padding gets
  logprobs that differ in some tokens (up to 0.2 in logprobs of about -9 on the reduced model of the
  functional tests, up to 11 on the 35B recipes, while the mean loss barely moves). The two tests that
  ask for invariance are expected failures until this is solved
  (`test_score_does_not_depend_on_the_input_order`, `test_padding_does_not_change_the_scores` in
  `tests/functional_tests/test_groups/engine`); that results come back for the right Datum is tested
  separately with the packs held fixed (`test_scores_follow_the_caller_order`), where the scores are
  identical to the last bit. Two causes are known:
  - *Pack padding moves the last sequence's context-parallel cuts.* Context parallelism cuts every
    sequence into equal parts by its padded length. With `pad_to_max_length=True` the padding up to
    `seq_length` belongs to the last sequence of a pack, so that sequence is cut at other points than
    without padding, and its logprobs differ from its first unpadded cut onward (identical to the last
    bit before it). Making the padding a sequence of its own keeps the cuts (tried), but attention then
    computes on the padding as on real tokens. Proposed instead: cut the sequences first and append
    each rank's share of the padding afterwards, declared as tokens after the last sequence boundary
    (the padding cannot stay part of the last sequence: attention, rotary positions and the Gated
    DeltaNet / Mamba layers all derive a rank's layout from the global padded boundaries). Megatron's
    rotary and sequence-index code allow such a tail; whether Transformer Engine's fused attention does
    under context parallelism is not verified.
  - *Transformer Engine's `RMSNorm` rounds a row differently for another tensor size.* Found on the
    reduced model with forward hooks on every module, with the first cause removed: for a padded and a
    content-sized pack everything is identical to the last bit up to the RMS norm in front of an MoE
    block (`decoder.layers.3.pre_mlp_layernorm`, BF16 input). Its input is identical, and its output
    differs in one token by one BF16 step (7.8e-3) when the rank's token stream has another length
    (738 against 1024 tokens). The router's scores for that token then differ by 1e-4, and the
    difference grows through the expert choices. With every Transformer Engine `RMSNorm` replaced by a
    row-wise FP32 computation (a probe), padded and content-sized packs score identically to the last
    bit for all 16 Datums tried; the replacement is not a drop-in, it changed the mean loss of the
    random model from 9.23 to 9.01. Shown on the reduced model only; presumed for the 35B recipes.
    Ruled out: `torch.compile` and run-to-run noise. Options: a norm computed row by row (a change in
    Transformer Engine, or another norm implementation chosen in the model config), or a scoring
    contract that bounds a sequence's mean loss instead of every token.

- **Two engines in one process do not get bit-identical Gated DeltaNet gradients.** Two trainable engines
  built from the same recipe and checkpoint and given the same `forward_backward` calls (Qwen3.5 text
  recipe, Triton 3.8.0, deterministic kernels) agree bit for bit on every gradient except those of three
  Gated DeltaNet parameters: `conv1d.weight` (about 150 of 524,288 entries per layer), and single entries
  of `A_log` and `dt_bias`. The differences are at rounding scale (about 1e-6 against gradients of about
  5e-2), are there with one and with two pipeline stages, with and without the load-balancing loss, and
  are the same before and after gradient finalization. Moving an engine with `cpu()`/`cuda()` does not
  change them. Where such an entry has a near-zero gradient, one or two weights out of about 36 billion
  take a different Adam update, and the next update then differs broadly (gradient norms apart by about
  0.5%, a third of the weights updated differently). Since only these parameters' own gradients differ,
  the forward pass and the gradients passed to earlier layers are identical; the variation is in how
  these weight gradients are computed. Not settled: which kernel (the layer's convolution runs through
  `F.conv1d` or a custom causal convolution, and cuDNN deterministic mode is not set), whether it is
  random or depends on which engine was built second (the same weight difference has recurred across
  jobs), and why one differing weight changes the next update that much. To do: repeat with
  `torch.backends.cudnn.deterministic=True`, find which convolution branch runs, and compare the model's
  bf16 weights of the two engines after the first update. The movement test
  (`tests/functional_tests/test_groups/engine/functional/test_movement.py`) allows for this: the second
  engine takes the first one's weights before the second update. On the reduced model of the functional
  tests the same six convolution weights differ by up to 3e-4 of the largest gradient entry, between two
  engines and between repeated calls on one engine, so those tests compare gradients with a limit of
  1e-3. Comparisons between separate jobs (scoring, one update, resume) have reproduced exactly.
- **The MoE load-balancing loss makes the gradient depend on the parallel layout.** On the same packs
  (Qwen3.5 text recipe, CP 8, EP 8, 16 GPUs), the main gradient norm is 1.340354 with one data-parallel
  replica (two pipeline stages) and 1.308964 with two replicas (one stage); the loss sum and the token
  count are equal. With `model.moe_aux_loss_coeff=0` both layouts give 1.294082, and a detached MTP
  head's own norm is also equal (0.223458). So the primary and MTP gradients do not depend on the
  layout; the load-balancing term does, by about 2% of the total norm here. A likely source: the
  Qwen3.5 models use Megatron's `global_aux_loss`, whose routers divide a running sum of the tokens per
  expert by the number of microbatches seen so far in the update (`Router._apply_global_aux_loss`).
  Each replica counts its own microbatches, so the same packs give other averages when they are spread
  over more replicas. The engine clears these counts at `optim_step` and at `zero_grad`. Not settled:
  whether that is the whole difference, and which layout's value is the intended one. To do: compare
  the per-layer load-balancing loss values and their gradient norms between the two layouts, and read
  how Megatron scales that loss under `calculate_per_token_loss`.
- **With a coupled MTP head and two pipeline stages, two engines can differ by more than rounding**
  (the accumulation test `test_one_call_equals_four_calls[coupled_mtp]` runs on the reduced model with a
  limit of 1e-3). The accumulation check builds two engines from the same
  checkpoint and gives one the data as 1 call and the other as 4 calls (Qwen3.5 text recipe,
  `mtp_detach_heads=False`, PP 2, CP 8, EP 8, deterministic kernels). Their reduced gradient sums
  differ either by about 2e-5 relative (the check passes) or by 1.5e-4 (largest entry off by 8.0; the
  limit without a coupled head is 1e-4), and the gradient norm is 1.491987 or 1.491986. Which engine gets which
  value is not tied to the number of calls: it has been the 1-call engine in one run and the 4-call
  engine in another, and the larger difference has appeared on identical packs and on re-packed data.
  With a detached head, or a coupled head with `mtp_loss_scaling_factor=0`, the difference stays near
  2e-5. Not settled: what the two values come from, and whether this is the Gated DeltaNet variation
  above made larger by the MTP term. To do: repeat the check several times to see how often each value
  occurs, and compare the two engines' gradients per parameter to find where they part.
- **On the Lightning recipe the first `forward_backward` of an engine gives other MTP-head gradients
  than later calls.** Three identical calls on one engine with `zero_grad` in between: the loss sums are
  equal, scoring repeats to the last bit, and the model's weights do not change. Calls 2 and 3 differ
  only at rounding scale in the Mamba convolution weights (1e-4 of the largest gradient entry). Call 1
  differs from call 2 by 1.6e-3, and only in the parameters of the MTP head (15% to 30% of their
  entries, by up to 0.3%). A check that compares a first call with later ones fails on it (8.6e-4 to
  1.7e-3 against a limit of 1e-4), as the recipe test did at first; so did the older check with two
  fresh engines, where one engine's single call was compared with another's first and later calls. The
  Qwen3.5 recipe does not show it. Cause: Megatron compiles its fused functions with `torch.compile`
  (`megatron.core.jit.jit_fuser`). With `TORCH_COMPILE_DISABLE=1` the difference is exactly 0, and
  reseeding the random-number generators before each call changes nothing. So the first training call
  of a process runs another compiled variant of some fused function than later calls, and the MTP head
  shows it because its layers are not recomputed in the backward pass. The numbers of both variants
  are valid; they differ in rounding. The recipe test therefore takes its reference from the second
  call and prints the difference to the first. Not settled: which fused function it is. A warm-up of
  the fused functions a recipe uses, as Megatron's `_warmup_jit_function` does for a few of them, would
  remove the difference.
- **Results are not repeatable on Triton 3.7.1.** The Gated DeltaNet kernel has a race on Triton 3.7.1
  that changes results from call to call; Triton 3.8.0 does not show it. An environment whose Triton is
  3.7.1 needs 3.8.0 ahead of it on the Python path.
- **A job using the `ncclep` MoE dispatcher does not exit.** Scoring through the engine with
  `model.moe_flex_dispatcher_backend="ncclep"` gives the same logprobs as `hybridep`, with and without
  pipeline parallelism, but after `engine.close()` and `torch.distributed.destroy_process_group()` every
  rank prints `NCCL WARN Error: corrupted comm object detected` / `NCCL error 4 at nccl_ep.cc` and the
  process hangs with idle GPUs. Not settled: what still holds the NCCL expert-parallel handle after
  `close()`, and whether the engine should release it or the caller must change its shutdown order.
  `ncclep` training, checkpoints and export have not been run. `hybridep` jobs exit normally.

## Multimodal models

`qwen35_vl_35b_a3b_rl_16gpu_gb200_bf16` builds the full Qwen3.5 vision-language model and runs it on
text input. Checked so far on text input: construction, and `forward_only` giving the same mean NLL as
the text recipe. Missing:

- **Image and video input** (`TODO(multimodal)`): `Datum` has no pixel or grid fields, and
  `check_microbatches` rejects image and video placeholder tokens in `input_ids`. Needs the pixel
  data and grid sizes on the Datum, grid positions for visual tokens (the engine passes the same
  position on all three MRoPE axes, which is only right for text), and the per-rank vision mask the
  model requires for CP-sharded packed input.
- **Value head** (`TODO(multimodal)`): `output_head="value"` raises; the head has to replace the
  language model's output layer inside the wrapper.
- **Lookup by model.** The recipe is not in the registry: a multimodal checkpoint passed to
  `TrainingEngine(model, ...)` still resolves to the text recipe. Select the multimodal recipe by name.
- **Not run yet for this recipe:** `forward_backward` and `optim_step`, with and without the vision
  side frozen (`model.freeze_vision_model`, `model.freeze_vision_projection`), routing replay,
  checkpoints, `cpu()`/`cuda()`, and export (weight names against the multimodal HF layout).

## LoRA

- **LoRA on the critic** (`TODO(lora-critic)`): `lora=` with `output_head="value"` raises. Bridge's LoRA
  freezes every base parameter, the newly built value head included, and the adapter-only checkpoint
  keeps trainable tensors only, so the head has to be unfrozen after LoRA is applied and recorded with
  the adapters. The value-head and LoRA hooks would also each load the base, so a LoRA critic needs a
  single load (base weights, then the value head, then LoRA). `ppo_vllm.py` needs a critic option too.
- **Multi-LoRA**: an engine trains one adapter set. Bridge's `MultiLoRA` (`peft/multi_lora.py`) already
  wraps each target with several adapter slots, picks the slot per token segment
  (`set_tokens_per_adapter_slot`, with slot routing through the MoE dispatcher) and manages the slots
  (`init_adapter_slot`, `load_adapter`). The engine still needs a config for several adapters, an adapter
  per `Datum` with micro-batches ordered by adapter, and per-adapter optimizer state, checkpoints and
  export.
- **User-supplied adapters** (for RL as a service): users run one base model with different adapters
  and manage those adapters in their own way. The adapter code stays Bridge's; a user's own adapter
  implementation would need a fork of Bridge. Today an engine trains one adapter set, fresh or resumed
  from its own checkpoint, and `export(adapter_only=True)` already hands it out. Missing: loading
  adapter weights the user supplies into a running engine and swapping them for another set without
  rebuilding the base (Bridge's `MultiLoRA` already loads and clears adapters per slot), with a check
  that their rank, alpha, targets and expert layout match the `LoraConfig`; optimizer state kept per
  adapter across swaps; and an HF PEFT import for adapters trained elsewhere (Bridge loads Megatron
  adapter checkpoints with `load_peft_adapter_checkpoint` and exports HF adapters, but has no HF adapter
  import).
- **Adapter-only refit** (`TODO(lora-refit)`): the examples refresh vllm with merged weights,
  `bf16(W + s B A)`, which drops update elements below half a bf16 step of W. Refreshing vllm with the
  adapters instead needs a refresh that loads adapter tensors without reloading the weights, the expert
  adapters in a layout vllm loads (vllm 0.29 applies LoRA to Qwen3.5, GDN projections and MoE experts
  included, with per-expert adapters by default and outer-shared ones with `enable_moe_shared_loras`;
  Bridge's adapter export has the per-expert, 3D and shared-outer forms), and its decode cost and
  train/inference gap measured against merged refit.
- **Unmerged export of outer-shared expert adapters** (`TODO(lora-outer-shared-export)`):
  `export(adapter_only=True)` raises for `expert_adapters="outer_shared"`. Bridge's shared-outer adapter
  export names each expert's own factor after that expert's HF tensor, and a checkpoint that packs its
  experts (Qwen3.5) has one such name for all of them, so the PEFT conversion keeps one expert. It needs
  the stacked form the other layouts get: one `[experts, ...]` tensor per packed name.
- **Adapter conversion planning** is redone on every merged streaming export: Bridge rebuilds the
  adapter tasks, and only the base conversion tasks are cached.
- **FP32 adapters** (`lora_dtype`): Bridge's `LoRA.lora_dtype` reaches only adapters on plain
  `torch.nn.Linear`. Adapters on Megatron layers are built in the model's `params_dtype`, and
  `Float16Module` casts every tensor not marked `keep_in_fp32`, so FP32 adapters need Bridge's adapters to
  support them first (FP32 weights marked `keep_in_fp32`, and a cast of the BF16 input in their forward).
  `LoraConfig` does not expose it until then.
- **LoRA+** (a per-group `max_lr` ratio on `lora_B`) is not reachable from the engine, and
  `apply_adam_params` scales by `lr_mult` only, so wiring it needs the ratio rule too.
- **Routing state under LoRA**: `LoraConfig.freeze_routing` (on by default; Bridge's
  `LoRA.freeze_routing`) holds MoE routing at the base model's. With it off, as in Bridge's default LoRA,
  a router's expert bias keeps updating (Bridge saves it with the adapters), and so does quantile
  balancing's `qb_beta`, which Bridge's adapter checkpoint does not keep: on such models
  `forward_only(disable_adapters=True)` then scores the base weights with the moved state, and
  `export(adapter_only=True)` leaves that state out.
- **Vision-language freeze flags**: LoRA freezes every base weight whatever the recipe's `freeze_*`
  flags say; `LoraConfig.skip_frozen_modules` (on by default; Bridge's `LoRA.skip_frozen_modules`) keeps
  the adapters off the parts they freeze. Training the unfrozen parts in full is not reachable: Bridge's
  `VLMLoRA`, which does that, reads a `vision_projection` module that Bridge's Qwen3-VL model does not
  have.
- **Not run on GPU yet:** LoRA on the vision-language recipe.

## State, export and placement

- **Saving with an open accumulation window** (`TODO(save-mid-window)`): `save_state` requires the
  window to be closed.
- **Export of a value-head engine** (`TODO(value-export)`): the HF causal-LM layout has no slot for the
  head; a critic layout is undefined.
- **Export of a text-only model through a multimodal source** (`TODO(export)`) raises.
- **`cpu()`/`cuda()` with** `nccl_ub` (`TODO(nccl-ub)`), `optimizer_cpu_offload` (`TODO(hdo)`), the
  precision-aware optimizer when its master weights live in the Adam state (no FP8 weights, or delayed
  scaling; `TODO(precision-aware)`), NVFP4 weights (`TODO(nvfp4)`), or MoE expert weights or biases
  stored as one grouped tensor (`model.moe_single_grouped_weight`, `model.moe_single_grouped_bias`;
  `TODO(single-grouped-weight)`) raise. Quantized weights move in MXFP8 only (through Transformer
  Engine, with a new host copy on every move); other FP8 formats raise. Expert weights stored one
  parameter per expert move like any other weight.
- **`cpu()` with an open accumulation window** raises when MXFP8 weights share the gradient buffer and
  the parameter gathers are overlapped (`TODO(mxfp8)`): finishing the gathers zeroes the window's
  gradients. Between updates such an engine moves.
- **Checkpoint save strategy** (`TODO(checkpoint-config)`): torch_dist with CPU shared-memory staging is
  seeded by hand in `checkpoint.py`; it should come from a Bridge `CheckpointConfig` knob after measuring
  the alternatives.

## Input and output contract

- **Rank contract.** Every rank passes the same global list of Datums. Submission from designated ranks
  (`None` elsewhere) and a bounded-memory streaming provider are reserved and rejected.

## Examples

- The vllm rollout, sleep/wake and weight-refresh helpers live in `examples/engine/vllm_rollout.py`,
  not in the package; a user writing their own loop copies that file.
- The RL examples assume the DAPO-Math parquet and a Megatron checkpoint; no HF-hub-only quickstart.
- Convergence runs with routing replay at 128K and with LoRA have not been done; the runs so far are
  API checks.
