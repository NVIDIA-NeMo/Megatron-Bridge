# TrainingEngine examples

Examples for `megatron.bridge.engine.TrainingEngine`, an in-process, every-rank training object
built from a `TrainingRecipe`. All of them run under `torchrun` or `srun` with the recipe's world
size (16 ranks for the Qwen3.5-35B-A3B recipe used below) and share three arguments:

| Argument | Meaning |
|---|---|
| `--recipe` | Name of a recipe in `megatron.bridge.engine.recipes`, e.g. `qwen35_text_35b_a3b_rl_16gpu_gb200_bf16` |
| `--recipe-kwargs` | JSON for the recipe function, e.g. `'{"hf_path": "/models/qwen35-text-35b-a3b"}'` (a local HF directory with config, tokenizer and safetensors) |
| `--checkpoint` | Megatron checkpoint to load the model weights from |

The construction gate and the two RL examples also accept `--model <hf dir or id> --seq-length <tokens>
[--hardware GB300]` instead of `--recipe`/`--recipe-kwargs`. They then build every engine directly with
`TrainingEngine(model, seq_length=..., checkpoint_path=..., overrides=...)`: the recipe is resolved from the
model's HF config, the GPU family (detected from the device name unless given) and the context length,
taking the smallest registered context bucket that covers `--seq-length`
(`megatron.bridge.engine.recipes.resolve_recipe`; the registry currently holds the Qwen3.5-35B-A3B recipe
on GB300 up to 131072 tokens). `TrainingEngine.from_recipe` is used only on the `--recipe` path. Either
way the world size must be a multiple of the recipe's minimum GPU count (`recipes.min_gpus`: TP x PP x CP
and ETP x EP x PP both have to divide it; 16 for this recipe), and the extra GPUs become data parallelism.

The SFT example reads an offline-packed parquet (`input_ids`, `seq_start_id`, `loss_mask` per row);
the RL examples read the DAPO-Math-17k parquet (`prompt`, `reward_model`).

The engine's checks (scoring contract, gradient accumulation, `cpu()` / `cuda()`, the RL losses,
losses on the raw logits, LoRA, save, resume and export) are pytest tests in
`tests/functional_tests/test_groups/engine`: `functional/` runs on a reduced model on 4 GPUs, `recipe/`
on a recipe as shipped.

Environment that every run needs:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/tmp/triton-cache-${SLURM_JOB_ID}-${SLURM_PROCID}   # node-local, per rank
export VLLM_CACHE_ROOT=/tmp/vllm-cache-${USER}-gpu${SLURM_LOCALID}            # RL examples only
export HF_HUB_OFFLINE=1
```

A launch looks like this (one task per GPU):

```bash
srun --nodes=4 --ntasks-per-node=4 --gpus-per-node=4 \
    python examples/engine/<example>.py \
        --recipe qwen35_text_35b_a3b_rl_16gpu_gb200_bf16 \
        --recipe-kwargs '{"hf_path": "/models/qwen35-text-35b-a3b"}' \
        --checkpoint /checkpoints/qwen35-text-35b-a3b-megatron \
        <example arguments>
```

## Examples

### `construct_from_recipe.py` (construction gate)

Builds a trainable actor and a frozen reference from the same recipe, prints parallel info,
parameter counts and memory, closes the actor and checks the reference still works and the actor's
memory was released. Extra: `--skip-reference`; trailing `key=value` pairs are recipe overrides
(`model.context_parallel_size=4`). With `--model` both engines are built through
`TrainingEngine(model, seq_length=..., overrides=...)`, the `key=value` pairs becoming the constructor's
`overrides` dict.

### `sft_from_recipe.py` (SFT, checkpoints, export)

Engine-driven SFT on packed data, logged to W&B. Each step consumes `--packs-per-step` rows in
`--calls-per-step` accumulation calls; the learning-rate schedule lives in the script, the engine
takes the value per step.

```bash
... sft_from_recipe.py --parquet /data/packed/training.parquet --iters 50 --packs-per-step 32 \
    --calls-per-step 1 --wandb-project <project> --wandb-entity <entity> --wandb-name <run>
```

- `--save-at N --save-dir ROOT [--async-save]` saves an engine checkpoint after step N;
  `--resume-from ROOT` continues a run (the data cursor travels in `user_state`).
- `--export-dir DIR` writes an HF checkpoint at the end and verifies it. With `--lora-rank` it also
  writes and checks an adapter-only export in `DIR-adapter`, which records `--base-model-name-or-path`
  (the HF model `--checkpoint` holds) as the adapters' base.

### `refit_vllm.py` (refit to vllm on other GPUs: performance and accuracy)

A trainer on M GPUs (`--tp/--ep/--pp`, optionally `--fp8` or `--lora`) perturbs its weights and refits N
TP-1 vllm engines started separately (one `refit_vllm.py rollout --rank r` per GPU). It times each refit
on both sides (the rollout's time includes `reload_weights`) next to `export(streaming=True)`; checks that
vllm samples scored by `forward_only` stay within `--max-logprob-diff` of vllm's logprobs (skipped with
`--fp8`); and that every vllm parameter equals, bit for bit, what the same engine holds after loading the
trainer's export. Prints `REFIT VLLM PASSED`. The launch is in the module docstring.

### `grpo_vllm.py` (GRPO + truncated importance sampling, vllm colocated)

Per round: refresh vllm's weights from the policy's streaming export, offload the policy, sample
`--group-size` responses per prompt with vllm (one replica per rank, sharing the GPUs through sleep
mode), score with the DAPO rule, normalize rewards within each group, bring the policy back, record
`old_logprobs`, and run `--steps-per-round` PPO-clip updates of `--calls-per-step` calls each.

```bash
... grpo_vllm.py --parquet /data/dapo-math/data/dapo-math-17k.parquet \
    --rounds 60 --prompts-per-round 32 --group-size 8 --max-tokens 126976 \
    --lr 1e-6 --clip-low 0.2 --clip-high 0.28 --tis-coef 2.0 --vllm-cuda-graphs \
    --wandb-project <project> --wandb-entity <entity> --wandb-name grpo_dapo128k \
    --eval-every 10 --save-dir /ckpt/grpo_dapo128k --wall-seconds 13500
```

Knobs:

- `--max-tokens` is the response cap; `--max-prompt-tokens` (1024) plus the cap must stay below the
  recipe's sequence length (131072), so 126976 is the largest cap for this recipe and the one used
  above (full 128K sequences). The vllm model length is set from the two. Expect about 35 minutes of
  generation per round of 64 samples at this cap on 16 GB300 GPUs; 32768 cuts that to about 12
  minutes for 256 samples but truncates this model's longest reasoning traces.
- `--vllm-cuda-graphs` lets vllm compile and capture CUDA graphs (about 4x faster decoding; off by
  default). `--gpu-memory-utilization` (0.5) is vllm's share of each GPU while the engines are
  offloaded.
- `--router-replay` turns on rollout routing replay: vllm returns the experts each token was routed
  to, the samples carry them into `Datum.routed_experts`, and the policy replays them when it scores
  (`old_logprobs`) and trains, so the MoE routing matches the one that produced the samples. The
  recipe gets `router_replay=True` (Megatron's routing replay on, fused router off). The reference
  and the critic score the same Datums without the field and keep their own routing.
- `--eval-every N` scores a fixed held-out set (`--eval-prompts` prompts from parquet row
  `--eval-offset`, de-duplicated against the training prompts, `--eval-samples` each) with the same
  weights right after the training batch; reported as `eval_*`.
- `--save-every N --save-dir ROOT` checkpoints the trainable engines under `ROOT/<engine>`;
  `--resume-from ROOT` continues from the latest checkpoint. `--wall-seconds S` stops cleanly before
  a job time limit (save, exit) so a chained job can resume; the W&B run id is the run name, so chained
  jobs append to one run.

- `--rollout-world N` runs vllm on N GPUs of its own instead of colocated: start
  `vllm_rollout_remote.py` once per rollout GPU next to the trainer. The weight refresh is a refit through
  the refit API (`connect_rollout` once, `refit()` every round, enqueued so the policy's scoring overlaps
  the transfer), the policy stays resident, and prompts and samples go through a TCP store on rank 0
  (`--rollout-port + 1`). The rollout's `--max-model-len` must cover `--max-prompt-tokens` plus
  `--max-tokens`; pass `--rollout-address <rank 0 host>` (trainer) and `--address` (rollout) across
  nodes. `--router-replay` and `--measure-merge-every` need the colocated rollout.

  ```bash
  CUDA_VISIBLE_DEVICES=0,1,2,3 ... -m torch.distributed.run --nproc-per-node 4 grpo_vllm.py \
      <arguments above> --rollout-world 4 --rollout-port 29600 &
  for r in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$((r + 4)) python vllm_rollout_remote.py --rank $r \
      --rollout-world 4 --port 29600 --hf-path <hf path> --max-model-len 128064 & done; wait
  ```

Each round prints one JSON line (`[grpo] {...}`) with reward, accuracy, response length, truncation,
train-versus-vllm logprob agreement, clip and TIS fractions, grad norms, timings and the held-out
numbers, mirrored to W&B when a project is given.

### `ppo_vllm.py` (PPO + reference KL + critic, vllm colocated)

Same loop with three engines from one recipe: the policy, a frozen reference (`trainable=False`)
that provides `reference_logprobs` for the k3 KL penalty, and a value-head critic
(`output_head="value"`) scored and updated every round (GAE from the terminal reward, clipped value
loss). The engines and vllm take turns on the same GPUs through `cpu()` / `cuda()` and sleep mode.
Takes every `grpo_vllm.py` argument plus:

```bash
... ppo_vllm.py <grpo arguments> --kl-beta 0.01 --critic-lr 1e-5 --value-clip 0.5
```

Round lines are `[ppo] {...}` and add `value_abs_error`, `value_clipped_fraction`,
`critic_grad_norms` and `kl_per_token`.

`--lora-rank R --lora-alpha A` (both RL examples) trains LoRA adapters on the frozen policy instead of
its full weights; the agreed setting is rank 32 with alpha 64. The weight refresh still sends vllm full
tensors, with the adapters merged in. In `ppo_vllm.py` no reference engine is built: the policy scores
the reference with `forward_only(disable_adapters=True)`, after the critic's update.

### `rl_commented_copy.py` (RL at full context with short generations)

The `grpo_vllm.py` loop on a synthetic task whose length is in the prompt instead of the response, so
every sequence trains at the recipe's context while a round generates only a few hundred tokens per
sample. Options add the engines of `ppo_vllm.py` to the loop (see below). A prompt is a generated Python module of about `--prompt-tokens` tokens followed by the request
to copy one named function and comment it. The reward is `density` when the copy is exact (`fidelity`
is 1) and 0 otherwise, so `accuracy` in the round line is the share of exact copies:

- `fidelity`: share of matching lines between the response's code (comments and docstrings removed) and
  the requested function, which sits at a random depth of the prompt. It should start high and stay
  there; a drop means the policy is losing the long context.
- `density`: with `amount = comment characters / (--comment-ratio x code characters)`, it rises with
  `amount` to 1, stays 1 up to `amount = 1.2` and falls to 0 at `amount = 2`. The prompt asks for
  comments but not for an amount, so a pretrained model starts low and this is the part that climbs.

With `fidelity * density` and no fall beyond the asked amount the reward climbs and then becomes
unstable: a rewritten function with many comments is paid more than an exact copy with few, and the
policy learns ever longer comments and changed code.

```bash
... rl_commented_copy.py --rounds 40 --prompts-per-round 16 --group-size 1 --batch-baseline \
    --prompt-tokens 128000 --max-tokens 2048 --lr 1e-6 --line-credit 2 --copied-lines density \
    --eval-every 20 --eval-prompts 16 --eval-samples 2 \
    --wandb-project <project> --wandb-entity <entity> --wandb-name rl_commented_copy128k
```

Three options, all off by default, add engine features to the loop; with all three it is PPO with
routing replay, and every engine takes its turn on the GPUs:

- `--router-replay`: vllm returns the experts it routed every token to, and the policy replays them
  when it scores and trains.
- `--kl-beta B`: a frozen reference engine is built from `--checkpoint`; it scores every round's samples
  and the loss gets a KL penalty of weight `B` against it.
- `--critic`: a value-head engine predicts each response's reward (its density with `--line-credit`).
  Its estimate replaces the batch mean as the baseline of the advantages, the per-line credit is
  applied on top, and the critic is trained on the round's samples (`--critic-lr`, `--value-clip`).

No dataset is read: prompts are generated per round from `--seed` and the prompt index, identically on
every rank, and the held-out set uses indices no round reaches. `--prompt-tokens` plus `--max-tokens`
must fit the recipe's sequence length. Reasoning is off in the chat template unless `--thinking` is
given. `--batch-baseline` normalizes rewards over the round's whole batch instead of within each prompt's
group, which is sound because every prompt is the same task; it allows `--group-size 1`, one response per
prompt and so one sequence per GPU. `--responses-dir` writes every round's responses (training and
held-out) to `round-NNNN.jsonl`, one line per response with its text, target function and scores.
`--line-credit C` credits the copy per line instead of per response: the tokens of a code line that does
not copy the requested function in its place get the advantage `-C`, and all tokens outside code lines
get the response's advantage, then computed from the density alone. A response-level reward says that a
copy was wrong but not where; the per-line credit penalizes the wrong line itself. `--copied-lines` sets
what the tokens of correctly copied lines get: `zero` (default), `response` (the response's advantage),
`density` (`+C` times the response's density) or `credit` (`+C`). With `credit` a response without any
comment is paid on every token, and after some tens of rounds the policy writes the bare function;
`density` keeps the bonus that repairs the copy without that payment. Round lines then add
`line_credit_samples` and `wrong_line_tokens`. `E2E_RL_TEST.md` in this folder describes the end-to-end
test built on this example: its design, the commands, the metrics and the pass criteria. The engine,
update, checkpoint and W&B arguments are those of `grpo_vllm.py`; LoRA is not exposed. Round lines are
`[rl] {...}` and add `fidelity_mean`, `density_mean` and `prompt_tokens_mean` (and their `eval_*`
counterparts), the time of every engine operation and the GPU memory; a `[setup] {...}` line opens the
run and a `[rl summary] {...}` line closes it.

## Shared modules

- `commented_copy.py`: the commented-copy task, standard library only: the prompt generator
  (`build_prompt`) and the reward (`grade`, `score`).
- `dapo_math.py`: DAPO-Math prompt loading with the chat template, the +1/-1 reward, GRPO group
  normalization, GAE, and the sample-to-`Datum` assembly (prompt plus response, response-only loss mask,
  per-token `advantages` and `rollout_logprobs`, `routed_experts` when vllm returned them;
  `without_routing` strips the field for engines that should route natively).
- `dapo_math_reward.py`: verl's DAPO scorer, copied unchanged (Minerva-style `Answer:` extraction
  first, then the last `\boxed{}`).
- `vllm_rollout_remote.py`: vllm on its own GPUs. `RemoteVllmRollout` is the trainer's drop-in for
  `VllmRollout` (refresh by refit, generation through a TCP store on rank 0); run as a script, it is one
  rollout rank (a TP-1 vllm engine that loads each refit with `reload_weights`).
- `vllm_rollout.py`: vllm 0.29 in the training process (`distributed_executor_backend="external_launcher"`,
  one data-parallel replica per rank, `async_scheduling=False`), weight refresh through the runner's
  layerwise reload from `engine.export(streaming=True)`, sleep level 2 between rounds, and sharded
  generation with an all-gather so every rank holds the same sample list. Ranks without prompts still
  drive their engine so the data-parallel coordination stays in lockstep. With
  `return_routed_experts=True` each sample also carries vllm's per-token expert ids
  (`[prompt + response - 1, num_moe_layers, topk]`, the last sampled token has none). vllm records a
  slot for every decoder layer, so the adapter keeps only the policy's MoE layers, passed as
  `moe_layers=policy.router_replay_layers`; for a model mixing dense and MoE layers that is where the
  numbering is translated. Where Megatron's layer numbering differs from the HF model's (Qwen3.5 is
  built as two Megatron layers per HF layer), the recipe's `router_replay_layer_index` translates it.

## Residency protocol used by the RL examples

1. Policy on the GPU, vllm asleep: refresh vllm's weights from the policy (about 6 s for 35B).
2. `policy.cpu()` (and the other engines): vllm wakes its KV cache and generates.
3. vllm sleeps; engines come back one at a time for scoring and updates.

With 276 GiB GPUs the whole bf16 model fits in one vllm replica per rank, so no vllm tensor
parallelism or inter-process weight transfer is needed.
