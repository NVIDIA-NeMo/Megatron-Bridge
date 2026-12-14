# Long-context RL end-to-end test ("commented copy")

An end-to-end test of reinforcement learning on `megatron.bridge.engine.TrainingEngine`, for any recipe
that the RL examples of this folder can run. It is a GRPO loop (Group Relative Policy Optimization) in
which every training sequence fills the recipe's context, a round generates only a few hundred tokens per
sequence, and the reward climbs and then holds a plateau. This document explains how the test is designed
and why, how to run it, and how to read the result.

The test is the example `rl_commented_copy.py` with a fixed set of arguments. The recipe, the checkpoint
and the launch are those of every example in this folder (`README.md`); the test adds nothing to them. It
reads no dataset and needs no external environment or reward service: prompts are generated and responses
are graded by code in this folder.

The test has two commands (section 3.2). The **GRPO command** trains the policy alone. The **full
command** turns on every engine feature the script exposes, so that one run exercises them together:
routing replay, a frozen reference engine, a critic with a value head, movement of three engines between
the GPUs and host memory, and checkpoints of the trainable engines (section 2.6).

**The E2E test is the full command.** It is what the nightly pipeline runs for a recipe, and what a recipe
must pass to enter the recipe library (`src/megatron/bridge/engine/TESTSUITE.md`). The GRPO command is
the cheaper diagnostic: when a full run fails, it tells whether the policy's training alone is at fault or
one of the added features.

The test's constants (comment target, number of rounds, thresholds) were calibrated with the GRPO command
on one recipe, a mixture-of-experts model at a 131,072-token context. Section 4.4 says what to check when
the test is used with another recipe.

## 1. What the test must show

| Requirement | How the test meets it |
|---|---|
| Training at long context | Every prompt is filled to `--prompt-tokens`, set to the recipe's sequence length minus the response cap, so the trainer runs forward and backward over nearly the full context for every sequence. |
| A reward that climbs | The prompt asks for comments but not for an amount; the reward pays for a specific amount, which a pretrained model does not write on its own. |
| A reward that then stays | The reward is bounded and pays only exact copies, and the loss credits the copy line by line (sections 2.2 and 2.3). |
| Cheap rollout | The length is in the prompt. Reading a prompt is parallel and cheap; generating tokens is sequential and slow. Responses are a few hundred tokens. |

## 2. Design

### 2.1 The task

```
prompt (--prompt-tokens long)                                     response (a few hundred tokens)
+-------------------------------------------------------------+   +-----------------------------+
| generated Python functions, no comments, random names and   |   | ```python                   |
| constants, as many as fit the token budget                  |   | # comments ...              |
| ... def clamp_total_b2ea(...): ... more functions ...       |-->| def clamp_total_b2ea(...):  |
|                                                             |   |     ...                     |
| "Copy the function `clamp_total_b2ea` from the code above   |   | ```                         |
|  and add comments that explain it. Answer with one python   |   +-----------------------------+
|  code block that contains only this function."              |
+-------------------------------------------------------------+
```

- **The functions are synthetic** (`env/commented_copy.py`, `_function_source`): three parameters, 4 to 8
  statements (assignments, `if` blocks, `for` loops) of random arithmetic, and a `return`. Names carry a
  random 4-digit tag. A function can be copied but not guessed.
- **The prompt is as long as the budget.** `build_prompt` adds functions until the chat-templated prompt
  is within a few percent of `--prompt-tokens` (on the order of a thousand functions at 128,000 tokens),
  so the same task serves any context length.
- **The requested function sits at a random depth of the prompt**, so an exact copy requires reading the
  long context.
- **Prompts are reproducible and need no dataset:** prompt `i` of a run is generated from `(--seed, i)`,
  identically on every rank. Held-out prompts use indices that no training round reaches.
- **The prompt never says how many comments are wanted.** That unstated amount is what the policy learns.

### 2.2 The reward

Two measurements are taken from a response (`env/commented_copy.py`, `grade`):

```python
answer = response.rsplit("</think>", 1)[-1]            # ignore any reasoning
fenced = _FENCE.search(answer)                         # first ```...``` block, else the whole answer
stripped = _strip_comments(fenced.group(1) if fenced else answer)
if stripped is None:                                   # not valid Python (also: cut off at the token limit)
    return 0.0, 0.0
code, comment_size = stripped                          # code normalized by ast.unparse, comments counted
reference = ast.unparse(ast.parse(target_source))
fidelity = SequenceMatcher(None, reference.splitlines(), code.splitlines(), autojunk=False).ratio()
amount = comment_size / (comment_ratio * _size(reference))
density = max(0.0, min(amount, 1.0, (_ZERO_AT - amount) / (_ZERO_AT - _FULL_UNTIL)))
```

- **Fidelity** is the share of matching lines between the response's code, comments and docstrings
  removed, and the requested function. 1.0 is an exact copy.
- **Density** measures the amount of comments against a target. `amount` is comment characters divided by
  `--comment-ratio` (default 5) times the code characters of the requested function. Density rises with
  `amount` to 1, stays 1 up to 1.2 times the target, and falls to 0 at 2 times the target. With the
  default: full at 5x to 6x comments, zero at 10x.

The reward (`score`) is **the density of an exact copy, and 0 for any other response**.

Why it has this shape:

- **The gate on an exact copy.** With `fidelity x density` a rewritten function with many comments scores
  more than an exact copy with few (0.7 x 1.0 against 1.0 x 0.4), so the policy is paid to trade the copy
  for comments.
- **The fall beyond the target.** With no upper bound, responses keep growing until some are cut off at
  the token limit, and long commentary about the code leads the model to rewrite the code it describes.
- **A target above what the pretrained model writes.** The reward must start well below 1 to have room to
  climb. A target close to the model's own habit gives a high start and no clear hill (section 4.4).
- **Lines, not characters, for fidelity.** The generated functions look alike, so a character comparison
  would give a wrong function about half credit.
- **Density against the requested function's size,** not the response's, so leaving code out cannot raise
  it. Docstrings count as comments.

### 2.3 The loss: credit for the copy, line by line

The reward alone does not hold a plateau. Under any of the rewards above, the policy starts to alter lines
while copying after a few rounds of updates (a `for` or `if` header dropped, a constant replaced). A
response-level reward tells the policy that a copy was wrong, but not where.

`--line-credit C` therefore gives the PPO-clip loss one advantage per token instead of one per response
(`rl_commented_copy.py`, `copy_credits` and `line_advantages`; the lines are classified by
`commented_copy.line_credits`):

| Token belongs to | Advantage | Why |
|---|---|---|
| A code line that is not the copy (changed, added, or written where a line was left out) | `-C` | Penalizes the wrong line itself. |
| A code line copied in its place | `+C x density of the response` | Repairs the copy; scaled so that a response without comments earns nothing. |
| Anything else (comments, blank lines, the code fence) | The response's advantage, computed from its density alone (with `--critic`: the critic's estimate, section 2.6) | Trains the amount of comments, without a wrong line pulling down the comments around it. |

```python
on_copied = {"zero": 0.0, "response": sample.advantage,
             "density": credit * sample.extras["density"], "credit": credit}[copied]   # --copied-lines
torch.where(credits < 0, -credit, torch.where(credits > 0, on_copied, advantages))     # per token
```

The test uses `--line-credit 2 --copied-lines density`. What the other choices of `--copied-lines` do:

- `zero` and `response`: the copy degrades in the first rounds and does not come back. The bonus on
  copied lines is what repairs it.
- `credit` (a flat `+C`): the copy is repaired and the reward plateaus, but a response without any comment
  is then paid on every token. After some tens of rounds the policy writes the bare function and the
  reward falls to 0 for good.
- `density`: keeps the repair and removes that payment.

The reward of section 2.2 stays what is reported and judged; with `--line-credit` the loss sees its two
parts separately. A response whose code is not valid Python gets one advantage for the whole response.

### 2.4 The round

One round (`rl_commented_copy.py`, `main` and `rollout_round`); the steps in brackets run only with the
option named (section 2.6):

```
 1. commented_copy.build_prompt     --prompts-per-round prompts, each --prompt-tokens long
 2. vllm_rollout.VllmRollout        policy weights refreshed into vLLM, policy offloaded to host memory,
                                    1 response per prompt, the prompts shared out over the vLLM replicas
                                    (one replica per rank), plus the held-out set on evaluation rounds
                                    vLLM also returns every token's experts (not with --no-router-replay)
 3. commented_copy.score            reward, fidelity, density per response
 4. density_advantages              (density - batch mean) / batch std, over the round's responses
[5. reference engine                --kl-beta: moved to the GPUs, scores the samples, moved back]
[6. ppo_vllm.critic_round           --critic: moved to the GPUs, scores the samples, its estimates become
                                    the advantages, it is trained on the samples, moved back]
 7. line_advantages                 per-token advantages on code lines (section 2.3)
 8. grpo_vllm.train_round           policy back on the GPUs: record old logprobs, then --steps-per-round
                                    optimizer steps of --calls-per-step accumulation calls each, PPO-clip
                                    with truncated importance sampling [and the KL penalty]
 9. one "[rl] {...}" JSON line      to the log of rank 0, and to W&B when a project is given
```

- **One response per prompt (`--group-size 1 --batch-baseline`).** GRPO scores a response against the
  other responses to the same prompt, which needs at least two per prompt. Here every prompt is the same
  task at the same length, so the round's whole batch is a fair baseline. A round is then as many
  sequences as prompts, which keeps rounds short.
- **16 prompts per round, 2 optimizer steps per round, learning rate 1e-6.** The 16 sequences are split
  into 2 steps of 2 accumulation calls, 4 sequences per call (the script's defaults for the update).
- Steps 2, 6 and 8 reuse `vllm_utils/vllm_rollout.py`, `ppo_vllm.py` and `grpo_vllm.py`; `README.md` in this folder
  describes them and how the engines and vLLM take turns on the GPUs.

### 2.5 Files

| File | Role |
|---|---|
| `examples/engine/env/commented_copy.py` | The task: prompt generator, reward, line credits. Standard library only. |
| `examples/engine/rl_commented_copy.py` | The training script: arguments, the round above, statistics, save and resume. |
| `examples/engine/grpo_vllm.py`, `ppo_vllm.py`, `vllm_utils/vllm_rollout.py`, `env/dapo_math.py` | Shared loop pieces (policy update, critic update, logging, checkpoints), vLLM rollout, sample-to-`Datum` assembly. |

### 2.6 Engine features and the options that turn them on

Routing replay is on by default; the other options are off, and the script then runs GRPO with one
engine.

| Option | What it adds to the round | Engine features it exercises |
|---|---|---|
| (none) | - | construction from a recipe or by model name, weight export into vLLM, `cpu()` / `cuda()` of an idle engine, scoring, PPO-clip with per-token advantages and truncated importance sampling, gradient accumulation over calls, optimizer steps |
| `--router-replay` (the default; `--no-router-replay` turns it off, which a model without MoE layers needs) | vLLM records the experts every token was routed to (prompt included); the policy replays them when it scores and trains | MoE routing replay with a generation backend's routing |
| `--kl-beta B` | A frozen reference engine, built from the same checkpoint, scores the samples; the loss adds `B` times the KL divergence from it | a frozen engine next to a trainable one; a second engine taking its turn on the GPUs |
| `--critic` | A value-head engine predicts each response's density at every response token. The advantage of a token is the density minus the critic's prediction, normalized over the round; code lines then get the line credit of section 2.3. The critic is trained on the round's samples with the clipped value loss (`--critic-lr`, `--value-clip`) | the value head and value loss; a second trainable engine; three engines taking turns |
| `--save-dir D --save-every N`, `--wall-seconds S`, `--resume-from D` | `save_state` of every trainable engine; a later job continues at the next round | checkpoints of several engines, resume |

- **The reference replays vLLM's routing, as the policy does; the critic keeps its own.** With its own
  routing the reference can differ from the policy by several nats on single tokens before any update
  (for example when the recipe trains with MXFP8 weights while vLLM serves BF16), and the KL term is
  exponential in that gap, so one token could dominate an update.
- **The critic changes the baseline, not the task.** Without it the baseline of a response's advantage is
  the round's mean density; with it, the critic's prediction for that response. The line credit is applied
  after either.
- **The KL penalty starts at 0.** Before the first update the policy equals the reference and both use
  the same routing, so `kl_per_token` of round 0 holds only the effect of the round's first update on
  the second.
- LoRA is not exposed by this script (`grpo_vllm.py` and `ppo_vllm.py` have it).

## 3. How to run

### 3.1 What is needed

Nothing beyond what `grpo_vllm.py` needs for the same recipe (`README.md`, top section):

- **A recipe and its checkpoint.** Either `--recipe <name> --recipe-kwargs <json>` or
  `--model <hf dir or id> --seq-length <tokens>`, plus `--checkpoint <megatron checkpoint>`. The recipe's
  `hf_path` provides the tokenizer, the chat template and the weights vLLM serves. The Megatron checkpoint
  is that HF model converted with Bridge's conversion CLI (`scripts/conversion/convert.sh import`,
  described in `scripts/conversion/README.md`).
- **The recipe's world size:** one process per GPU, a multiple of the recipe's minimum GPU count.
- **vLLM in the same Python environment,** with the environment variables that `README.md` lists.
- **Reasoning off.** The script passes `enable_thinking` to the chat template, off unless `--thinking` is
  given. For a model that reasons anyway, the grader ignores everything up to `</think>`, but the
  reasoning costs generation time and counts against `--max-tokens`.

- **A vLLM that can return routed experts** (`enable_return_routed_experts`), since routing replay is on
  by default.
- **For the full command:** host memory for three engines (policy, reference, critic), which wait there
  while another one or vLLM uses the GPUs.

### 3.2 The test commands

`...` stands for the launch line and the engine arguments of `README.md`.

**The GRPO command** (the policy alone, with routing replay; a diagnostic, not the test):

```bash
... rl_commented_copy.py \
    --rounds 40 --prompts-per-round 16 --group-size 1 --batch-baseline \
    --prompt-tokens <prompt budget> --max-tokens 2048 --lr 1e-6 \
    --line-credit 2 --copied-lines density \
    --eval-every 20 --eval-prompts 16 --eval-samples 2 \
    --wandb-project <project> --wandb-entity <entity> --wandb-name <run>
```

**The full command** (the E2E test; every feature of section 2.6): the same, plus

```bash
    --kl-beta 0.01 --critic \
    --save-dir <dir> --wall-seconds <seconds> --require-resume   # and --resume-from <dir> in every job after the first
```

The full command is split over at least two jobs (section 3.3), so that saving and resuming the policy
and the critic are part of the test. `--require-resume` makes that a pass criterion: a run that no job
resumed fails. Choose `--wall-seconds` so that one job cannot hold all rounds. The job's time limit alone
does not split the run: a job the scheduler stops saves nothing to resume from.

| Argument | Value | Why |
|---|---|---|
| `--prompt-tokens` | The recipe's sequence length minus `--max-tokens`, rounded down to a convenient number (128,000 for a 131,072-token recipe) | Fills the context. The script refuses a budget that does not fit with `--max-tokens`. |
| `--max-tokens` | 2048 | Response cap; a response at the comment target is a few hundred tokens. |
| `--rounds` | 40 | Long enough to pass the weak phase and show the plateau (section 4.2). |
| `--prompts-per-round`, `--group-size`, `--batch-baseline` | 16, 1, set | Section 2.4. The 16 is not tied to the number of GPUs. |
| `--line-credit`, `--copied-lines` | 2, `density` | Section 2.3. |
| `--comment-ratio` | 5 (the default, not passed) | Section 2.2. |
| `--eval-every`, `--eval-prompts`, `--eval-samples` | 20, 16, 2 | 32 held-out responses at rounds 0 and 20; informative, not judged. |
| `--kl-beta` (full command) | 0.01 | The value `ppo_vllm.py` uses: enough to exercise the reference engine and the penalty, small against the policy loss. |

- **W&B is optional.** With `WANDB_API_KEY` set and the `--wandb-*` arguments, every round is logged to
  the run and the run's summary holds the numbers of section 4.3; without them the same lines are in the
  log of rank 0.
- **Verdict:** the last line of rank 0 that starts with `RL COMMENTED COPY` says how the job ended
  (libraries may print more lines after it at exit), together with the exit status.

  | Last line | Exit status | Meaning |
  |---|---|---|
  | `RL COMMENTED COPY EXAMPLE PASSED` | 0 | All rounds are done and the run met the pass criteria of section 4.3. |
  | `RL COMMENTED COPY TEST FAILED: <criteria missed>` | 1 | All rounds are done and the run misses those criteria. |
  | `RL COMMENTED COPY STOPPED FOR WALL TIME, NOT JUDGED: ...` | 0 | `--wall-seconds` stopped the job before the last round (section 3.3); submit the next job. |
  | `RL COMMENTED COPY FINISHED, NOT JUDGED: ...` | 0 | `--rounds` is below 12, such as the smoke test. |

  A run of 12 rounds or more is always judged when its last round is done. If the finishing job did not
  find the earlier rounds (for example a wrong `--resume-from` directory), it fails on `rounds_logged`.
- **To read what the policy writes,** add `--responses-dir <dir>`: every round's responses are written to
  `round-NNNN.jsonl`, one line per response with its text, the requested function and its scores.

### 3.3 Splitting the run across jobs

If one job cannot hold 40 rounds, add `--save-dir <dir> --wall-seconds <seconds>`, with the seconds 10 to
15 minutes below the job's limit. The script then saves and exits before the limit. Submit the same
command again with `--resume-from <dir>` added: it continues at the next round and appends to the same
W&B run. Every job pays the startup (model load, vLLM) again, and a saved state holds the full training
state of every trainable engine (the policy, and the critic with `--critic`), so plan the storage.
`--save-every N` saves every N rounds as well.

The round lines of the whole run are kept in `<dir>/rounds.jsonl`, so the job that finishes the run
prints the summary of all rounds (section 4.1), not only of its own.

- **Give `--save-dir` and `--resume-from` the same directory in every job.** A job reads the earlier
  rounds from `--resume-from` and writes all rounds to `--save-dir`; with two directories the next job
  would not find them.
- **Keep `--wandb-name` the same in every job.** The name is the W&B run id, which is how the jobs append
  to one run.

### 3.4 Smoke test

The same command with `--prompt-tokens 16000 --rounds 2` exercises the whole path (model load, vLLM,
rollout, update, logging) with short prompts; its time is nearly all startup. A run of fewer than 12
rounds is not judged against the pass criteria.

## 4. Reading the result

### 4.1 The lines of a run

Rank 0 prints three kinds of JSON lines. With W&B, the round lines are the run's charts and the summary
line is the run's summary.

| Line | When | Content |
|---|---|---|
| `[setup] {...}` | once per job, before the first round | the recipe, its sequence length and parallel layout, which features are on, the round the job starts at, and the versions of torch, Megatron-Core, Transformer Engine and vLLM |
| `[rl] {...}` | every round | the fields below |
| `[rl summary] {...}` | once, when the last round is done | the numbers the pass criteria use (section 4.3), over all rounds of the run |

Fields of the round line that this test uses:

| Field | Meaning |
|---|---|
| `reward_mean` | Mean reward of the round's responses. |
| `accuracy` | Share of responses with a reward above 0: exact copies whose comment amount is below the point where density reaches 0. |
| `fidelity_mean`, `density_mean` | The two measurements of section 2.2, each averaged over all responses. |
| `prompt_tokens_mean`, `response_tokens_mean`, `truncated_fraction` | Sequence lengths, and the share of responses cut off at `--max-tokens`. |
| `train_vs_vllm_abs_logprob_diff` | Mean absolute gap between the log-probabilities the trainer computes for the sampled tokens and those vLLM reported: the check that both hold the same weights. |
| `skipped_updates`, `grad_norms`, `clipped_fraction` | Health of the optimizer steps. |
| `line_credit_samples`, `wrong_line_tokens` | Responses that received per-token advantages, and tokens that received `-C`. |
| `eval_*` | The same statistics on the held-out prompts, on evaluation rounds. |
| `sequences`, `loss_tokens`, `lr` | Size of the round's update: sequences trained on, response tokens in the loss, learning rate. |
| `rollout_seconds`, `train_seconds`, `round_seconds` | Time of the rollout (steps 2 to 4 of section 2.4), of the policy's update, and of the whole round. |
| `forward_backward_seconds`, `optim_step_seconds` | Time inside the policy's `forward_backward` calls and inside its `optim_step` calls. `train_seconds` also holds the scoring forward that gives the old logprobs. |
| `policy_tflops_per_gpu` | Throughput of the policy's `forward_backward` calls, in TFLOP/s per GPU: Bridge's FLOPs estimate for a training step over the round's real tokens (`flop_utils.num_floating_point_operations`, the estimate Bridge's training loop reports), divided by `forward_backward_seconds` and the GPU count. Padding is not counted. |
| `policy_step_tflops_per_gpu` | The same FLOPs divided by `forward_backward_seconds + optim_step_seconds`: the throughput of the whole training step, as Bridge's training loop reports it. |
| `refit_seconds` | Time to refit vLLM with the policy's weights: every rank streams the policy's export (`export(streaming=True)`) into its vLLM replica on the same GPU, from the call until the weights are loaded. |
| `policy_cpu_seconds`, `generate_seconds`, `policy_cuda_seconds` | Other parts of the round: the policy's move to host memory, generation, and the policy's move back to the GPUs. |
| `gpu_free_after_offload_gib`, `gpu_peak_gib` | GPU memory of rank 0: free once the policy is on the host (a value that falls from round to round is a leak), and the peak allocation of the round. |
| `resumed_from_round`, `resume_seconds` | Only in the first round of a job that resumed: the round it continued at and the time `load_state` took. |
| `save_seconds` | Only in a round after which `--save-every` saved. |
| `routing_mib` | With routing replay: size of the routing vLLM returned for the round's sequences. |
| `reference_seconds`, `kl_per_token` | With `--kl-beta`: time of the reference engine's turn (move in, score, move out), and the KL divergence of the policy from the reference per loss token. |
| `critic_seconds`, `value_abs_error`, `value_clipped_fraction`, `critic_grad_norms`, `advantage_raw_mean` | With `--critic`: time of the critic's turn, its mean absolute error against the returns, the share of clipped value updates, the gradient norms of its optimizer steps, and the mean advantage before normalization. |

Fields of the summary line ("start" is the first 4 rounds, "end" the last 8):

| Field | Meaning |
|---|---|
| `rounds_logged`, `skipped_updates_total` | Rounds of the whole run, and optimizer steps that were skipped. |
| `prompt_fill_min` | Lowest `prompt_tokens_mean` of any round, as a share of `--prompt-tokens`. |
| `fidelity_first_round` | `fidelity_mean` of the run's first round. |
| `reward_start_mean`, `reward_end_mean`, `reward_hill` | Mean `reward_mean` of the start and of the end, and their difference. |
| `reward_end_min`, `accuracy_end_mean` | Lowest `reward_mean` and mean `accuracy` of the end. |
| `train_vs_vllm_abs_logprob_diff_max` | Largest value of any round. |
| `round_seconds_mean` | Mean time of a round. |
| `refit_seconds_mean` | Mean time of the weight refit into vLLM, over the rounds that logged it. |
| `policy_tflops_per_gpu_mean`, `policy_step_tflops_per_gpu_mean` | Means of the two throughput numbers over the rounds that logged them. |
| `kl_per_token_first_round`, `kl_per_token_max` | With `--kl-beta`. |
| `value_abs_error_first_round`, `value_abs_error_last_round` | With `--critic`. |
| `failed_criteria`, `passed` | The pass criteria of section 4.3 the run misses, and whether it meets them all. Absent when `--rounds` is below 12, where start and end overlap. |

### 4.2 The expected curve

The reward goes through three phases. The prompts and the first rounds repeat exactly between runs of the
same command; later rounds differ from run to run, so expect the shape, not identical numbers.

| Phase | What happens |
|---|---|
| Start (the first few rounds) | The pretrained model copies exactly and writes fewer comments than the target: `fidelity_mean` near 1, the reward equal to `density_mean` and well below 1. |
| Weak phase | Comments grow toward the target and the copy slips: `accuracy` and the reward drop and fluctuate, responses are longer and rounds slower. The line credit then repairs the copy. Its length varies between runs and between models. |
| Plateau | Nearly all copies are exact with comments near the target: `accuracy` close to 1, the reward high and steady, no response cut off. Once reached, it is expected to hold when the run is continued. |

A run shorter than about 25 rounds ends inside or just after the weak phase and does not show the plateau.

### 4.3 Pass criteria

"Start" is the first 4 rounds; "end" is the last 8 rounds (32 to 39).

Every recipe is judged on the same measurements. The thresholds are arguments of the script, so a recipe
can have its own; the defaults are the values calibrated on the 131,072-token mixture-of-experts recipe.

| Check | Summary field | Threshold | Argument (default) |
|---|---|---|---|
| All rounds logged | `rounds_logged` | equal to `--rounds` | - |
| No optimizer step skipped | `skipped_updates_total` | 0 | - |
| The run really was long-context: `prompt_tokens_mean`, every round | `prompt_fill_min` | at least this share of `--prompt-tokens` | `--min-prompt-fill` (0.93) |
| Hill: mean `reward_mean` of the end minus that of the start | `reward_hill` | at least | `--min-reward-hill` (0.2) |
| Plateau keeps the copy: mean `accuracy` over the end | `accuracy_end_mean` | at least | `--min-accuracy-end` (0.8) |
| Plateau is stable: lowest `reward_mean` of the end | `reward_end_min` | at least | `--min-reward-end` (0.5) |
| Trainer and vLLM agree: `train_vs_vllm_abs_logprob_diff`, every round | `train_vs_vllm_abs_logprob_diff_max` | at most | `--max-logprob-diff` (0.1) |
| Resume was exercised: some round has `resumed_from_round` | - (named `resumed` in `failed_criteria`) | at least one job resumed | `--require-resume` (off; on in the full command) |

The script judges the run when the last round is done: the summary lists the criteria missed
(`failed_criteria`), and a miss fails the run (section 3.2). With W&B the thresholds are in the run's
config, next to the summary.

The fidelity of round 0 is not a criterion. It shows how well the pretrained model reads the function out
of the prompt at this context length, which is a property of the model; the criteria follow how training
goes from there.

### 4.4 Using the test with another recipe

The design does not depend on the model, but the constants were set on one. Before trusting a verdict on
a new recipe, look at round 0 (the smoke test of section 3.4 shows it, at a short context) and at the
curve:

| Look at | Expect | If not |
|---|---|---|
| `fidelity_mean` of round 0 | Near 1 | The pretrained model cannot retrieve the function at this context length. That is a property of the model, not a training failure; the test's premise does not hold for it. |
| `density_mean` of round 0 | Clearly below 1, so that the reward has room for the hill of section 4.3 | The model already writes about the target amount. Raise `--comment-ratio` until the start is well below the plateau. |
| `truncated_fraction` on the plateau | 0 | Responses at the target do not fit `--max-tokens`; raise it and lower `--prompt-tokens` by the same amount. |
| `train_vs_vllm_abs_logprob_diff` | A few hundredths, slowly varying | The trainer and vLLM disagree about the weights or the routing; this is the engine or rollout problem the test is meant to catch. |
| The last 8 rounds | On the plateau | If the reward is still rising or still in the weak phase, the run is too short for this model; continue it (section 3.3) before calling it a failure. The criteria apply to the last 8 rounds of whatever was run. |

## 5. Scope and limits

- The test covers full-weight training through `rl_commented_copy.py`: GRPO, and with the full command
  routing replay, a reference engine, a critic and checkpoints. LoRA is not covered.
- The constants rest on few runs of one recipe (section 4.4).
- `--prompt-tokens` plus `--max-tokens` must fit the recipe's sequence length.
- `--group-size 1` needs `--batch-baseline`.
