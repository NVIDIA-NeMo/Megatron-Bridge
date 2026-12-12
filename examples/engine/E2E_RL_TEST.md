# Long-context RL end-to-end test ("commented copy")

An end-to-end test of reinforcement learning on `megatron.bridge.engine.TrainingEngine`, for any recipe
that the RL examples of this folder can run. It is a GRPO loop (Group Relative Policy Optimization) in
which every training sequence fills the recipe's context, a round generates only a few hundred tokens per
sequence, and the reward climbs and then holds a plateau. This document explains how the test is designed
and why, how to run it, and how to read the result.

The test is the example `grpo_commented_copy.py` with a fixed set of arguments. The recipe, the checkpoint
and the launch are those of every example in this folder (`README.md`); the test adds nothing to them. It
reads no dataset and needs no external environment or reward service: prompts are generated and responses
are graded by code in this folder.

The test's constants (comment target, number of rounds, thresholds) were calibrated on one recipe, a
mixture-of-experts model at a 131,072-token context. Section 4.4 says what to check when the test is used
with another recipe.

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

- **The functions are synthetic** (`commented_copy.py`, `_function_source`): three parameters, 4 to 8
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

Two measurements are taken from a response (`commented_copy.py`, `grade`):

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
(`grpo_commented_copy.py`, `token_advantages`; the lines are classified by `commented_copy.line_credits`):

| Token belongs to | Advantage | Why |
|---|---|---|
| A code line that is not the copy (changed, added, or written where a line was left out) | `-C` | Penalizes the wrong line itself. |
| A code line copied in its place | `+C x density of the response` | Repairs the copy; scaled so that a response without comments earns nothing. |
| Anything else (comments, blank lines, the code fence) | The response's advantage, computed from its density alone | Trains the amount of comments, without a wrong line pulling down the comments around it. |

```python
on_copied = {"zero": 0.0, "response": sample.advantage,
             "density": credit * sample.extras["density"], "credit": credit}[copied]   # --copied-lines
values = [-credit if c < 0 else on_copied if c > 0 else sample.advantage for c in credits]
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

One round (`grpo_commented_copy.py`, `main` and `rollout_round`):

```
 1. commented_copy.build_prompt     --prompts-per-round prompts, each --prompt-tokens long
 2. vllm_rollout.VllmRollout        policy weights refreshed into vLLM, policy offloaded to host memory,
                                    1 response per prompt, the prompts shared out over the vLLM replicas
                                    (one replica per rank), plus the held-out set on evaluation rounds
 3. commented_copy.score            reward, fidelity, density per response
 4. density_advantages              (density - batch mean) / batch std, over the round's responses
 5. token_advantages                per-token advantages (section 2.3)
 6. grpo_vllm.train_round           TrainingEngine: record old logprobs, then --steps-per-round optimizer
                                    steps of --calls-per-step accumulation calls each, PPO-clip with
                                    truncated importance sampling
 7. one "[grpo] {...}" JSON line    to the log of rank 0, and to W&B when a project is given
```

- **One response per prompt (`--group-size 1 --batch-baseline`).** GRPO scores a response against the
  other responses to the same prompt, which needs at least two per prompt. Here every prompt is the same
  task at the same length, so the round's whole batch is a fair baseline. A round is then as many
  sequences as prompts, which keeps rounds short.
- **16 prompts per round, 2 optimizer steps per round, learning rate 1e-6.** The 16 sequences are split
  into 2 steps of 2 accumulation calls, 4 sequences per call (the script's defaults for the update).
- Steps 2 and 6 reuse `vllm_rollout.py` and `grpo_vllm.py` unchanged; `README.md` in this folder describes
  them and how the engine and vLLM take turns on the GPUs.

### 2.5 Files

| File | Role |
|---|---|
| `examples/engine/commented_copy.py` | The task: prompt generator, reward, line credits. Standard library only. |
| `examples/engine/grpo_commented_copy.py` | The training script: arguments, the round above, statistics, save and resume. |
| `examples/engine/grpo_vllm.py`, `vllm_rollout.py`, `dapo_math.py` | Shared GRPO loop pieces, vLLM rollout, sample-to-`Datum` assembly. |

## 3. How to run

### 3.1 What is needed

Nothing beyond what `grpo_vllm.py` needs for the same recipe (`README.md`, top section):

- **A recipe and its checkpoint.** Either `--recipe <name> --recipe-kwargs <json>` or
  `--model <hf dir or id> --seq-length <tokens>`, plus `--checkpoint <megatron checkpoint>`. The recipe's
  `hf_path` provides the tokenizer, the chat template and the weights vLLM serves.
- **The recipe's world size:** one process per GPU, a multiple of the recipe's minimum GPU count.
- **vLLM in the same Python environment,** with the environment variables that `README.md` lists.
- **Reasoning off.** The script passes `enable_thinking` to the chat template, off unless `--thinking` is
  given. For a model that reasons anyway, the grader ignores everything up to `</think>`, but the
  reasoning costs generation time and counts against `--max-tokens`.

The script trains the full weights with the policy's own routing; LoRA and routing replay are not exposed.

### 3.2 The test command

`...` stands for the launch line and the engine arguments of `README.md`:

```bash
... grpo_commented_copy.py \
    --rounds 40 --prompts-per-round 16 --group-size 1 --batch-baseline \
    --prompt-tokens <prompt budget> --max-tokens 2048 --lr 1e-6 \
    --line-credit 2 --copied-lines density \
    --eval-every 20 --eval-prompts 16 --eval-samples 2 \
    --wandb-project <project> --wandb-entity <entity> --wandb-name <run>
```

| Argument | Value | Why |
|---|---|---|
| `--prompt-tokens` | The recipe's sequence length minus `--max-tokens`, rounded down to a convenient number (128,000 for a 131,072-token recipe) | Fills the context. The script refuses a budget that does not fit with `--max-tokens`. |
| `--max-tokens` | 2048 | Response cap; a response at the comment target is a few hundred tokens. |
| `--rounds` | 40 | Long enough to pass the weak phase and show the plateau (section 4.2). |
| `--prompts-per-round`, `--group-size`, `--batch-baseline` | 16, 1, set | Section 2.4. The 16 is not tied to the number of GPUs. |
| `--line-credit`, `--copied-lines` | 2, `density` | Section 2.3. |
| `--comment-ratio` | 5 (the default, not passed) | Section 2.2. |
| `--eval-every`, `--eval-prompts`, `--eval-samples` | 20, 16, 2 | 32 held-out responses at rounds 0 and 20; informative, not judged. |

- **W&B is optional.** With `WANDB_API_KEY` set and the `--wandb-*` arguments, every round is logged to
  the run; without them the round lines are still in the log of rank 0.
- **Success of the run itself:** the output ends with `GRPO COMMENTED COPY EXAMPLE PASSED`.
- **To read what the policy writes,** add `--responses-dir <dir>`: every round's responses are written to
  `round-NNNN.jsonl`, one line per response with its text, the requested function and its scores.

### 3.3 Splitting the run across jobs

If one job cannot hold 40 rounds, add `--save-dir <dir> --wall-seconds <seconds>`, with the seconds 10 to
15 minutes below the job's limit. The script then saves and exits before the limit. Submit the same
command again with `--resume-from <dir>` added: it continues at the next round and appends to the same
W&B run. Every job pays the startup (model load, vLLM) again, and a saved state holds the full training
state of the model, so plan the storage.

### 3.4 Smoke test

The same command with `--prompt-tokens 16000 --rounds 2` exercises the whole path (model load, vLLM,
rollout, update, logging) with short prompts; its time is nearly all startup.

## 4. Reading the result

### 4.1 The round line

Rank 0 prints one line per round, `[grpo] {...}`. The fields this test uses:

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
| `rollout_seconds`, `train_seconds`, `round_seconds` | Timings. |

### 4.2 The expected curve

The reward goes through three phases. The prompts and the first rounds repeat exactly between runs of the
same command; later rounds differ from run to run, so expect the shape, not identical numbers.

| Phase | What happens |
|---|---|
| Start (the first few rounds) | The pretrained model copies exactly and writes fewer comments than the target: `fidelity_mean` near 1, the reward equal to `density_mean` and well below 1. |
| Weak phase | Comments grow toward the target and the copy slips: `accuracy` and the reward drop and fluctuate, responses are longer and rounds slower. The line credit then repairs the copy. Its length varies between runs; it ended between round 10 and round 24. |
| Plateau | Nearly all copies are exact with comments near the target: `accuracy` close to 1, the reward high and steady, no response cut off. Once reached, it held for as long as runs were continued (about 100 rounds). |

A run shorter than about 25 rounds ends inside or just after the weak phase and does not show the plateau.

### 4.3 Pass criteria

"Start" is the first 4 rounds; "end" is the last 8 rounds (32 to 39).

| Check | Threshold |
|---|---|
| All rounds logged; `skipped_updates` is 0 in every round | required |
| `prompt_tokens_mean`, every round (the run really was long-context) | at least 93% of `--prompt-tokens` |
| `fidelity_mean` of round 0 (the pretrained model reads the function out of the prompt) | at least 0.9 |
| Hill: mean `reward_mean` of the end minus mean `reward_mean` of the start | at least 0.2 |
| Plateau keeps the copy: mean `accuracy` over the end | at least 0.8 |
| Plateau is stable: lowest `reward_mean` of the end | at least 0.5 |
| `train_vs_vllm_abs_logprob_diff`, every round | at most 0.1 |

### 4.4 Using the test with another recipe

The design does not depend on the model, but the constants were set on one. Before trusting a verdict on
a new recipe, look at round 0 (the smoke test of section 3.4 shows it, at a short context) and at the
curve:

| Look at | Expect | If not |
|---|---|---|
| `fidelity_mean` of round 0 | Near 1 | The pretrained model cannot retrieve the function at this context length. That is a property of the model, not a training failure; the test's premise does not hold for it. |
| `density_mean` of round 0 | Clearly below 1; a start of about 0.4 gave a clear hill | The model already writes about the target amount. Raise `--comment-ratio`; a start near 0.6 gave no clear hill. |
| `truncated_fraction` on the plateau | 0 | Responses at the target do not fit `--max-tokens`; raise it and lower `--prompt-tokens` by the same amount. |
| `train_vs_vllm_abs_logprob_diff` | A few hundredths, slowly varying | The trainer and vLLM disagree about the weights or the routing; this is the engine or rollout problem the test is meant to catch. |
| The last 8 rounds | On the plateau | If the reward is still rising or still in the weak phase, the run is too short for this model; continue it (section 3.3) before calling it a failure. The criteria apply to the last 8 rounds of whatever was run. |

## 5. Scope and limits

- The test covers full-weight GRPO through `grpo_commented_copy.py`. LoRA, routing replay and the PPO
  example with a critic are not covered.
- The constants rest on few runs of one recipe (section 4.4).
- `--prompt-tokens` plus `--max-tokens` must fit the recipe's sequence length.
- `--group-size 1` needs `--batch-baseline`.
