# TrainingEngine test suite design

## Motivation and overview

Users should be able to take a recipe from the TrainingEngine library and run it in their own RL loop with minimal Megatron-specific changes. A production-ready recipe should produce correct updates, work with its declared rollout backend, and demonstrate learning and efficiency on the hardware and precision it advertises.

To make sure our recipes are of good quality, we designed a test suite that contains unit, functional, recipe and E2E tests, **Every recipe must pass the entire test suite before it enters the library.** Qualification covers the model, hardware, parallel layout, precision, context length, and features exercised by those runs.

The diagram shows the proposed CI schedule for the existing tests. Per-PR checks give fast feedback. Nightly jobs exercise full models.

![TrainingEngine test design. Per-PR CI runs unit and functional tests. Nightly CI runs recipe tests and end-to-end RL. Both nightly suites are required for recipe admission.](RL_test_design.png)

## Per-PR CI

Every pull request runs CPU unit tests and a single-node functional suite. This keeps the GPU budget fixed as the recipe library grows, even when a PR changes several recipes.

### Unit test suite

- Build and validate every exported recipe from a small model configuration without loading weights. Check overrides and reject unsupported combinations.
- Check input shapes, masks, packing, loss calculations, and gradient normalization.
- Check engine state transitions, checkpoint and export bookkeeping, and the rules for moving between CPU and GPU.

The unit tests live in `tests/unit_tests/engine/`. In `test_recipes.py`, `test_every_exported_recipe_builds_and_passes_the_engine_validation` checks every exported recipe.

**How to run**

```bash
python -m pytest tests/unit_tests/engine
```

- **Needs:** an environment with Megatron-Bridge and Megatron-Core importable. No GPU, no weights, no data. About a minute.
- **Pass:** pytest reports no failure.
- **Known dependency:** `test_refit.py` imports the reshard planner of Megatron-Core (`megatron.core.resharding.build_tensor_reshard_specs`). On a Megatron-Core without it, its two tests fail with an `ImportError`; that is the environment, not a regression.

### Functional test suite

Run a reduced Qwen3.5 model on **one node with four GPUs**. All layouts start from the same randomly initialized weights and use seeded synthetic batches. Compare the base layout with pipeline parallelism (PP2), virtual pipeline stages (VPP2), and tensor parallelism with sequence parallelism (TP2 + SP).

- Compare token scores, accumulated gradients, and parameter updates across layouts. Check that padding preserves scores and that scoring leaves accumulated gradients intact.
- Compare uninterrupted training with checkpoint resume, streamed weights with on-disk export, and updates with and without CPU offload.
- Exercise policy and value losses, losses on raw logits, router replay, multi-token prediction (MTP), LoRA, MXFP8, and overlapped parameter gathering on selected layouts.

The functional tests live in `tests/functional_tests/test_groups/engine/functional/`. The reduced model is defined in `reduced.py`, and `conftest.py` sets up the parallel layouts and shared checkpoint.

**How to run**

One pytest run per layout, each with one process per GPU on the 4 GPUs. Every process runs the same pytest session, and every test is collective over the 4 processes.

```bash
for layout in base pp2 vpp2 tp2; do
    python -m torch.distributed.run --nproc_per_node=4 -m pytest \
        tests/functional_tests/test_groups/engine/functional \
        --engine-layout=$layout --engine-work-dir=<dir>
done
```

- **Needs:** one node with 4 GPUs. No weights and no dataset: the reduced model is built from the config in `reduced.py`.
- **Run `base` first, and give every layout the same `--engine-work-dir`.** The `base` run writes the shared checkpoint and the scores and updates the other layouts compare with. The directory must be visible to all 4 processes.
- **Layouts are separate runs** because all engines in one process must share the parallel sizes. Each test names the layouts it runs on (`@pytest.mark.layouts`); the others are deselected in that run.
- **Pass:** every layout's run reports no failure. A single test or file can be selected with the usual pytest arguments, after a `base` run exists in the work directory.

## E2E testing with a counterintuitive RL workload

A useful RL test needs three properties that are hard to get from a conventional benchmark. It must exercise **128K or longer contexts** for the first release, produce a **measurable rise in reward**, and keep **rollout time bounded**. A strong starting model can already solve familiar tasks, while a task that requires long answers spends most of its time decoding.

To resolve these bottlenecks, we designed a dedicated and counter-intuitive RL test for our E2E test: Copy-Comment. The Copy-Comment task puts the length in the prompt and the learning signal in an unusual preference. The starting model must be able to find and copy a function. Training teaches it to add far more commentary than it would normally write while keeping the code intact.

### Copy-Comment task

The test generates a long prompt of Python functions with randomized names and constants. It places the target function at a random depth and asks the model to copy it and add explanatory comments. The prompt leaves the desired amount of commentary unspecified. A seeded generator supplies fresh training prompts and a separate held-out set. The verifier runs locally without an external dataset or judge model.

**The verifier rewards only an exact copy.** It removes comments and docstrings, normalizes the Python code, and compares it with the requested function. Invalid or changed code earns zero. For an exact copy, the reward depends on the ratio of comment characters to target-code characters.

| If the target contains 100 code characters | Reward |
|---|---|
| Exact copy with 250 comment characters | 0.5 |
| Exact copy with 500–600 comment characters | 1.0 |
| Exact copy with 1,000 or more comment characters | 0 |
| Changed code, regardless of comment length | 0 |

The upper bound discourages endless comments. During training, the loss also assigns credit line by line. It penalizes changed code lines and rewards correctly copied lines in proportion to the comment score. This helps the model recover copying accuracy as its responses grow. The reported reward still requires the entire function to match.

Each round refreshes vLLM with the current policy, generates responses, grades them, and runs TrainingEngine scoring, gradient accumulation, and optimizer updates. The next round uses the updated weights. The reference GRPO configuration samples one response per prompt and uses the batch as the baseline. The full run adds router replay, a frozen reference, a critic, and checkpoint resume where supported.

The prompt generator, reward, and line-level credit rules are defined in `examples/engine/env/commented_copy.py`. The training loop lives in `examples/engine/rl_commented_copy.py`. See `examples/engine/E2E_RL_TEST.md` for launch options and pass criteria.

## Nightly CI

Run both suites on the baseline recipe every night. Schedule the remaining recipes in **round-robin order** within the available GPU and time budget, using each recipe’s declared GPU count and expected runtime.

New and changed recipes go first, followed by the least recently run. A recipe that never starts keeps its last-run date and its priority. Flag failures immediately and keep failed recipes in the normal rotation.

### Recipe tests

Run one job per recipe with its published settings, real checkpoint, and packed data. Reuse the loaded policy across checks.

- Construct trainable and frozen engines and compare their weights and scores.
- Verify sample order, token alignment, and scoring under input reordering. Distinguish restoring the caller’s order from numerical changes caused by repacking.
- Compare gradients from one backward call with four calls over the same logical update. Confirm that an optimizer step changes the master weights.
- Check that CPU/GPU transfers preserve weights, optimizer state, and accumulated gradients, or that unsupported transfers fail before moving state.

The recipe tests live in `tests/functional_tests/test_groups/engine/recipe/`. The suite’s `conftest.py` supplies the engines and packed batches.

**How to run**

One pytest run per recipe, with one process per GPU of the recipe (16 for the current recipes).

```bash
<launcher, one process per GPU of the recipe> python -m pytest \
    tests/functional_tests/test_groups/engine/recipe \
    --engine-recipe=<recipe function name> --engine-recipe-assets=<assets.json>
```

- **Recipe name:** a recipe function exported by `megatron.bridge.engine.recipes`. The tests are generated for every exported recipe, so a new recipe is covered once it is exported; the tests of the recipes not selected are skipped.
- **Assets file:** what the recipe needs on the cluster, one entry per recipe:

  ```json
  {"<recipe function name>": {"recipe_kwargs": {"hf_path": "<HF directory or ID>"},
                              "checkpoint": "<Megatron checkpoint>",
                              "data": "<offline-packed parquet: input_ids, loss_mask, seq_start_id>"}}
  ```

  `recipe_kwargs` are the arguments of the recipe function, so a sequence length other than the recipe's default goes there.
- **Pass:** the run reports no failure.

### E2E RL test

Run Copy-Comment with the candidate recipe, with vLLM as the rollout backend on the same GPUs. The reference run uses **40 rounds, 16 prompts per round, and two policy updates per round**. Reserve up to 2,048 tokens for each response and fill the remaining context with the prompt. Record actual sequence lengths. When the run spans jobs, resume from the saved round and evaluate the combined history.

**Judge learning over the whole curve.** Reward may dip while the model learns to add comments without changing the code. Compare the first four rounds with the last eight to check both improvement and stability. Every recipe is judged on the same signals. The thresholds are arguments of the script, so each recipe can have its own; the defaults below were calibrated on the Qwen3.5 128K recipe. Establish suitable thresholds for each new recipe and context length before using them for admission.

| Signal | Reference acceptance criteria |
|---|---|
| Run completeness | All rounds logged and zero skipped optimizer updates. |
| Long context | Mean prompt length reaches at least 93% of the prompt budget in every round. |
| Reward improvement | Mean reward over the last eight rounds exceeds the first four rounds’ mean by at least 0.20. |
| Stable plateau | In the last eight rounds, mean accuracy is at least 80% and every round’s mean reward is at least 0.50. Accuracy counts responses with positive reward. |
| Trainer–rollout consistency | In each round, the mean absolute difference between trainer and vLLM logprobs on the same sampled response tokens is at most 0.10. |

Copy fidelity in round 0 is reported but is not a criterion: it shows how well the starting model retrieves the function at this context length, which is a property of the model.

The script judges the run against these criteria when the last round is done, lists the ones it misses in the summary, and exits with a non-zero status on a miss. Review the round logs and final summary alongside held-out accuracy, gradient norms, truncation rate, policy TFLOP/s per GPU, weight refit time, round time, and peak GPU memory. Compare performance with an accepted run on the same hardware and workload. The optional KL penalty compares the policy with a frozen reference. Measuring trainer–rollout KL at the same weight version is planned separately.

Record the configuration, source revisions, results, and admission decision together for future comparisons.

**How to run:** see `examples/engine/E2E_RL_TEST.md`: section 3 has the commands, what they need and how to split a run across jobs, and section 4.3 the pass criteria and the arguments that set them.
