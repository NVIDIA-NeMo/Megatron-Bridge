# Unified Megatron-LM

## Overview

We present our motivation, proposal, and timeline to unify Megatron-LM and Megatron-Bridge into a single repository.

## Background

We have two repositories under the “Megatron” name: Megatron-LM and Megatron-Bridge.

**Megatron-LM** has two primary components:

* training: training loops, utils, and configs for launching distributed training at scale
* core: composable library with GPU-optimized building blocks for custom training frameworks

```{figure} images/unified-megatron/nemotron-pretraining.png
:alt: Nemotron pretraining uses megatron.training and megatron.core within Megatron-LM.
:align: center
:width: 70%

Nemotron Pretraining Example
```

**Megatron-Bridge** also has two primary components:

* training: training loops, utils, and configs for launching distributed training at scale
  * Distinct from Megatron-LM’s training
* bridge: bidirectional HuggingFace/Megatron conversion, recipes for all leading open-source models

Megatron-Bridge leverages its own components as well as Megatron-LM’s training and core components to enable pretraining, SFT, and PEFT of open-source models.

## Motivation

```{image} images/unified-megatron/training-duplication.png
:alt: Megatron-Bridge and Megatron-LM have separate training components, with redundant model entry points and conversion paths.
:align: center
:width: 100%
```

### Duplication

Even though both `megatron.bridge.training` (~28,000 lines of code) and `megatron.training` (~24,000 lines of code) leverage `megatron.core`, they each have their own training loops, dataloaders, and checkpoints. This has led to API and feature drift, redundant efforts, and inconsistent behaviors.

```{figure} images/unified-megatron/training-loop-drift.png
:alt: Merged PRs touching megatron.training and megatron.bridge.training from September 2025 through August 2026; August is partial through August 21.
:align: center
:width: 100%

Both training loops continue to drift apart
```

### CI Testing

Multiple entry points have created unnecessary strain on CI. We have many similar tests and a similar release process wasting valuable compute and engineering hours.

### User Challenges

* Challenging to **debug across two repositories**.
* Confusing to **contribute to two different repositories** when wanting to add an optimization (optimization goes into Megatron-LM, but the recipe needs to be updated in Megatron-Bridge).
* Struggling to **update to Megatron-Core top-of-tree at SOL** because of added Megatron-Bridge dependency.
* Difficult to **manage configuration and FSDP fixes** because of inconsistencies between Megatron-LM and Megatron Bridge.
* Frustrating that **MCore and Megatron Bridge use different configuration formats**
* Difficult to **maintain and debug training across Megatron Bridge and Megatron-LM**: Bridge recipe arguments stopped propagating after NeMo container updates, and diagnosis crossed into Megatron-LM.
* Difficult to **debug checkpointing across Megatron Bridge** and its embedded Megatron-LM dependency, including patching Megatron-LM’s distributed optimizer inside the Bridge container and encountering different configuration defaults between environments.

```{figure} images/unified-megatron/rl-library-dependencies.png
:alt: NeMo-RL, VeRL, Miles, and SkyRL use conversion, training, and core components across the two repositories.
:align: center
:width: 100%

RL libraries take components from both Megatron-Bridge and Megatron-LM
```

## Proposal

There are two components to our proposal:

1. Consolidate Megatron-Bridge’s `training` into Megatron-LM’s `training` providing a single training loop, configs, dataloader, and checkpoints for all Megatron users.
2. Copy the rest of Megatron-Bridge into Megatron-LM.

```{figure} images/unified-megatron/unified-architecture.png
:alt: Proposed Megatron-LM repository containing megatron.bridge, megatron.training, and megatron.core, with pretraining and RL entry points.
:align: center
:width: 100%

Final design of a unified Megatron-LM
```

Existing users, such as [verl](https://github.com/verl-project/verl/blob/1252cc71aa5bd82e5604322064d69bfe6454c660/verl/models/mcore/bridge.py#L17), already use the megatron namespace when using Megatron-Bridge (i.e. they use `import megatron.bridge`). This usage pattern will not change post-migration. Users will also continue to use the existing [megatron-bridge pip package](https://pypi.org/project/megatron-bridge/0.3.1/).

## Timeline

The [consolidation timeline announcement](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/6888) covers the contributor transition and NeMo container releases.

### December 1–21, 2026: maintenance mode and archive

* Megatron-Bridge is now in maintenance mode. Only critical bug fixes are accepted; contribute new models and features to [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM).
* On **December 21, 2026**, this repository will become a public archive. The code will remain available for reference.
* Move open feature PRs to Megatron-LM and link the original PR to preserve the review context. Ask migration questions in [the announcement issue](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/6888) before the archive, or open an issue in [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/issues).

### December 2026 (Megatron-Core 0.21.0 release)

* Training loop will be fully unified in Megatron-LM’s `megatron/training`.
* **NeMo 26.12** (`nvcr.io/nvidia/nemo:26.12`), planned for mid-December 2026, will include **Megatron-Bridge v0.8**, the last standalone release, alongside **Megatron Core 0.21**.
* We aim to move all existing models to Megatron-LM by the end of 2026. This is the model migration target; the first unified NeMo container follows in February.

### February 2027 (Megatron-Core 0.22.0 release)

* Megatron-Bridge will be fully migrated to Megatron-LM, with most files under `megatron/bridge`.
* **NeMo 27.02** (`nvcr.io/nvidia/nemo:27.02`), planned for mid-February 2027, will be the first container with Megatron-Bridge and Megatron Core released together from Megatron-LM.

PR Tracker: [https://github.com/NVIDIA/Megatron-LM/issues/9363](https://github.com/NVIDIA/Megatron-LM/issues/9363)

## User Impact

### For Contributors

* **Submit new work to Megatron-LM.** The `megatron/bridge/models` infrastructure has migrated, and model and checkpoint-conversion PRs can be submitted there now. See merged [PR #9608](https://github.com/NVIDIA/Megatron-LM/pull/9608), which added Llama, GPT-OSS, and DeepSeek-V3 conversion.
* **Check your model's status before porting code.** Review [Megatron-LM's Bridge examples and supported models](https://github.com/NVIDIA/Megatron-LM/blob/main/examples/bridge/README.md) and open PRs to avoid duplicating work. Not every model family has migrated yet.
* **Use a clean environment for Megatron-LM development.** Follow Megatron-LM's Bridge setup instructions; do not install standalone `megatron-bridge` alongside it, because both provide `megatron.bridge`.
* **Keep tests focused and meaningful.** Test the intended end-state behavior, not temporary migration steps or implementation details. Reuse existing coverage and avoid redundant tests. For conversion changes, focus on checkpoint correctness and model outputs.
* **Move existing feature PRs.** Adapt the change to Megatron-LM's current code, link both PRs, and carry over unresolved review feedback. Post migration questions in [#6888](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/6888) before the archive, or open an issue in [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/issues).

#### megatron.bridge.training

**Continue using Megatron Bridge for training for now.** Megatron-Bridge v0.8, the last standalone release, will ship in NeMo 26.12. The training loop is being consolidated into Megatron-LM, but the required recipes, data pipelines, and PEFT workflows are not all available there yet. Follow [the migration tracker](https://github.com/NVIDIA/Megatron-LM/issues/9363) and move your workload once its training support is available. Before switching, verify a short training run and checkpoint save/resume.

#### Checkpoints

The two checkpoint formats are being unified into a Bridge-like format. The unified format is intended to support existing checkpoints; checkpoints written in the new format will not work with older code. Keep your original checkpoint and record the code version that created it. Test loading and resuming with the new code, and write migrated runs to a separate checkpoint directory. Hugging Face import/export transfers model weights, not optimizer state or training progress; it does not replace a training-resume check.

### Bridge Containers

The Bridge container will continue to be published and used in the same manner.

### PyPi

The Bridge pip package will be combined with Megatron LM. Users will be able to run `pip install megatron-lm` to install Megatron Core, Bridge and Training packages.

### Issues and Pull Requests

This repository accepts only critical bug-fix PRs during maintenance mode and will be archived on **December 21, 2026**. Ask questions in [#6888](https://github.com/NVIDIA-NeMo/Megatron-Bridge/issues/6888) before the archive, or open an issue in [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/issues). After the archive, file all new questions and bug reports in Megatron-LM, including reports about standalone Bridge training or recipes. Include your Bridge/container version and link any related issue or PR.
