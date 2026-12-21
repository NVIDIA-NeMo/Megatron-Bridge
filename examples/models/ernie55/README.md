## Introduction

**ERNIE 5.5 Flash** is an efficiency-focused model in the ERNIE 5.5 family: a sparse Mixture-of-Experts (MoE) language model with **280B total parameters and 14B actived parameters per token**, pre-trained from scratch on **33.5T tokens** with a training context of up to **128K**; fine-tuning and inference support a **1M-token** context. Different domains, reasoning tasks and agentic applications call for different data, training objectives and behavioral policies; by releasing the weights at the end of pre-training, we let developers build on the model's general capabilities and choose for themselves where to take it next. Because further training and agentic use keep adding to compute and memory cost, we made efficiency a key design goal from the start, revisiting each component, from attention and residual connections to the MoE layers and the output head, and treating activated compute, KV cache and long-context cost as part of one overall design. The same long-term view shaped the data and the training system: pre-training data emphasizes capabilities that are hard to build in afterwards, such as repository-scale code and long-context understanding, and the training system was co-designed with the architecture so that its efficiency choices also train efficiently at scale.

**ERNIE-5.5-Flash-Base** is the checkpoint at the end of pre-training, before any mid- or post-training, and can serve as a common starting point for domain adaptation, instruction tuning and reinforcement-learning research. Under a unified evaluation pipeline it delivers strong results across knowledge, reasoning, math, code, multilingual and long-context benchmarks.

This directory provides a recipe and instructions for supervised fine-tuning (SFT) of an ERNIE 5.5 Hugging Face
checkpoint with Megatron Bridge, covering data preparation, training, and export to Hugging Face format. The
recipe runs on 16 nodes with four GB300 GPUs per node.
A second recipe runs the same fine-tuning on 16 nodes with four GB200 GPUs per node.
A recipe for H100 runs on 16 nodes with eight GPUs per node.

## Requirements

* **Megatron-Core**: Use Megatron-Core from the `dev` branch at commit `f78809f6d` or later. Prepend the
  Megatron-Core checkout and this repository's `src` directory to `PYTHONPATH`, in that order, to ensure that the
  checkout takes precedence over any installed `megatron-core` package.

  ```bash
  export PYTHONPATH=/path/to/Megatron-LM:/path/to/Megatron-Bridge/src:${PYTHONPATH}
  ```

* **A Hugging Face ERNIE 5.5 checkpoint**: a directory with `config.json`, the safetensors shards and the tokenizer
  files (`tokenizer.json`, `tokenizer_config.json`). The examples below call it `$ERNIE55_HF_PATH`:

  ```bash
  export ERNIE55_HF_PATH=/path/to/ernie55_hf
  ```

  The recipe builds the model from its `config.json` and starts from its weights.
* **GPUs**: the full model trains on 16 nodes of 4 GB300 GPUs (see [Hardware](#hardware)).
  On 16 nodes of 4 GB200 GPUs, use the GB200 recipe (see [GB200](#gb200-the-full-model-on-16-nodes)).
  On H100 it trains on 16 nodes of 8 GPUs (see [H100](#h100-the-full-model-on-16-nodes)).

The ERNIE 5.5 `AutoBridge` builder uses NCCL EP (`flex` with `ncclep`) for distributed expert dispatch.
It uses fused all-to-all when the expert-parallel and expert-tensor-parallel groups both have size one.
The SFT recipes explicitly select unfused all-to-all to match the reference training settings.

For NCCL EP, use the same dense input shape on all participating ranks. For variable-length packed
THD inputs, set a common per-rank token bound with `max_seqlen_per_dp_cp_rank` or a packed sequence
length with `max_seq_length_per_sample`. For unequal dense shapes, select `moe_token_dispatcher_type="alltoall"`.

## Recipe

The recipe is in `megatron.bridge.recipes.ernie.ernie55` and trains with the ERNIE 5.5 forward step
(`--step_func ernie55_step`).
The GB200 recipe is in `megatron.bridge.recipes.ernie.gb200.ernie55` and trains with the same step.
The H100 recipe is in `megatron.bridge.recipes.ernie.h100.ernie55`.

|Recipe|GPUs|Parallelism|Row length|Global batch|Use it for|
|:---|:---|:---|:---|:---|:---|
|`ernie55_sft_64gpu_gb200_bf16_config`|16 x 4|TP1 PP1 CP8 EP64|16384|32|Fine-tuning the full model on GB200 from `$ERNIE55_HF_PATH`|
|`ernie55_sft_64gpu_gb300_bf16_config`|16 x 4|TP1 PP1 CP64 EP64|262144|2|Fine-tuning the full model from `$ERNIE55_HF_PATH`|
|`ernie55_sft_128gpu_h100_bf16_config`|16 x 8|TP1 PP8 CP1 EP16|4096|32|Fine-tuning the full model on H100 from `$ERNIE55_HF_PATH`|

* The `sft` recipe needs `$ERNIE55_HF_PATH` (or the recipe's `hf_path` argument). Without either, it builds a
  placeholder config with no weights, and fine-tuning stops with an error when it starts (`slurm_train.sh` checks
  for the path up front). `run_recipe.py` runs it in Bridge's `finetune` loop, which it infers from the `_sft_` in
  its name.

## Fine-tune a Hugging Face checkpoint

### 1. Prepare the data

`dataset.path` is a JSONL file with one sample per line, in any of three formats (they may be mixed).
`dataset.valid_path` and `dataset.test_path` name separate files for the validation and test splits, in the same
formats; without them the splits read `dataset.path` — the same rows, packed the same way — so a validation loss then
measures the fit to the training rows rather than generalization.

```json
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "...", "reasoning_content": "..."}], "tools": [...]}
{"input": "What is SFT?", "output": "Supervised fine-tuning."}
{"input_ids": [7, 1023, 8], "labels": [-100, -100, 8]}
```

* **Chat rows** (`messages`, with an optional tool list) and **prompt/completion rows** (`input`/`output`) are text:
  they need a tokenizer, `dataset.hf_tokenizer=$ERNIE55_HF_PATH`. The dataset renders ERNIE 5.5's SFT chat template
  (`ernie55_chat_template.jinja`) and supervises the assistant turns only. The template uses the released
  tokenizer's special tags (`<|ernie:im_start|>`, `<|ernie:im_end|>`, `<ernie:think>`, ...); reasoning written inline
  in a message's content must use `<ernie:think>`/`</ernie:think>` too. Add `"loss": false` to a history assistant
  message to leave it out. Template variables go in `dataset.chat_template_kwargs`, for example
  `'dataset.chat_template_kwargs={enable_thinking: false}'`.
* **Pre-tokenized rows** carry `input_ids` and `labels` in the Hugging Face convention: equal to `input_ids` where
  supervised, `-100` elsewhere. Bridge shifts them; set `dataset.labels_are_shifted=true` if yours are already
  aligned with their inputs. They need no tokenizer.

Text rows are encoded on every rank when training starts. For a large corpus, encode once with
`convert_sft_jsonl.py`, which uses the same template, and train on its output:

```bash
python examples/models/ernie55/convert_sft_jsonl.py \
    --input /path/to/sft.jsonl --output /path/to/train.jsonl \
    --tokenizer $ERNIE55_HF_PATH
```

A directory `--input` converts every `*.jsonl` directly inside it into the `--output` directory. The options
`--prompt-column`, `--completion-column`, `--enable-thinking`, `--preserve-thinking`, `--loss` and `--chat-template`
match the dataset settings.

The recipe makes each sample its own row and splits samples longer than 262144 tokens. A sample with a token id at
or above the model's `vocab_size` raises a `ValueError` when training first reads it, not when the dataset is built.
The GB200 recipe packs samples into 16384-token rows instead, and splits samples longer than a row.
The H100 recipe packs several samples into a row of at most 4096 tokens and splits longer samples.

### 2. Train

#### Multi-node: the full model on 16 nodes

[slurm_train.sh](slurm_train.sh) runs one task per GPU in a Pyxis/enroot container. By default it fine-tunes
`$ERNIE55_HF_PATH` with `ernie55_sft_64gpu_gb300_bf16_config`. The paths must be visible inside the container
(`CONTAINER_MOUNTS`), and the job needs a QoS that admits 16 nodes:

```bash
ERNIE55_HF_PATH=/path/to/ernie55_hf DATA_PATH=/path/to/train.jsonl \
CONTAINER_IMAGE=/path/to/image.sqsh MEGATRON_LM_PATH=/path/to/Megatron-LM \
MEGATRON_BRIDGE_PATH=/path/to/Megatron-Bridge WORKSPACE=/path/to/workspace CONTAINER_MOUNTS=/path:/path \
    sbatch --account=<account> --partition=<partition> --qos=<qos> \
    examples/models/ernie55/slurm_train.sh
```

* Text rows are tokenized with the checkpoint's tokenizer (`HF_TOKENIZER`, default `$ERNIE55_HF_PATH`).
* The script saves to and resumes from `$CHECKPOINT_DIR` (default `$WORKSPACE/checkpoints/<recipe without _config>`,
  e.g. `$WORKSPACE/checkpoints/ernie55_sft_64gpu_gb300_bf16`): the first submission starts from the Hugging Face
  weights, and a resubmission continues from the last saved step. Use a new `CHECKPOINT_DIR` for a fresh run.
* `TRAIN_ITERS` overrides the number of steps (default 2065, with 103 warmup steps). The cosine schedule still
  decays over 2065 steps; to change that too, also pass `scheduler.lr_decay_iters=<N>`.
* Pipeline parallelism (`model.pipeline_model_parallel_size=<N>`): `Ernie55ModelConfig` splits the layer pattern at
  ERNIE-layer boundaries and enables `variable_seq_lengths`, because the SFT rows have data-dependent lengths and the
  stages must exchange tensor shapes before each transfer (this rules out the `allgather` MoE token dispatcher; the
  default is `alltoall`); the hyper-connections also require `model.pipeline_dtype=torch.float32` (the stages
  exchange the fp32 residual streams).

Without SLURM, start the same command on every node with `torch.distributed.run`:

```bash
python -m torch.distributed.run --nnodes 16 --nproc_per_node 4 --node_rank <0..15> \
    --master_addr <first node> --master_port 29500 \
    scripts/training/run_recipe.py --recipe ernie55_sft_64gpu_gb300_bf16_config --step_func ernie55_step \
    dataset.path=/path/to/train.jsonl dataset.hf_tokenizer=$ERNIE55_HF_PATH \
    checkpoint.save=/path/to/checkpoints checkpoint.load=/path/to/checkpoints
```

The context-parallel split is Megatron-Core's contiguous partition, the DSv4 layout. Each D layer converts its
input to the zigzag partition and back. Every rank holds 4096 of a row's 262144 tokens.

#### GB200: the full model on 16 nodes

`ernie55_sft_64gpu_gb200_bf16_config` trains the same model with the same loss, optimizer and schedule on 16 nodes of
4 GB200 GPUs, at a shape that fits their memory. Select it with `RECIPE` and ask for the time of a full run; the
rest of the command is unchanged:

```bash
RECIPE=ernie55_sft_64gpu_gb200_bf16_config \
ERNIE55_HF_PATH=/path/to/ernie55_hf DATA_PATH=/path/to/train.jsonl \
CONTAINER_IMAGE=/path/to/image.sqsh MEGATRON_LM_PATH=/path/to/Megatron-LM \
MEGATRON_BRIDGE_PATH=/path/to/Megatron-Bridge WORKSPACE=/path/to/workspace CONTAINER_MOUNTS=/path:/path \
    sbatch --account=<account> --partition=<partition> --qos=<qos> --time=14:00:00 \
    examples/models/ernie55/slurm_train.sh
```

At the 18.8 s per step of the validation run, the 2065 steps take about 11 hours. The recipe saves once, at the
end, and the script asks for 4 hours, hence `--time` in the command above.

What differs from the GB300 recipe, and why:

* **CP8 instead of CP64.** With CP64 on 64 GPUs the data-parallel size is 1, so every GPU holds the whole optimizer
  state of the parameters that expert parallelism does not split. With CP8 the data-parallel size is 8, and the
  layer-wise distributed optimizer spreads that state over the 8 ranks.
* **16384-token packed rows.** Every context-parallel rank holds 2048 of a row's tokens. Samples shorter than a row
  share one (`dataset.pack=true`, the reference's `--packing`); samples longer than 16384 tokens are split. Longer
  rows have not been validated on GB200.
* **Global batch 32.** Four micro-batches on each of the 8 data-parallel ranks: 524288 tokens per step, as many as
  the GB300 recipe's two 262144-token rows, so the schedule (2065 steps, 103 of them warmup) is the GB300 recipe's.
* **Process group `cpu:gloo,cuda:nccl`.** CUDA tensors still go through NCCL; the object collectives of a distributed
  checkpoint save go through gloo. On an NCCL-only group on GB200, a save leaves about 24 GiB of point-to-point
  buffers on rank 0 at 64 ranks, and the next training step runs out of memory there. As a command-line override
  the value needs two layers of quotes, one for the shell and one for the override parser, which reads a bare comma
  as a sweep: `'dist.distributed_backend="cpu:gloo,cuda:nccl"'`.

#### H100: the full model on 16 nodes

`ernie55_sft_128gpu_h100_bf16_config` fine-tunes the full model on 16 nodes of 8 H100 GPUs (80 GB each). Pass the
recipe to [slurm_train.sh](slurm_train.sh), and ask SLURM for 8 tasks and 8 GPUs per node and for the run's time:

```bash
RECIPE=ernie55_sft_128gpu_h100_bf16_config \
ERNIE55_HF_PATH=/path/to/ernie55_hf DATA_PATH=/path/to/train.jsonl \
CONTAINER_IMAGE=/path/to/image.sqsh MEGATRON_LM_PATH=/path/to/Megatron-LM \
MEGATRON_BRIDGE_PATH=/path/to/Megatron-Bridge WORKSPACE=/path/to/workspace CONTAINER_MOUNTS=/path:/path \
    sbatch --ntasks-per-node=8 --gpus-per-node=8 --time=16:00:00 \
    --account=<account> --partition=<partition> --qos=<qos> \
    examples/models/ernie55/slurm_train.sh
```

* **Parallelism.** TP1 PP8 CP1 EP16: eight pipeline stages of 16 ranks each, with EP16 across a stage's ranks. The
  recipe sets `model.pipeline_dtype=torch.float32`.
* **Rows.** Several samples are packed into a row of at most 4096 tokens, and a longer sample is split into rows.
* **Schedule.** A step holds at most 32 x 4096 tokens, a quarter of the 2 x 262144 of a GB300 step, so the recipe
  runs four times the steps: 8260 by default, with 412 warmup steps and a cosine decay over 8260 steps. The last
  checkpoint is `iter_0008260`.
* **Run time.** At the 5.3 to 5.7 s per step of the validation runs, the 8260 steps take about 12 to 13 hours. The
  recipe saves once, at the end. The script asks for 4 hours, hence `--time` in the command above.
* **Segments.** Where a job cannot run that long, cut the run into segments that also save the optimizer state:
  add `EXTRA_OVERRIDES="checkpoint.save_optim=true"` to every submission and set `TRAIN_ITERS` to the step where
  the segment ends. A segment saves only at its end, so it has to fit the job's time limit: at about 650 steps an
  hour, 2000 steps fit the script's 4 hours (2000, 4000, 6000, 8000 and then 8260). A resubmission then continues
  the weights, the optimizer and the schedule from the last saved step. Such a checkpoint is about 2.8 TB
  (2.6 TiB), five times the weights alone. Without the optimizer state, the default, a resubmission continues the
  weights and the step count only: the warmup and the cosine decay start again.
* **Global batch.** Every rank runs two micro-batches per step. With more of them, the pipeline schedule keeps more
  forward passes in flight on the first stages, and a global batch of 128 (eight per rank) runs out of memory
  there. To train on more tokens, raise the number of steps.
* **Memory.** The GPUs run close to their 80 GB, the last pipeline stage closest: it also holds the output head
  and the MTP module. Ranks, mostly of the last stage, can log `memory allocation failed with OOM` warnings from
  PyTorch's allocator. In the validation runs the allocator then freed cached blocks and the allocation succeeded:
  no step failed.
* **FlashMLA.** The recipe keeps the cuDNN DSA backend, whose sparse forward is FlashMLA's, so the image needs
  FlashMLA built with its SM90 kernels. `docker/Dockerfile.ci` sets `FLASH_MLA_DISABLE_SM90=1` in both places
  where it builds FlashMLA; an image for H100 must build FlashMLA without it.
* **Export.** On H100, run the command of the next section with 32 ranks and `--ep 32` (4 nodes of 8 GPUs).

### 3. Export to Hugging Face

Convert a saved step back with `scripts/conversion/run_conversion.py export`, passing the original checkpoint as
`--hf-model` (it supplies the config and tokenizer):

```bash
python -m torch.distributed.run --nproc_per_node 4 --nnodes 16 ... scripts/conversion/run_conversion.py export \
    --device gpu --hf-model $ERNIE55_HF_PATH --megatron-path /path/to/checkpoints/iter_0002065 \
    --hf-path /path/to/export --ep 64
```

The export holds the model's tensors with their values unchanged. The tensors kept in fp32 (router,
hyper-connections, sinks and similar) are written in F32 even when the source checkpoint stored them in bf16. The
export has the tensor names of the `--hf-model` checkpoint: the shared MTP body is written under the decoder's last
layer and, when that checkpoint also stores it under the MTP layer (the released checkpoints do), under those names
too. Inference engines read their MTP draft layer for speculative decoding from them, so pass a checkpoint that has
them. The export's `tokenizer_config.json` names `PreTrainedTokenizerFast`, so transformers 4 and 5 both load it.

## Training settings

The recipe uses the reference implementation's SFT settings:

* **Loss.** Per-row LM and MTP losses (each row averaged over its supervised tokens, then the rows averaged). MTP is
  scaled by 0.1. The sparse DSA indexer KL is weighted 0.01.
* **MoE.** No auxiliary loss; the z loss has coefficient 0 but is still logged. The router expert bias updates at
  rate 1e-4. The router runs in fp32. Dispatch is all-to-all with grouped GEMMs.
* **Kernels.** The cuDNN DSA backend and the reference's Triton kernels for SiTU-GLU, the multimax head and the
  context-parallel RoPE (`model.ernie_fused_ops=false` runs the eager code).
  The H-layer grouped output projection uses Megatron-Core's legacy 2-D parameter and einsum implementation.
  This preserves per-output-group Muon updates and HF checkpoint names; TE's newer `BatchedLinear` optimization
  is not used for this projection because its 3-D weight bypasses the split-QKV Muon path.
* **Recompute.** Full recompute of every layer.
* **Optimizer.** `dist_muon`: Muon with momentum 0.95, Nesterov, spectral scale, extra scale 0.2 and 5 quintic
  Newton-Schulz steps. Like the reference, Muon orthogonalizes the attention projections per head (and per output
  group) and every gated fc1 as its gate and up halves (`optimizer.muon_split_qkv`, on by default). AdamW (0.9,
  0.95, 1e-8) handles the embedding, the output layer, the router matrices, the compressors' APE and every 1-D
  tensor. Weight decay 0.1 on every matrix.
* **Schedule.** Cosine from 2e-5 to 2e-6, warming up from 0. Gradient clipping at 1.0; the multimax head is clipped
  by its own norm.

Logged losses: `lm loss` is the mean over micro-batches of each row's supervised-token mean (the reference's
`loss`); the MTP loss follows the same convention before the 0.1 scaling; the indexer loss is the sum over D layers
divided by the number of decoder layers (H and D) plus MTP depths; the z loss is divided by the number of MoE layers.

### PEFT

LoRA works through Megatron-Bridge's PEFT (`peft=LoRA(...)` on the config, a `pretrained_checkpoint` for the base
weights). With `ernie_mtp_shared_last_layer` the MTP body shares the decoder's last-layer parameters by aliasing, so
`Ernie55HybridModel.peft_excluded_module_paths()` names both sides of every alias and the PEFT walk leaves them as they
are: the shared body and the decoder's last ERNIE layer stay frozen (their targets get no adapter), adapters go on every
other targeted module (`linear_q_down_proj`, `linear_q_up_proj`, `linear_kv_proj`, `linear_proj`, `linear_fc1`,
`linear_fc2` and so on). Only the pipeline stage that holds the MTP excludes anything; an adapter-only checkpoint holds
the adapters of the adapted modules.

## Hardware

The recipes are validated on NVIDIA Blackwell (GB200 at SM100, GB300 at SM103). Every component also supports
Hopper (SM90), and the H100 recipe is validated on H100 (see [H100](#h100-the-full-model-on-16-nodes)).

|Component|Architectures|Function|
|:---|:---|:---|
|ERNIE Triton kernels (SiTU-GLU, multimax, CP RoPE)|SM90 and later.|Fuse the SiTU-GLU activation, the multimax output head and the RoPE of context-parallel shards.|
|FlashMLA sparse forward|SM90 and later.|Computes the forward of the D layers' sparse attention over the top-k selected positions.|
|cuDNN DSA backward|SM90 and later.|Computes the backward of the D layers' sparse attention.|
|cuDNN DSA indexer|SM90 and later.|Scores the keys and selects the top-k positions each query attends to in the D layers.|
|Transformer Engine, DeepEP/HybridEP|SM90 and later.|Transformer Engine provides the linear layers; DeepEP/HybridEP dispatches tokens to experts.|
|MoE dispatcher|SM90 and later.|Exchanges tokens between expert-parallel ranks: `alltoall` over NCCL, or HybridEP over NVLink and RDMA.|

## License

The ERNIE 5.5 code in Megatron Bridge is under the Apache License 2.0, as is the rest of the repository. The Triton
kernels in `modeling_ernie55/fused_ops.py` are adapted from the reference implementation (Apache-2.0, Copyright
(c) 2026 PaddlePaddle Authors) and keep its header.
