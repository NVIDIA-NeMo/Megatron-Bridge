# Compare original Swift and Bridge training heads at 256K and 1M

Use the ERNIE-enabled `ms-swift-int` and `mcore-bridge-int` supplied with your reference trainer. The exporter calls `swift.megatron.megatron_sft_main` and requires `mcore_bridge.model.gpts.ernie5_5.Ernie5_5GPTModel`. The validation uses `ms-swift-int` revision `8ecce78` and `mcore-bridge-int` revision `f4e9ab9`. Install those packages in their corresponding Megatron-Core environment. Set `SWIFT_MODEL` to the Swift-loadable BF16 HF Base checkpoint with the same weights, YaRN configuration and tokenizer as the candidate. `DATA` contains the `single.jsonl`, `uniform.jsonl` and `skew.jsonl` prepared in the benchmark README. `EX` points to this example directory. Use shared, fresh output directories under `WORK`.

## 256K input preparation

Run once on a host with `datasets` and `numpy`. Preparation writes 32 copies of one already-packed row to a Swift cached dataset, preserves document order, restarts position IDs at each document and adds masked padding to a multiple of 32 tokens per document. Both trainers apply their own training-time target shifts.

```bash
mkdir -p "$WORK/swift-cache" "$WORK/swift-heads" "$WORK/swift-logs"
for layout in single uniform skew; do
  python "$EX/swift_head_parity_256k.py" prepare "$DATA/$layout.jsonl" "$WORK/swift-cache/$layout"
done
```

## Single-document 1M input preparation

Start from the single-document GBS16 section of the benchmark README. Select the CP64-capable tools from this PR in `EX` before preparing the input, as shown under [Compare captures](#compare-captures). Use the same `single1m.jsonl` for both trainers. Its SHA-256 is `ada96a152ce369d3896729a8d4b21662fd6e2a3ce39e77758b455f87db2afe02`. The following settings select one dense replica, CP64, GBS16 and 16 gradient accumulation microbatches. The 96 identical packed rows cover six complete updates when the cached dataset is used for training.

```bash
export PARITY_LENGTH=1048576 PARITY_CP=64 PARITY_GBS=16
export PARITY_LAYOUTS=single1m PARITY_MODE=native
python "$EX/swift_head_parity_256k.py" prepare "$DATA/single1m.jsonl" "$WORK/swift-cache/single1m" \
  --cp-size 64 --sequence-length 1048576 --num-rows 96
```

## Record the first microbatch

In the reference environment, run the following on each of 16 nodes with four GPUs per node. Set `NODE_RANK` to the node’s zero-based index, `MASTER_ADDR` to node zero’s reachable hostname, and `MASTER_PORT` to the same available port on all nodes. Use the ordinary Swift model-loading environment and select the same layouts on every node. The defaults select the original deterministic 256K comparison with BF16, CP16 contiguous, EP64, MBS1, GBS32, GA8 and MTP1. For the native 1M comparison, export the `PARITY_*` settings above on every node. Both use trainer seed 42. The wrapper stops before the second microbatch, after capturing the original first microbatch's backward. This retains the trainer's real loss scaling and writes one file per global rank. It changes no model parameters.

```bash
export PYTHONPATH="$MCORE_BRIDGE_INT/src:$MS_SWIFT_INT${PYTHONPATH:+:$PYTHONPATH}"
length=${PARITY_LENGTH:-262144}
cp_size=${PARITY_CP:-16}
gbs=${PARITY_GBS:-32}
action=${SWIFT_ACTION:-record}
iters=${SWIFT_TRAIN_ITERS:-1}
output_root=${SWIFT_RESULTS:-$WORK/swift-heads}
read -r -a layouts <<< "${PARITY_LAYOUTS:-single uniform skew}"
case "${PARITY_MODE:-deterministic}" in
  deterministic)
    export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 NCCL_ALGO=Ring
    record_flags=(--deterministic)
    model_flags='{"ernie_router_bias_update_rate":0.0001,"deterministic_mode":true}' ;;
  native)
    unset CUBLAS_WORKSPACE_CONFIG NVTE_ALLOW_NONDETERMINISTIC_ALGO NCCL_ALGO
    record_flags=()
    model_flags='{"ernie_router_bias_update_rate":0.0001}' ;;
  *) echo "Set PARITY_MODE to native or deterministic." >&2; exit 2 ;;
esac
export PYTORCH_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_NVLS_ENABLE=0
for layout in "${layouts[@]}"; do
  torchrun --nnodes 16 --nproc-per-node 4 --node-rank "$NODE_RANK" \
    --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" \
    "$EX/swift_head_parity_256k.py" "$action" "$output_root/$layout" "${record_flags[@]}" -- \
    --model "$SWIFT_MODEL" --model_type ernie5_5 --template ernie5_5 \
    --cached_dataset "$WORK/swift-cache/$layout" --max_length "$length" \
    --truncation_strategy split --packing false --padding_free true --split_dataset_ratio 0 \
    --dataset_shuffle false --train_dataloader_shuffle false --tuner_type full \
    --tensor_model_parallel_size 1 --pipeline_model_parallel_size 1 --context_parallel_size "$cp_size" \
    --cp_partition_mode contiguous --sequence_packing_scheduler dp_balanced \
    --expert_model_parallel_size 64 --expert_tensor_parallel_size 1 --sequence_parallel false \
    --micro_batch_size 1 --global_batch_size "$gbs" --mtp_num_layers 1 --bf16 true \
    --attention_backend local --apply_rope_fusion false --masked_softmax_fusion false \
    --bias_activation_fusion false --gradient_accumulation_fusion false \
    --moe_grouped_gemm true --csa_dense_mode true --moe_permute_fusion false \
    --moe_token_dispatcher_type alltoall --moe_aux_loss_coeff 0 --moe_z_loss_coeff 0 \
    --megatron_extra_kwargs "$model_flags" \
    --calculate_per_row_loss true --dsa_indexer_loss_coeff 0.01 --dsa_indexer_use_sparse_loss true \
    --recompute_granularity full --recompute_method uniform --recompute_num_layers 1 \
    --optimizer dist_muon --muon_momentum 0.95 --muon_use_nesterov true --muon_scale_mode spectral \
    --muon_extra_scale_factor 0.2 --muon_num_ns_steps 5 --muon_coefficient_type quintic \
    --muon_split_qkv false --muon_fp32_matmul_prec medium \
    --train_iters "$iters" --lr_decay_iters 6 --lr 1e-5 --min_lr 1e-5 --lr_warmup_iters 5 \
    --lr_decay_style constant --weight_decay 0.1 --clip_grad 1.0 --seed 42 \
    --logging_steps 1 --save_steps 1000000 --no_save_optim true --no_save_rng true \
    --output_dir "$WORK/swift-logs/$layout" --check_model false
done
```

## Time six native Swift optimizer updates at 1M

Prepare the 96-row cached input above. On all 16 nodes set `PARITY_MODE=native`, `SWIFT_ACTION=time`, `SWIFT_TRAIN_ITERS=6` and `SWIFT_RESULTS=$WORK/swift-timing`, then run the same torchrun block. Use a fresh output directory. Timing covers a full GA16 update, including GPU synchronization, independently on each rank. Before the first distributed gradient sync, the wrapper releases unused allocator cache once to make room for NCCL. Run this summary once after all 64 ranks exit.

```bash
python - "$SWIFT_RESULTS/single1m" <<'PYTHON'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
files = [root / f"steps-{rank:02}.jsonl" for rank in range(64)]
steps = {i: [] for i in (4, 5, 6)}
for rank, path in enumerate(files):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["iteration"] for row in rows] == list(range(1, 7))
    assert all(row["rank"] == rank for row in rows)
    for row in rows[3:]:
        steps[row["iteration"]].append(row)
wall = [max(r["elapsed_s"] for r in step) for step in steps.values()]
peak = [max(r[key] for step in steps.values() for r in step) / 2**30
        for key in ("peak_allocated", "peak_reserved")]
print("Mean s/update", sum(wall) / 3, "physical tokens/s/GPU", 3 * 16 * 1048576 / (64 * sum(wall)))
print("Peak allocated and reserved GiB", *peak)
PYTHON
```

## Compare captures

For the 256K comparison, set `LOGS` to the benchmark output root used for the candidate in section 6c. The check reconstructs all physical token positions of every dense replica and compares the valid main and shifted MTP labels, token CE, raw pre-multimax logit columns and head-input gradients. Sampling uses the same absolute positions and vocabulary columns for both implementations, independently of their CP layouts. The fixture repeats one logical packed sequence across the four replicas. Report both the number of dense replicas and the number of distinct packed inputs when presenting the results.

```bash
for layout in single uniform skew; do
  python "$EX/head_parity_256k.py" "$WORK/swift-heads/$layout" "$LOGS/accuracy-$layout-heads" --check
done
```

For the 1M Bridge capture, use the `run_arm` function and training environment from the linked GBS16 recipe. The timing instructions pin an earlier revision of these example scripts. Prepare the updated capture tools once on the shared filesystem and point `EX` to them in both the Swift and Bridge environments. Keep the training checkouts on the source pins from the benchmark README.

```bash
git -C "$BRIDGE" fetch origin refs/pull/7000/head
git -C "$BRIDGE" worktree add --detach "$WORK/ernie-head-tools" FETCH_HEAD
export EX="$WORK/ernie-head-tools/examples/models/ernie55"
```

The capture below runs one full GA16 update and records the first microbatch before any optimizer update. For the native comparison, set `BRIDGE_PARITY_MODE=native` and use `PARITY_MODE=native` in the Swift launcher. For the strict comparison, set `BRIDGE_PARITY_MODE=strict` and `PARITY_MODE=deterministic`, and install the SM103 strict-capable wheel below in the Bridge environment on every node. The reference settings in the launch command select the pre-FC2 arithmetic at runtime. Give each Swift run its own fresh `WORK` or capture directory. The two trainers load the same weights. Strict Bridge preserves the selected score order and uses a deterministic physical-key rule for ties. The original Swift D selector calls `torch.topk` and leaves its tie order to the implementation.

Build the optional wheel on a GB300 using the same pinned MoK source and prepared ThunderKittens checkout as the 1M training run. Use a fresh wheel directory and a separate Python environment for strict capture. [Source pins and build prerequisites](README-256k.md#single-document-1m-with-gbs16-and-ga16)

```bash
mkdir -p "$WORK/mok-strict-1m-wheels"
MOK_ARCH=SM103 MOK_BUILD_STRICT_BF16=1 python -m pip wheel --no-build-isolation --no-deps --no-cache-dir \
  "$MOK" --wheel-dir "$WORK/mok-strict-1m-wheels"
python -m pip install --force-reinstall --no-deps "$WORK"/mok-strict-1m-wheels/*.whl
python -c 'from mok import _C; assert _C.strict_bf16_reference_situ'
```

```bash
export INPUT="$DATA/single1m.jsonl" DOCS=1 LOGS="$WORK/ernie1m-native-heads"
mkdir -p "$LOGS"
mode=${BRIDGE_PARITY_MODE:-native}
export ERNIE55_COMPARE_HEADS="$LOGS/$mode"
export MCORE_DSA_STABLE_INDEXER_TOPK=0 MCORE_DSV4_GROUP_PROJ_BMM=1
unset MCORE_DSA_PRESERVE_SELECTED_SLOT_ORDER
precision_flags=()
case "$mode" in
  native) ;;
  strict)
    export MCORE_DSA_STABLE_INDEXER_TOPK=1 MCORE_DSA_PRESERVE_SELECTED_SLOT_ORDER=1
    precision_flags=(model.ernie_reference_rmsnorm=true model.ernie_fused_mhc=false
      model.ernie_vha_batched_mix=false model.ernie_dsa_preserve_cp_key_slots=true
      '+model.moe_megakernel_backend_config.reference_pre_fc2_gate=true'
      model.ernie_dsa_contiguous_backward=true model.ernie_head_reference_wgrad=true
      model.ernie_mtp_strict_head_backward=true model.ernie_main_strict_head_backward=true
      model.moe_router_bias_bf16_counts=true model.ernie_router_bias_contiguous_cp_counts=true) ;;
  *) echo "Set BRIDGE_PARITY_MODE to native or strict." >&2; exit 2 ;;
esac
run_arm "head-capture-$mode" true rng.seed=42 train.train_iters=1 "${precision_flags[@]}" \
  model.seq_length=1048576 dataset.seq_length=1048576 model.context_parallel_size=64 \
  dataset.pad_to_multiple_of=128 train.global_batch_size=16 model.recompute_num_layers=2 \
  model.cp_partition_mode=zigzag model.dsv4_cp_zigzag=true optimizer.layer_wise_param_layout=compact \
  model.ernie_reuse_checkpoint_topk=true model.ernie_overlap_latent_kv_gather=true
unset ERNIE55_COMPARE_HEADS
python "$EX/head_parity_256k.py" "$WORK/swift-heads/single1m" "$LOGS/$mode" \
  --cp-size 64 --sequence-length 1048576 --check
```

`--check` enforces relative mean CE ≤ 0.001%, relative L2 ≤ 0.5% and max error divided by reference peak ≤ 1% for each head. It compares CE at every valid target and samples raw vocabulary logits and gradients entering the head. Parameter gradients and optimizer updates require separate observations. [Single-document GBS16 training recipe](README-256k.md#single-document-1m-with-gbs16-and-ga16)
