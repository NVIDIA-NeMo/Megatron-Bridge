# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
import gc
import inspect
import os
import sys
import time
from collections import deque
from datetime import datetime, timedelta
from typing import Any, Callable, Optional, Union

import torch
import torch.profiler
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import finalize_model_grads
from megatron.core.distributed.fsdp.mcore_fsdp_adapter import (
    FullyShardedDataParallelV1,
    FullyShardedDataParallelV2,
)
from megatron.core.full_cuda_graph import FullCudaGraphWrapper
from megatron.core.num_microbatches_calculator import (
    get_current_global_batch_size,
    get_current_running_global_batch_size,
    get_num_microbatches,
    update_num_microbatches,
)
from megatron.core.optimizer import MegatronOptimizer
from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
from megatron.core.optimizer.qk_clip import clip_qk
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.parallel_state import update_pg_timeout
from megatron.core.pipeline_parallel.p2p_communication import P2PCommunicator
from megatron.core.pipeline_parallel.schedules import (
    forward_backward_pipelining_without_interleaving,
    get_forward_backward_func,
)
from megatron.core.pipeline_parallel.utils import (
    is_pp_first_stage,
    is_pp_last_stage,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.rerun_state_machine import RerunDataIterator, get_rerun_state_machine
from megatron.core.transformer import MegatronModule
from megatron.core.transformer.cuda_graphs import (
    CudaGraphManager,
    TECudaGraphHelper,
    VisionTECudaGraphHelper,
)
from megatron.core.transformer.cuda_graphs import (
    delete_cuda_graphs as delete_local_cuda_graphs,
)


try:
    from megatron.core.transformer.cuda_graphs import get_vision_te_cuda_graph_seq_length
except ImportError:
    # MCore dev also supports non-TE vision graphs and renamed this helper.
    from megatron.core.transformer.cuda_graphs import (
        get_vision_cuda_graph_seq_length as get_vision_te_cuda_graph_seq_length,
    )

from megatron.core.utils import (
    check_param_hashes_across_dp_replicas,
    get_attr_wrapped_model,
    get_model_config,
    nvtx_decorator,
    nvtx_range_pop,
    nvtx_range_push,
)
from modelopt.torch.distill.plugins.megatron import get_tensor_shapes_adjust_fn_for_distillation

from megatron.bridge.data.iterator_utils import make_data_iterator_list
from megatron.bridge.training import fault_tolerance
from megatron.bridge.training.callbacks import CallbackContext, CallbackManager, should_fire
from megatron.bridge.training.checkpointing import (
    CheckpointManager,
    CheckpointSaveContext,
)
from megatron.bridge.training.config import ConfigContainer
from megatron.bridge.training.eval import evaluate_and_print_results
from megatron.bridge.training.forward_step_func_types import ForwardStepCallable, ReadsBatchOnSkip
from megatron.bridge.training.global_batch_packing import (
    global_batch_packing_enabled,
    wrap_data_iterator_for_global_batch_packing,
)
from megatron.bridge.training.gtp import get_data_distribution_group
from megatron.bridge.training.initialize import destroy_global_state
from megatron.bridge.training.nvrx_straggler import (
    check_nvrx_straggler_detection,
    safe_shutdown_nvrx_straggler_manager,
)
from megatron.bridge.training.profiling import (
    handle_profiling_step,
    handle_profiling_stop,
    initialize_pytorch_profiler,
    should_profile_rank,
)
from megatron.bridge.training.state import GlobalState
from megatron.bridge.training.tensor_inspect import (
    tensor_inspect_end_if_enabled,
    tensor_inspect_step_if_enabled,
)
from megatron.bridge.training.utils import flop_utils
from megatron.bridge.training.utils.log_utils import append_to_progress_log, barrier_and_log
from megatron.bridge.training.utils.mlflow_utils import end_active_mlflow_run
from megatron.bridge.training.utils.optimizer_utils import uses_distributed_optimizer
from megatron.bridge.training.utils.train_utils import (
    accumulate_zero_token_step,
    calc_params_l2_norm,
    logical_and_across_model_parallel_group,
    prepare_forward_step_func,
    reduce_max_stat_across_model_parallel_group,
    training_log,
)
from megatron.bridge.utils.common_utils import get_world_size_safe, print_rank_0
from megatron.bridge.utils.cuda_graph import is_full_iteration_cuda_graph


# For Paged Stashing support
try:
    from megatron.core.transformer.moe.paged_stash import PagedStashRunner

    HAS_PAGED_STASHING = True
except ImportError:
    HAS_PAGED_STASHING = False


# For Optimizer CUDA graph support
try:
    from megatron.core.optimizer.optimizer_cuda_graph import OptimizerCudaGraphWrapper

    HAS_OPTIMIZER_CUDA_GRAPH = True
except ImportError:
    HAS_OPTIMIZER_CUDA_GRAPH = False


def train(
    forward_step_func: ForwardStepCallable,
    model: list[MegatronModule],
    optimizer: MegatronOptimizer,
    scheduler: OptimizerParamScheduler,
    train_data_iterator: Optional[Union[RerunDataIterator, list[RerunDataIterator]]],
    valid_data_iterator: Optional[Union[RerunDataIterator, list[RerunDataIterator]]],
    global_state: GlobalState,
    checkpoint_manager: CheckpointManager,
    pg_collection: ProcessGroupCollection,
    process_non_loss_data_func: Optional[Callable] = None,
    non_loss_data_func: Optional[Callable] = None,
    callback_manager: CallbackManager | None = None,
) -> None:
    """Main training loop.

    Handles the overall training process, including the iteration loop,
    calling train_step, evaluation, checkpointing, logging, and exit conditions.

    Args:
        forward_step_func: Callable that executes a single forward step.
        model: list of model chunks (potentially wrapped in DDP).
        optimizer: The optimizer instance.
        scheduler: The learning rate scheduler instance.
        train_data_iterator: Iterator for the training dataset.
        valid_data_iterator: Iterator for the validation dataset.
        global_state: The GlobalState object holding various training states.
        checkpoint_manager: The checkpoint manager for save/load operations.
        process_non_loss_data_func: Optional function to process non-loss data during evaluation.
        non_loss_data_func: Optional function to compute non-loss data during evaluation.
        callback_manager: Optional CallbackManager for custom callback execution.

    Warnings:
        This is an experimental API and is subject to change in backwards
        incompatible ways without notice.
    """
    config: ConfigContainer = global_state.cfg
    model_config = get_model_config(model[0])
    train_config = config.train
    val_config = config.validation
    timers = global_state.timers
    straggler_timer = global_state.straggler_timer
    energy_monitor = global_state.energy_monitor
    # This decision must be identical across DP ranks, including when one local
    # dense SFT batch reaches the configured maximum and another is shorter.
    flops_require_global_reduce = flop_utils.requires_global_flops_reduce(config.dataset)

    # Prepare forward_step_func (check signature and inject state if needed).
    # This is done once to prevent creating new partial objects every iteration.
    #
    # Note on reference semantics:
    # - functools.partial stores a reference to global_state, not a copy
    # - When global_state.train_state.step changes, the partial sees the updated value
    # - This is safe because GlobalState is a mutable object passed by reference
    #
    # For functors (classes with __call__ defined):
    # - For functors: partial(functor_instance, state) still allows functor's internal state to work
    # - inspect.signature() properly inspects the __call__ method of functors
    #
    # Resolve the step's skip policy first: the partial built for state injection does not carry it.
    reads_batch_on_skip = _resolve_reads_batch_on_skip(forward_step_func)
    wrapped_forward_step_func = prepare_forward_step_func(forward_step_func, global_state)

    # Turn on training mode which enables dropout.
    for model_module in model:
        model_module.train()

    # Tracking loss.
    total_loss_dict = {}

    # Make sure rerun_state_machine has the right iteration loaded from checkpoint.
    rerun_state_machine = get_rerun_state_machine()
    if rerun_state_machine.current_iteration != global_state.train_state.step:
        print_rank_0(f"Setting rerun_state_machine.current_iteration to {global_state.train_state.step}...")
        rerun_state_machine.current_iteration = global_state.train_state.step

    num_floating_point_operations_so_far = global_state.train_state.floating_point_operations_so_far
    num_floating_point_operations_since_last_log_event = 0.0

    if energy_monitor is not None:
        energy_monitor.setup()
        energy_monitor.resume()

    timers("interval-time", log_level=0).start(barrier=True)
    report_memory_flag = True
    pre_hook_enabled = False
    should_exit = False
    exit_code = 0

    if train_config.manual_gc:
        # Disable the default garbage collector and perform the collection manually.
        # This is to align the timing of garbage collection across ranks.
        assert train_config.manual_gc_interval >= 0, (
            "Manual garbage collection interval should be larger than or equal to 0"
        )
        gc.disable()
        gc.collect()

    if config.straggler and config.straggler.log_straggler:
        world = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()
        mmcnt = config.straggler.straggler_minmax_count
        straggler_timer.configure(
            world,
            rank,
            mmcnt=mmcnt,
            enabled=not config.straggler.disable_straggler_on_startup,
            port=config.straggler.straggler_ctrlr_port,
        )

    # Initialize NVRx straggler detection if enabled
    nvrx_straggler_manager = global_state.nvrx_straggler_manager
    wrapped_train_step = train_step  # Default to original function
    if nvrx_straggler_manager is not None:
        try:
            # Initialize the straggler detector first
            nvrx_straggler_manager.initialize()
            # Wrap the train_step function for monitoring
            # The wrapped function must be used instead of the original to collect profiling data
            wrapped_train_step = nvrx_straggler_manager.wrap_train_step_function(train_step)
        except Exception as e:
            print_rank_0(f"Failed to initialize NVRx straggler detection: {e}")
            # Set to None to disable further checks
            global_state._nvrx_straggler_manager = None

    num_microbatches = get_num_microbatches()

    prof = None
    nsys_nvtx_context = None  # NVTX context for nsys profiling
    prof_config = config.profiling
    if prof_config and should_profile_rank(prof_config, torch.distributed.get_rank()):
        if prof_config.use_pytorch_profiler:
            prof = initialize_pytorch_profiler(prof_config, config.logger.tensorboard_dir)
            prof.start()

    # Megatron FSDP and FSDP2 does not have this hook
    should_toggle_forward_pre_hook = should_disable_forward_pre_hook(
        config.ddp.use_megatron_fsdp,
        uses_distributed_optimizer(config.optimizer),
        config.ddp.overlap_param_gather,
    )
    # Also, check weight hash across DP replicas to be very pedantic.
    if train_config.check_weight_hash_across_dp_replicas_interval is not None:
        assert check_param_hashes_across_dp_replicas(model, cross_check=True), (
            "Parameter hashes not matching across DP replicas"
        )
        torch.distributed.barrier()
        print_rank_0(f">>> Weight hashes match after {global_state.train_state.step} iterations...")

    # Capture CUDA Graphs.
    cuda_graph_helper = None
    if model_config.cuda_graph_impl == "transformer_engine":
        _te_cg_kwargs: dict[str, Any] = dict(
            model=model,
            config=model_config,
            seq_length=config.model.seq_length,
            micro_batch_size=config.train.micro_batch_size,
            optimizers=[optimizer],
        )
        if "pg_collection" in inspect.signature(TECudaGraphHelper.__init__).parameters:
            _te_cg_kwargs["pg_collection"] = pg_collection
        cuda_graph_helper = TECudaGraphHelper(**_te_cg_kwargs)
    # Capture Vision Encoder CUDA Graphs (separate from language model).
    # Check if vision encoder has CUDA graph enabled
    vision_cuda_graph_helper = None
    vision_config = getattr(config.model, "vision_cuda_graph_impl", None)
    if vision_config == "transformer_engine":
        # Try to get vision config from the model
        for model_chunk in model:
            unwrapped = get_attr_wrapped_model(model_chunk, "vision_model", allow_none=True, return_model_obj=True)
            if unwrapped is not None and hasattr(unwrapped, "vision_model") and unwrapped.vision_model is not None:
                vision_model_config = unwrapped.vision_model.config
                if vision_model_config.cuda_graph_impl == "transformer_engine":
                    vision_seq_length = get_vision_te_cuda_graph_seq_length(vision_model_config)
                    _vision_cg_kwargs: dict[str, Any] = dict(
                        model=model,
                        vision_config=vision_model_config,
                        vision_seq_length=vision_seq_length,
                        micro_batch_size=config.train.micro_batch_size,
                        num_microbatches=get_num_microbatches(),
                    )
                    if "pg_collection" in inspect.signature(VisionTECudaGraphHelper.__init__).parameters:
                        _vision_cg_kwargs["pg_collection"] = pg_collection
                    vision_cuda_graph_helper = VisionTECudaGraphHelper(**_vision_cg_kwargs)
                    print_rank_0(f"Vision encoder CUDA graph enabled with seq_length={vision_seq_length}")
                break
    # Track train step elapsed time for throughput logging
    history_wct = None
    if config.logger.log_throughput_to_tensorboard:
        history_wct = deque(maxlen=config.logger.throughput_window_size + 1)

    # Wrap forward_backward_func for Full iteration CUDA graph
    forward_backward_func = get_forward_backward_func(
        pp_size=pg_collection.pp.size(),
        vp_size=config.model.virtual_pipeline_model_parallel_size,
    )
    if is_full_iteration_cuda_graph(config.model):
        forward_backward_func = FullCudaGraphWrapper(
            forward_backward_func,
            cuda_graph_warmup_steps=config.model.cuda_graph_warmup_steps,
            use_single_mempool=config.model.cuda_graph_use_single_mempool,
        )
    if config.optimizer.optimizer_cuda_graph and HAS_OPTIMIZER_CUDA_GRAPH:
        optimizer.step = OptimizerCudaGraphWrapper(
            optimizer.step,
            cuda_graph_warmup_steps=config.model.cuda_graph_warmup_steps,
            use_single_mempool=config.model.cuda_graph_use_single_mempool,
        )

    # Wrap model with PagedStashRunner when moe_expert_rank_capacity_factor padding is enabled.
    # PagedStashRunner is responsible for detecting overflow and re-running iteration in eager-mode without padding.
    if HAS_PAGED_STASHING and config.model.moe_expert_rank_capacity_factor is not None:
        copy_main_params = config.optimizer.reuse_grad_buf_for_mxfp8_param_ag and config.ddp.overlap_param_gather
        forward_backward_func = PagedStashRunner(
            model_config, copy_main_params, model, optimizer, forward_backward_func
        )

    start_iteration = global_state.train_state.step
    print_rank_0(f"Starting training loop at iteration {start_iteration}")
    p2p_communicator = P2PCommunicator(pp_group=pg_collection.pp, config=model_config)
    data_distribution_group = get_data_distribution_group(pg_collection, config.model)
    dp_size = data_distribution_group.size()
    # Anchor for interval-average throughput logging: training_log reports the FLOPS
    # performed over each logging interval as the delta of
    # floating_point_operations_so_far. Seed it with the current cumulative (0 fresh,
    # or the checkpoint value on resume) so the first interval's delta is correct.
    global_state._flops_at_last_log = global_state.train_state.floating_point_operations_so_far
    if hasattr(config.model, "dist_train") and getattr(config.model.dist_train, "use_dist_train", False) is True:
        forward_backward_func = forward_backward_pipelining_without_interleaving
        p2p_communicator = config.model._p2p_communicator

    if should_fire(callback_manager, "on_train_start"):
        callback_manager.fire(
            "on_train_start",
            CallbackContext(
                state=global_state,
                model=model,
                user_state=callback_manager.user_state,
                optimizer=optimizer,
                scheduler=scheduler,
            ),
        )

    # Keep the forward pre-hook enabled for MXFP8 resume so parameter gathering
    # and MXFP8 staging match an uninterrupted iteration. Other runs retain the
    # first-iteration validation path below.
    if should_toggle_forward_pre_hook:
        param_sync_func = model_config.param_sync_func
        is_mxfp8_resume = start_iteration > 0 and str(model_config.fp8_recipe).lower().endswith("mxfp8")
        if not is_mxfp8_resume:
            disable_forward_pre_hook(model, param_sync=False)
            # Also remove param_sync_func temporarily so that sync calls made in
            # `forward_backward_func` are no-ops.
            model_config.param_sync_func = None
            pre_hook_enabled = False
        else:
            pre_hook_enabled = True

    # Run training iterations till done.
    while global_state.train_state.step < train_config.train_iters:
        # Handle profiling for this step
        nvtx_ctx = handle_profiling_step(
            prof_config,
            global_state.train_state.step,
            torch.distributed.get_rank(),
            prof,
        )
        if nvtx_ctx is not None:
            nsys_nvtx_context = nvtx_ctx

        nvtx_step = global_state.train_state.step
        nvtx_range_push(suffix=f"training_step_{nvtx_step}")

        fault_tolerance.on_checkpointing_start(global_state)
        checkpoint_manager.finalize_async_saves(state=global_state, blocking=False)
        fault_tolerance.on_checkpointing_end(global_state=global_state, is_async_finalization=True)

        # Update the timeout for all process groups after initialization
        # We update the timeout after the first successful iteration,
        # which takes longer than others usually
        if global_state.train_state.step == start_iteration + 1:
            distributed_timeout_seconds_after_init = global_state.cfg.dist.distributed_timeout_seconds_after_init
            if distributed_timeout_seconds_after_init is not None:
                update_pg_timeout(timedelta(seconds=distributed_timeout_seconds_after_init))

        # Update number of microbatches first without consistency check to decide if a
        # checkpoint should be saved. If the number of microbatches is different
        # from the previous iteration, save a checkpoint. Then run consistency check
        # to make sure training configuration is still valid.
        update_num_microbatches(global_state.train_state.consumed_train_samples, consistency_check=False, verbose=True)
        if get_num_microbatches() != num_microbatches and global_state.train_state.step != 0:
            assert get_num_microbatches() > num_microbatches, (
                f"Number of microbatches should be increasing due to batch size rampup; "
                f"instead going from {num_microbatches} to {get_num_microbatches()}"
            )
            if config.checkpoint.save is not None:
                save_checkpoint_and_time(
                    global_state,
                    model,
                    optimizer,
                    scheduler,
                    num_floating_point_operations_so_far,
                    checkpoint_manager,
                    non_persistent_ckpt=False,  # TODO: implement non-persistent checkpointing
                    train_data_iterator=train_data_iterator,
                    callback_manager=callback_manager,
                )
        num_microbatches = get_num_microbatches()
        update_num_microbatches(global_state.train_state.consumed_train_samples, consistency_check=True, verbose=True)

        # Completely skip iteration if needed.
        if _should_skip_and_handle_iteration(
            global_state, train_data_iterator, pg_collection, reads_batch_on_skip=reads_batch_on_skip
        ):
            if global_state.train_state.step == start_iteration + 1:
                start_iteration = global_state.train_state.step
            nvtx_range_pop(suffix=f"training_step_{nvtx_step}")
            handle_profiling_stop(
                config.profiling,
                global_state.train_state.step,
                torch.distributed.get_rank(),
                prof,
                nsys_nvtx_context,
            )
            continue

        # Capture CUDA Graphs after warmup.
        if (
            model_config.cuda_graph_impl == "transformer_engine"
            and cuda_graph_helper is not None
            and not cuda_graph_helper.graphs_created()
            and global_state.train_state.step - start_iteration == model_config.cuda_graph_warmup_steps
        ):
            if model_config.cuda_graph_warmup_steps > 0 and should_toggle_forward_pre_hook:
                disable_forward_pre_hook(model, param_sync=False)
            cuda_graph_helper.create_cudagraphs()
            if model_config.cuda_graph_warmup_steps > 0 and should_toggle_forward_pre_hook:
                enable_forward_pre_hook(model)
                cuda_graph_helper.cuda_graph_set_manual_hooks()
        # Capture Vision Encoder CUDA Graphs after warmup (separate from language model).
        if (
            vision_cuda_graph_helper is not None
            and not vision_cuda_graph_helper.graphs_created()
            and global_state.train_state.step - start_iteration == model_config.cuda_graph_warmup_steps
        ):
            vision_cuda_graph_helper.create_cudagraphs()
            vision_cuda_graph_helper.cuda_graph_set_manual_hooks()

        # Run training step.
        fault_tolerance.on_training_step_start(global_state)

        if should_fire(callback_manager, "on_train_step_start"):
            callback_manager.fire(
                "on_train_step_start",
                CallbackContext(
                    state=global_state,
                    model=model,
                    user_state=callback_manager.user_state,
                    optimizer=optimizer,
                    scheduler=scheduler,
                ),
            )

        # Reset per-step FLOPS accumulators (filled by forward_step micro-batches).
        global_state._flops_seqlen_sum = 0
        global_state._flops_seqlen_sq_sum = 0
        global_state._flops_vision_patches = 0
        global_state._flops_vision_patch_sum = 0
        global_state._flops_vision_patch_sq_sum = 0
        global_state._flops_vision_merged_token_sum = 0
        global_state._flops_cross_seqlen_sum = 0
        global_state._flops_cross_seqlen_product_sum = 0
        global_state._flops_requires_global_reduce = flops_require_global_reduce
        global_state.global_batch_packing_num_microbatches = None

        (
            loss_dict,
            skipped_iter,
            should_checkpoint,
            should_exit,
            exit_code,
            grad_norm,
            num_zeros_in_grad,
            log_max_attention_logit,
        ) = wrapped_train_step(
            wrapped_forward_step_func,
            train_data_iterator,
            model,
            optimizer,
            scheduler,
            global_state,
            pg_collection,
            forward_backward_func,
            p2p_communicator,
        )

        fault_tolerance.on_training_step_end(global_state)

        if should_fire(callback_manager, "on_train_step_end"):
            callback_manager.fire(
                "on_train_step_end",
                CallbackContext(
                    state=global_state,
                    model=model,
                    user_state=callback_manager.user_state,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    loss_dict=loss_dict,
                    grad_norm=grad_norm,
                    skipped_iter=bool(skipped_iter),
                ),
            )

        # Advance NVIDIA DLFw Inspect step if enabled
        tensor_inspect_step_if_enabled(config.tensor_inspect)

        if config.logger.log_throughput_to_tensorboard:
            history_wct.append(time.time() - global_state.start_time)

        if should_checkpoint:
            save_checkpoint_and_time(
                global_state,
                model,
                optimizer,
                scheduler,
                num_floating_point_operations_so_far,
                checkpoint_manager,
                train_data_iterator=train_data_iterator,
                non_persistent_ckpt=False,  # TODO: implement non-persistent checkpointing
                callback_manager=callback_manager,
            )
        if should_exit:
            nvtx_range_pop(suffix=f"training_step_{nvtx_step}")
            if (
                prof_config is not None
                and global_state.train_state.step < prof_config.profile_step_end
                and (prof is not None or nsys_nvtx_context is not None)
            ):
                handle_profiling_stop(
                    prof_config,
                    prof_config.profile_step_end,
                    torch.distributed.get_rank(),
                    prof,
                    nsys_nvtx_context,
                )
            break

        # Enable forward pre-hooks after first set of forward and backward passes.
        # When running in fp16, skip all NaN iterations until steady-state loss scaling value
        # is reached.
        if global_state.train_state.step == start_iteration:
            if skipped_iter:
                # Only enable forward pre-hook after a training step has successfully run. Relevant
                # for fp16 codepath where first XX iterations are skipped until steady-state loss
                # scale value is reached.
                start_iteration = global_state.train_state.step + 1
            else:
                # Enable forward pre-hook after training step has successfully run. All subsequent
                # forward passes will use the forward pre-hook / `param_sync_func` in
                # `forward_backward_func`.
                if should_toggle_forward_pre_hook and not pre_hook_enabled:
                    enable_forward_pre_hook(model)
                    model_config.param_sync_func = param_sync_func
                    pre_hook_enabled = True
                    # Set the manual hooks here since it's not set right after the capturing.
                    if (
                        model_config.cuda_graph_impl == "transformer_engine"
                        and model_config.cuda_graph_warmup_steps == 0
                    ):
                        assert cuda_graph_helper.graphs_created(), "CUDA Graphs should have been created."
                        cuda_graph_helper.cuda_graph_set_manual_hooks()
                    # Also set manual hooks for vision encoder CUDA graphs if enabled
                    if (
                        vision_cuda_graph_helper is not None
                        and model_config.cuda_graph_warmup_steps == 0
                        and vision_cuda_graph_helper.graphs_created()
                    ):
                        vision_cuda_graph_helper.cuda_graph_set_manual_hooks()
        global_state.train_state.step += 1

        # If fsdp_manual_registration is enabled, manually register FSDP communication buffers after one training step.
        if global_state.train_state.step == start_iteration + 1 and config.ddp.use_megatron_fsdp:
            _maybe_register_fsdp_buffers(config, model)

        batch_size = dp_size * train_config.micro_batch_size * get_num_microbatches()
        global_state.train_state.consumed_train_samples += batch_size
        num_skipped_samples_in_batch = get_current_global_batch_size() - get_current_running_global_batch_size()
        if train_config.decrease_batch_size_if_needed:
            assert num_skipped_samples_in_batch >= 0
        else:
            assert num_skipped_samples_in_batch == 0
        global_state.train_state.skipped_train_samples += num_skipped_samples_in_batch

        # Resolve this step's data-parallel-global FLOPS sequence stats and fold the
        # step's FLOPS into the running total. Only known fixed-length pretraining
        # extrapolates local stats; SFT/custom batches and packed metadata request
        # one exact SUM over pure DP because lengths can differ by rank.
        flops_stats = flop_utils.resolve_global_flops_runtime_stats(
            global_state,
            data_parallel_size=dp_size,
            vp_size=config.model.virtual_pipeline_model_parallel_size,
            dp_group=data_distribution_group,
            include_vision_patch_stats=True,
            include_cross_attention_stats=hasattr(
                config.model, "_get_num_floating_point_operations_with_runtime_stats"
            ),
        )
        num_floating_point_operations_in_batch = flop_utils.num_floating_point_operations(
            config,
            batch_size=batch_size,
            seqlen_sum=flops_stats.seqlen_sum,
            seqlen_squared_sum=flops_stats.seqlen_squared_sum,
            num_vision_patches=0 if flops_stats.has_exact_vision_stats else flops_stats.num_vision_patches,
            cross_seqlen_sum=flops_stats.cross_seqlen_sum,
            cross_seqlen_product_sum=flops_stats.cross_seqlen_product_sum,
        )
        if flops_stats.has_exact_vision_stats:
            num_floating_point_operations_in_batch += flop_utils.vit_flops_from_patch_stats(
                config,
                patch_sum=flops_stats.vision_patch_sum,
                patch_squared_sum=flops_stats.vision_patch_squared_sum,
                merged_token_sum=flops_stats.vision_merged_token_sum,
            )
        global_state.train_state.floating_point_operations_so_far += num_floating_point_operations_in_batch
        num_floating_point_operations_so_far = global_state.train_state.floating_point_operations_so_far
        num_floating_point_operations_since_last_log_event += num_floating_point_operations_in_batch

        # Logging.
        if not config.logger.skip_train_metrics_log:
            if hasattr(optimizer, "is_stub_optimizer") and not optimizer.is_stub_optimizer:
                loss_scale = optimizer.get_loss_scale().item()
            else:
                loss_scale = 1.0
            params_norm = None

            if config.logger.log_params_norm:
                params_norm = calc_params_l2_norm(model, model_config, use_megatron_fsdp=config.ddp.use_megatron_fsdp)

            learning_rate = None
            decoupled_learning_rate = None
            for param_group in optimizer.param_groups:
                if len(param_group) == 0:
                    continue
                if param_group["is_decoupled_lr"]:
                    decoupled_learning_rate = param_group["lr"]
                else:
                    learning_rate = param_group["lr"]

            report_memory_flag = training_log(
                loss_dict,
                total_loss_dict,
                learning_rate,
                decoupled_learning_rate,
                loss_scale,
                report_memory_flag,
                skipped_iter,
                grad_norm,
                params_norm,
                num_zeros_in_grad,
                config,
                global_state,
                history_wct,
                model,
                pg_collection=pg_collection,
                log_max_attention_logit=log_max_attention_logit,
                loaded_iteration=start_iteration,
                # training_log recomputes seqlen/FLOPS from the (log-step) accumulators
                # itself; pass None so it uses that path (the per-step seqlen_sum is no
                # longer materialized on the hot path).
                seq_length=None,
            )

        if (
            global_state.train_state.do_valid
            and val_config.eval_interval
            and (
                val_config.start_eval_at_iter is None or global_state.train_state.step >= val_config.start_eval_at_iter
            )
            and global_state.train_state.step % val_config.eval_interval == 0
        ):
            if energy_monitor is not None:
                energy_monitor.pause()
            timers("interval-time").stop()
            if should_toggle_forward_pre_hook:
                disable_forward_pre_hook(model, optimizer=optimizer)
                pre_hook_enabled = False
            if train_config.manual_gc and train_config.manual_gc_eval:
                # Collect all objects.
                gc.collect()
            prefix = f"iteration {global_state.train_state.step}"
            timers("eval-time", log_level=0).start(barrier=True)
            evaluate_and_print_results(
                global_state,
                prefix,
                forward_step_func,
                valid_data_iterator,
                model,
                model_config,
                verbose=False,
                write_to_tensorboard=True,
                process_non_loss_data_func=process_non_loss_data_func,
                non_loss_data_func=non_loss_data_func,
                callback_manager=callback_manager,
            )
            timers("eval-time").stop()

            if train_config.manual_gc and train_config.manual_gc_eval:
                # Collect only the objects created and used in evaluation.
                gc.collect(generation=0)
            if should_toggle_forward_pre_hook:
                enable_forward_pre_hook(model)
                pre_hook_enabled = True
            timers("interval-time", log_level=0).start(barrier=True)
            if energy_monitor is not None:
                energy_monitor.resume()

        # Miscellaneous post-training-step functions (e.g., FT heartbeats, GC).
        # Some of these only happen at specific iterations.
        maybe_synchronize_training_step(config.train.train_sync_interval, global_state.train_state.step)
        num_floating_point_operations_since_last_log_event = maybe_report_stragglers(
            config.logger.log_interval,
            bool(getattr(config.straggler, "log_straggler", False)),
            straggler_timer,
            global_state.train_state.step,
            num_floating_point_operations_since_last_log_event,
        )
        maybe_check_weight_hash_across_dp_replicas(
            model,
            optimizer,
            config.train.check_weight_hash_across_dp_replicas_interval,
            global_state.train_state.step,
            should_toggle_forward_pre_hook,
        )
        nvtx_range_pop(suffix=f"training_step_{nvtx_step}")
        handle_profiling_stop(
            config.profiling,
            global_state.train_state.step,
            torch.distributed.get_rank(),
            prof,
            nsys_nvtx_context,
        )
        maybe_run_manual_gc(
            config.train.manual_gc,
            config.train.manual_gc_interval,
            global_state.train_state.step,
        )

        # Checkpoint and decide whether to exit.
        should_exit = checkpoint_and_decide_exit(
            global_state,
            model,
            optimizer,
            scheduler,
            num_floating_point_operations_so_far,
            checkpoint_manager,
            train_data_iterator,
            pg_collection=pg_collection,
            callback_manager=callback_manager,
        )
        if should_exit:
            break

    # Save final checkpoint when training completes normally and the last
    # step wasn't already persisted by the interval-based save inside
    # checkpoint_and_decide_exit.
    if not should_exit:
        ckpt_config = config.checkpoint
        if (
            ckpt_config.save
            and global_state.train_state.step != 0
            and ckpt_config.save_interval != 0
            and (ckpt_config.save_interval is None or global_state.train_state.step % ckpt_config.save_interval != 0)
        ):
            save_checkpoint_and_time(
                global_state,
                model,
                optimizer,
                scheduler,
                num_floating_point_operations_so_far,
                checkpoint_manager,
                train_data_iterator=train_data_iterator,
                callback_manager=callback_manager,
            )

    _delete_cuda_graphs(cuda_graph_helper, model, optimizer)

    # Flush TensorBoard, WandB writers and one-logger.
    writer = global_state.tensorboard_logger
    if writer:
        writer.flush()

    # Close out pre-hooks if using distributed optimizer and overlapped param gather.
    if pre_hook_enabled:
        disable_forward_pre_hook(model, optimizer=optimizer)

    # Finalize pending saves here, but leave manager termination to the outer
    # lifecycle on normal completion or the exit branch below.
    fault_tolerance.on_checkpointing_start(global_state)
    checkpoint_manager.finalize_async_saves(state=global_state, blocking=True, terminate=False)
    fault_tolerance.on_checkpointing_end(global_state=global_state, is_async_finalization=True)

    # Shutdown NVRx straggler detection if enabled
    safe_shutdown_nvrx_straggler_manager(global_state.nvrx_straggler_manager)

    if energy_monitor is not None:
        energy_monitor.lap()
        total_energy = energy_monitor.get_total()
        print_rank_0(f"Total training energy (GPU): {total_energy / 1e6} MJ")
        energy_monitor.shutdown()

    # Close NVIDIA DLFw Inspect at the end of the training loop.
    tensor_inspect_end_if_enabled(config.tensor_inspect)

    if should_fire(callback_manager, "on_train_end"):
        callback_manager.fire(
            "on_train_end",
            CallbackContext(
                state=global_state,
                model=model,
                user_state=callback_manager.user_state,
                optimizer=optimizer,
                scheduler=scheduler,
            ),
        )

    # If any exit conditions (signal handler, duration, iterations) have been reached, exit.
    if should_exit:
        checkpoint_manager.finalize_async_saves(state=global_state, blocking=True, terminate=True)
        wandb_writer = global_state.wandb_logger
        if wandb_writer:
            wandb_writer.finish()
        if global_state._comet_logger:
            global_state._comet_logger.end()
        fault_tolerance.shutdown(global_state)
        sys.exit(exit_code)


@nvtx_decorator()
def train_step(
    forward_step_func: ForwardStepCallable,
    data_iterator: Optional[Union[RerunDataIterator, list[RerunDataIterator]]],
    model: list[MegatronModule],
    optimizer: MegatronOptimizer,
    scheduler: OptimizerParamScheduler,
    global_state: GlobalState,
    pg_collection: ProcessGroupCollection,
    forward_backward_func: Callable,
    p2p_communicator: P2PCommunicator,
) -> tuple[dict[str, torch.Tensor], int, bool, bool, int, Optional[float], Optional[int]]:
    """Single training step.

    Args:
        forward_step_func: Function that performs a forward step (already wrapped if needed)
        data_iterator: Iterator over training data
        model: list of model chunks
        optimizer: Optimizer for model parameters
        scheduler: Learning rate scheduler
        global_state: Global training state
        pg_collection: Process group collection
        forward_backward_func: forward-backward function

    Returns:
        tuple containing:
        - loss_dict: Dictionary of reduced losses
        - skipped_iter: Whether the iteration was skipped (1) or not (0)
        - should_checkpoint: Whether a checkpoint should be saved
        - should_exit: Whether training should exit
        - exit_code: Exit code if should_exit is True
        - grad_norm: Gradient norm if available, None otherwise
        - num_zeros_in_grad: Number of zeros in gradient if available, None otherwise
        - max_attention_logit: Maximum attention logit if available, None otherwise
    """
    cfg: ConfigContainer = global_state.cfg
    timers = global_state.timers
    model_config = get_model_config(model[0])
    train_config = cfg.train
    optim_config = cfg.optimizer
    offload_enabled, sync_before_offload, delay_master_offload = _configure_optimizer_state_offload(
        optimizer, model_config, optim_config
    )

    rerun_state_machine = get_rerun_state_machine()
    packing_enabled = global_batch_packing_enabled(model_config)
    # The packed iterator is None on TP ranks > 0 by contract, so track the wrap with a flag.
    has_wrapped_data_iterator = False
    packed_data_iterator = None
    packed_num_microbatches = None
    rerun_data_iterator = data_iterator
    while rerun_state_machine.should_run_forward_backward(rerun_data_iterator):
        if offload_enabled and not sync_before_offload:
            optimizer.offload_optimizer_state_for_forward(offload_master=not delay_master_offload)

        # Set grad to zero.
        for model_chunk in model:
            model_chunk.zero_grad_buffer()
        optimizer.zero_grad()

        if sync_before_offload:
            # Compact LayerWise gathers read FP32 masters after the grad-buffer reset.
            # Complete only the optimizer-owned bucket groups before releasing masters.
            optimizer.ensure_master_weights_for_pre_forward_param_sync()
            optimizer.start_param_sync_for_bucket_group_subset(force_sync=True)
            optimizer.offload_optimizer_state_for_forward(offload_master=not delay_master_offload)

        _handle_mxfp8_param_buffer_copy(
            optimizer=optimizer,
            model=model,
        )

        if delay_master_offload:
            # A sibling DistributedOptimizer may reuse the grad buffer for MXFP8
            # staging. Its copy above must finish reading masters before D2H.
            optimizer.offload_optimizer_state_for_forward()

        # Handle finetuning vs pretraining data consumption
        seq_length = getattr(model_config, "seq_length", cfg.model.seq_length)  # Default for pretraining
        forward_backward_data_iterator = data_iterator  # Default for pretraining

        if packing_enabled:
            # Megatron-Core packs this step's samples into THD microbatches. Wrap once per
            # step, after the rerun state machine has observed the raw iterator, and replay
            # the packed iterator on reruns.
            if not has_wrapped_data_iterator:
                (
                    packed_data_iterator,
                    packed_num_microbatches,
                    seqlen_sum_this_global_batch,
                    seqlen_squared_sum_this_global_batch,
                ) = wrap_data_iterator_for_global_batch_packing(
                    data_iterator, model_config, get_num_microbatches(), pg_collection
                )
                has_wrapped_data_iterator = True
                rerun_data_iterator = packed_data_iterator
                global_state.global_batch_packing_num_microbatches = packed_num_microbatches
                # The scheduler already knows the data-parallel-global token statistics for this
                # step. Feed them through the per-step FLOPs accumulators: DP rank 0 contributes the
                # totals, the others zero, and the usual SUM all-reduce over the DP group recovers them.
                is_dp_rank_zero = pg_collection.dp.rank() == 0
                global_state._flops_seqlen_sum = int(seqlen_sum_this_global_batch) if is_dp_rank_zero else 0
                global_state._flops_seqlen_sq_sum = int(seqlen_squared_sum_this_global_batch) if is_dp_rank_zero else 0
                global_state._flops_requires_global_reduce = True
            forward_backward_data_iterator = packed_data_iterator
        elif cfg.dataset.dataloader_type == "batch":
            # Finetuning path to support variable-length sequences
            from megatron.bridge.data.batch_utils import prepare_finetuning_batch

            forward_backward_data_iterator, seq_length = prepare_finetuning_batch(
                data_iterator=data_iterator,
                num_microbatches=get_num_microbatches(),
                default_seq_length=getattr(model_config, "seq_length", cfg.model.seq_length),
                seq_key="tokens",
            )

        # Forward-backward pass.
        # Convert to list of iterators for virtual pipeline parallelism
        # With virtual PP, each model chunk needs independent access to the same microbatch.
        if len(model) > 1 and not packing_enabled:
            # As MLM, expects a list of iterators for virtual pipeline parallelism. One iterator per model chunk.
            # (The packing scheduler already returns one iterator per virtual stage.)
            forward_backward_data_iterator = make_data_iterator_list(
                model=model,
                data_iterator=forward_backward_data_iterator,
            )

        # [ModelOpt]: Pipeline-parallel Distillation stacks student and teacher tensors
        if not cfg.dist.use_decentralized_pg:
            adjust_tensor_shapes_fn = get_tensor_shapes_adjust_fn_for_distillation(
                model,
                seq_length=getattr(model_config, "seq_length", cfg.model.seq_length),
                micro_batch_size=train_config.micro_batch_size,
                decoder_seq_length=getattr(model_config, "seq_length", cfg.model.seq_length),
            )
        else:
            adjust_tensor_shapes_fn = None

        # Forward pass.
        losses_reduced = forward_backward_func(
            forward_step_func=forward_step_func,
            data_iterator=forward_backward_data_iterator,
            model=model,
            num_microbatches=packed_num_microbatches if packing_enabled else get_num_microbatches(),
            seq_length=seq_length,
            micro_batch_size=train_config.micro_batch_size,
            decoder_seq_length=seq_length,
            forward_only=False,
            adjust_tensor_shapes_fn=adjust_tensor_shapes_fn,
            p2p_communicator=p2p_communicator,
            pg_collection=pg_collection,
        )
    should_checkpoint, should_exit, exit_code = rerun_state_machine.should_checkpoint_and_exit()
    if should_exit:
        return {}, True, should_checkpoint, should_exit, exit_code, None, None, None

    # Empty unused memory.
    if train_config.empty_unused_memory_level >= 1:
        torch.cuda.empty_cache()

    # Update parameters.
    nvtx_range_push(suffix="optimizer_step")
    timers("optimizer", log_level=1).start(barrier=optim_config.barrier_with_L1_time)
    update_successful, grad_norm, num_zeros_in_grad = optimizer.step()

    # get max attention logit for logging and run clip_qk()
    # Part of MuonClip Optimizer step
    log_max_attention_logit = None
    qk_clip_enabled = getattr(cfg.model, "qk_clip", False)
    if qk_clip_enabled or getattr(cfg.model, "log_max_attention_logit", False):
        log_max_attention_logit = clip_qk(model, log_max_only=not qk_clip_enabled)

    timers("optimizer").stop()
    nvtx_range_pop(suffix="optimizer_step")

    # when freezing sub-models we may have a mixture of successful and unsucessful ranks,
    # so we must gather across mp ranks
    if train_config.check_optimizer_step_success:
        update_successful = logical_and_across_model_parallel_group(update_successful, mp_group=pg_collection.mp)

    # grad_norm and num_zeros_in_grad will be None on ranks without trainable params,
    # so we must gather across mp ranks
    if not train_config.skip_sync_grad_norm_across_mp:
        grad_norm = reduce_max_stat_across_model_parallel_group(grad_norm, mp_group=pg_collection.mp)

    if optim_config.log_num_zeros_in_grad:
        num_zeros_in_grad = reduce_max_stat_across_model_parallel_group(num_zeros_in_grad, mp_group=pg_collection.mp)

    # Update learning rate.
    if update_successful:
        increment = get_num_microbatches() * train_config.micro_batch_size * cfg.data_parallel_size
        scheduler.step(increment=increment)
        skipped_iter = 0
    else:
        skipped_iter = 1

    # Empty unused memory.
    if train_config.empty_unused_memory_level >= 2:
        torch.cuda.empty_cache()

    pp_last_stage = None
    if p2p_communicator is not None:
        pp_last_stage = p2p_communicator.is_pp_last_stage
    else:
        pp_last_stage = is_pp_last_stage(pg_collection.pp)
    if pp_last_stage:
        # Average loss across microbatches.
        loss_reduced = {}

        # Tracks whether any key saw an empty global token count this step. Kept on
        # device so the hot path stays free of a host sync; read at log_interval.
        zero_token_step = None

        for key in losses_reduced[0].keys():
            val = [x[key].view(-1) for x in losses_reduced]
            if val[0].numel() == 2:
                # there is one dict per microbatch. in new reporting, we average
                # over the total number of tokens across the global batch.
                val = torch.vstack(val).sum(dim=0)
                dp_cp_group = get_data_distribution_group(pg_collection, cfg.model, with_context_parallel=True)
                torch.distributed.all_reduce(val, group=dp_cp_group)
                is_empty = val[1] == 0
                zero_token_step = is_empty if zero_token_step is None else zero_token_step | is_empty
                loss_reduced[key] = torch.where(val[1] > 0, val[0] / val[1], torch.zeros_like(val[0]))
            elif val[0].numel() == 1:
                # legacy behavior, we average over the number of microbatches
                val = torch.cat(val).mean()
                loss_reduced[key] = val
            else:
                raise ValueError(f"Invalid value shape: {val[0].shape} for key {key}")

        if zero_token_step is not None:
            accumulate_zero_token_step(global_state, zero_token_step)

        return (
            loss_reduced,
            skipped_iter,
            should_checkpoint,
            should_exit,
            exit_code,
            grad_norm,
            num_zeros_in_grad,
            log_max_attention_logit,
        )
    return (
        {},
        skipped_iter,
        should_checkpoint,
        should_exit,
        exit_code,
        grad_norm,
        num_zeros_in_grad,
        log_max_attention_logit,
    )


def maybe_synchronize_training_step(train_sync_interval: Optional[int], iteration: int) -> None:
    """Synchronizes CUDA streams when the configured interval is reached.

    Args:
        train_sync_interval: Number of iterations between synchronizations; ``None`` disables it.
        iteration: Zero-based training iteration counter.
    """

    if train_sync_interval and iteration % train_sync_interval == 0:
        torch.cuda.synchronize()


def maybe_report_stragglers(
    log_interval: int,
    log_straggler: bool,
    straggler_timer: Any,
    iteration: int,
    num_floating_point_operations_since_last_log_event: float,
) -> float:
    """Reports straggler metrics if logging is enabled.

    Args:
        log_interval: Iteration interval for logging.
        log_straggler: Whether straggler logging is enabled.
        straggler_timer: Timer utility used to record straggler metrics.
        iteration: Zero-based training iteration counter.
        num_floating_point_operations_since_last_log_event: FLOPs accumulated since the last
            logging event.

    Returns:
        float: Updated FLOP counter, reset to ``0.0`` when a report is emitted; otherwise the
        original value.
    """

    if log_straggler and log_interval:
        if iteration % log_interval == 0:
            straggler_timer.report(
                num_floating_point_operations_since_last_log_event,
                log_interval,
            )
            return 0.0
    return num_floating_point_operations_since_last_log_event


def maybe_check_weight_hash_across_dp_replicas(
    model: list[MegatronModule],
    optimizer: Optional[MegatronOptimizer],
    check_weight_hash_across_dp_replicas_interval: Optional[int],
    iteration: int,
    should_toggle_forward_pre_hook: bool,
) -> None:
    """Verifies weight hashes across data-parallel replicas when requested.

    Args:
        model: List of model chunks to validate.
        optimizer: Optimizer used to stage params before disabling the pre-hook.
        check_weight_hash_across_dp_replicas_interval: Interval at which to verify; ``None`` to skip.
        iteration: Zero-based training iteration counter.
        should_toggle_forward_pre_hook: Whether the pre-hook must be disabled during the check.
    """

    interval = check_weight_hash_across_dp_replicas_interval
    if interval is None or iteration % interval != 0:
        return

    if should_toggle_forward_pre_hook:
        disable_forward_pre_hook(model, optimizer=optimizer)
    assert check_param_hashes_across_dp_replicas(model, cross_check=True), (
        "Parameter hashes not matching across DP replicas"
    )
    torch.distributed.barrier()
    print_rank_0(f">>> Weight hashes match after {iteration} iterations...")
    if should_toggle_forward_pre_hook:
        enable_forward_pre_hook(model)


def maybe_run_manual_gc(manual_gc_enabled: bool, manual_gc_interval: int, iteration: int) -> None:
    """Runs manual garbage collection according to the configured interval.

    Args:
        manual_gc_enabled: Whether manual garbage collection is enabled.
        manual_gc_interval: Number of iterations between collections; ``0`` disables periodic runs.
        iteration: Zero-based training iteration counter.
    """

    if manual_gc_enabled and manual_gc_interval != 0:
        if iteration % manual_gc_interval == 0:
            gc.collect()


def should_disable_forward_pre_hook(
    use_megatron_fsdp: bool, use_distributed_optimizer: bool, overlap_param_gather: bool
) -> bool:
    """Determine if forward pre-hooks should be disabled during checkpointing.

    Forward pre-hooks need to be disabled during checkpoint saving when using
    distributed optimizer with overlapped parameter gathering

    Args:
        use_megatron_fsdp: Whether Megatron FSDP is enabled.
        use_distributed_optimizer: Whether distributed optimizer is enabled.
        overlap_param_gather: Whether parameter gathering is overlapped.

    Returns:
        True if forward pre-hooks should be disabled, False otherwise.

    Note:
        This is needed to prevent autograd issues during checkpoint saving
        when using distributed optimizer with parameter gathering overlap.
    """
    return not use_megatron_fsdp and use_distributed_optimizer and overlap_param_gather


def enable_forward_pre_hook(model: list[DDP]) -> None:
    """Enable forward pre-hook for all model chunks.

    Args:
        model: list of model chunks wrapped in DDP
    """
    for model_chunk in model:
        assert isinstance(model_chunk, DDP)
        model_chunk.enable_forward_pre_hook()


def disable_forward_pre_hook(
    model: list[DDP], optimizer: Optional[MegatronOptimizer] = None, param_sync: bool = True
) -> None:
    """Disable forward pre-hook for all model chunks.

    Args:
        model: list of model chunks wrapped in DDP
        optimizer: Optional optimizer used to stage params before forced sync.
        param_sync: Whether to synchronize parameters across model chunks
    """
    if param_sync and optimizer is not None:
        optimizer.prepare_model_params_for_param_sync()
    for model_chunk in model:
        assert isinstance(model_chunk, DDP)
        model_chunk.disable_forward_pre_hook(param_sync=param_sync)


def force_param_sync(model: list[MegatronModule], optimizer: Optional[MegatronOptimizer] = None) -> None:
    """Force parameter synchronization for all model chunks.

    Args:
        model: Model chunks implementing start_param_sync, directly or through a wrapper.
        optimizer: Optional optimizer used to stage params before forced sync.
    """
    if optimizer is not None:
        optimizer.prepare_model_params_for_param_sync()
    for model_chunk in model:
        model_chunk.start_param_sync(force_sync=True)


def get_start_time_from_progress_log(cfg: ConfigContainer) -> tuple[datetime, float]:
    """
    Gets start time of earliest job with same world size. Also returns the number
    of floating-point operations completed in last saved checkpoint.
    """
    assert cfg.checkpoint.save is not None
    progress_log_filename = os.path.join(cfg.checkpoint.save, "progress.txt")

    # start_time is time when job with same world size started.
    # start_num_floating_point_operations is the number of floating-point operations
    # completed when this job started.
    # latest_num_floating_point_operations is the number of floating-point operations
    # completed in most recent saved checkpoint.
    start_time = None
    start_num_floating_point_operations = None
    latest_num_floating_point_operations = 0
    latest_num_floating_point_operations_uncommitted = None

    def _get_field(string, type):
        return type(string.split(": ")[1])

    with open(progress_log_filename, "r") as f:
        for line in f:
            line = line.strip()
            line_tokens = line.split("\t")
            world_size_in_line = _get_field(line_tokens[2], int)
            if line_tokens[3] == "Saved checkpoint":
                latest_num_floating_point_operations = _get_field(line_tokens[7], float)
            elif line_tokens[3] == "Saving async checkpoint":
                latest_num_floating_point_operations_uncommitted = _get_field(line_tokens[7], float)
            elif line_tokens[3] == "Saved async checkpoint":
                if latest_num_floating_point_operations_uncommitted is not None:
                    latest_num_floating_point_operations = latest_num_floating_point_operations_uncommitted
                    latest_num_floating_point_operations_uncommitted = None
            if world_size_in_line != get_world_size_safe():
                # Re-start search if we see a different world size.
                start_time = None
                start_num_floating_point_operations = None
                continue
            if line_tokens[3] == "Starting job":
                if start_time is None:
                    start_time = line_tokens[0]
                    start_num_floating_point_operations = latest_num_floating_point_operations
    assert start_time is not None and start_num_floating_point_operations is not None, (
        "Should have seen at least one 'Starting job' entry with same world_size"
    )
    return datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S"), start_num_floating_point_operations


def compute_throughputs_and_append_to_progress_log(
    state: GlobalState, num_floating_point_operations_so_far: float
) -> None:
    """Computes job and cumulative throughputs and appends to progress log.

    Calculates Model TFLOP/s/GPU based on floating-point operations and elapsed time.
    Appends the computed throughputs, total FLOPs, and processed tokens to the
    progress log file.

    Args:
        state: The GlobalState object.
        num_floating_point_operations_so_far: Total floating-point operations completed.
    """
    if state.cfg.checkpoint.save is None:
        return

    # Compute job throughput.
    # num_floating_point_operations_so_far keeps track of floating-point operations
    # completed at the start of job.
    job_throughput = (num_floating_point_operations_so_far - state.train_state.floating_point_operations_so_far) / (
        (time.time() - state.start_time) * 10**12 * get_world_size_safe()
    )

    # Compute cumulative throughput since jobs of this world size were launched.
    # `get_start_time_from_progress_log` returns start time and number of floating-point
    # operations of first job of this world size.
    start_time, start_num_floating_point_operations = get_start_time_from_progress_log(state.cfg)
    elapsed_time = (datetime.now() - start_time).total_seconds()
    cumulative_throughput = (num_floating_point_operations_so_far - start_num_floating_point_operations) / (
        elapsed_time * 10**12 * get_world_size_safe()
    )

    tokens_so_far = state.train_state.consumed_train_samples * state.cfg.model.seq_length
    saved_ckpt_prefix = "Saving async checkpoint" if state.cfg.checkpoint.async_save else "Saved checkpoint"
    append_to_progress_log(
        state.cfg.checkpoint.save,
        f"{saved_ckpt_prefix}\tIteration: {state.train_state.step}\t"
        f"Job throughput: {job_throughput:.1f} MODEL_TFLOP/s/GPU\t"
        f"Cumulative throughput: {cumulative_throughput:.1f} MODEL_TFLOP/s/GPU\t"
        f"Floating-point operations: {num_floating_point_operations_so_far:.2e}\t"
        f"Tokens (in billions): {tokens_so_far / 10**9:.2f}",
    )


def save_checkpoint_and_time(
    state: GlobalState,
    model: list[MegatronModule],
    optimizer: MegatronOptimizer,
    opt_param_scheduler: OptimizerParamScheduler,
    num_floating_point_operations_so_far: float,
    checkpoint_manager: CheckpointManager,
    non_persistent_ckpt: bool = False,
    train_data_iterator: Optional[Union[RerunDataIterator, list[RerunDataIterator]]] = None,
    pg_collection: Optional[ProcessGroupCollection] = None,
    callback_manager: Optional[CallbackManager] = None,
    module_name: str | None = None,
) -> None:
    """Saves a checkpoint and logs the timing.

    Wraps the checkpoint manager's save method with timers and forces parameter
    synchronization when using distributed optimizer with overlapped parameter
    gather to ensure checkpoint correctness.

    Args:
        state: The global state object.
        model: list of model chunks (MegatronModule instances).
        optimizer: The optimizer instance.
        opt_param_scheduler: The optimizer parameter scheduler instance.
        num_floating_point_operations_so_far: Cumulative Model TFLOPs up to this point.
        checkpoint_manager: The checkpoint manager for save operations.
        non_persistent_ckpt: Flag indicating if this is a non-persistent
                             (local) checkpoint. Defaults to False.
        train_data_iterator: Optional training data iterator to save its state.
        pg_collection: Optional process group collection for MegatronMIMO topologies.
                       When None, save_checkpoint falls back to model-attached PGs.
    """
    timers = state.timers
    energy_monitor = state.energy_monitor

    # Stop timer to get accurate train interval time and exclude checkpointing duration
    timers("interval-time").stop()

    # Pause energy monitor
    if energy_monitor is not None:
        energy_monitor.pause()

    # Extra barrier is added to make sure all ranks report the max time.
    timer_key = "save-checkpoint-non-persistent" if non_persistent_ckpt else "save-checkpoint"
    timers(timer_key, log_level=0).start(barrier=True)

    should_force_param_sync = should_disable_forward_pre_hook(
        state.cfg.ddp.use_megatron_fsdp,
        uses_distributed_optimizer(state.cfg.optimizer),
        state.cfg.ddp.overlap_param_gather,
    )
    if should_force_param_sync:
        force_param_sync(model, optimizer=optimizer)

    # Free overlap param-gather buffers and release cached GPU memory so
    # that the async checkpoint worker process has enough GPU headroom for
    # D2H tensor transfers.
    for model_chunk in model:
        if hasattr(model_chunk, "free_overlap_buffers"):
            model_chunk.free_overlap_buffers()
    torch.cuda.empty_cache()

    checkpoint_manager.save(
        CheckpointSaveContext(
            state=state,
            model=model,
            optimizer=optimizer,
            opt_param_scheduler=opt_param_scheduler,
            num_floating_point_operations_so_far=int(num_floating_point_operations_so_far),
            train_data_iterator=train_data_iterator,
            non_persistent_ckpt=non_persistent_ckpt,
            pg_collection=pg_collection,
            module_name=module_name,
        ),
        callback_manager,
    )
    if getattr(state.cfg.model, "fp8", None) is not None:
        # Run garbage collection after checkpoint saving to free memory from
        # dequantized bf16 tensors that were temporarily created during fp8
        # model checkpoint saving.
        gc.collect()
    timers(timer_key).stop(barrier=True)
    timers.log([timer_key])

    if state.cfg.logger.log_progress and not non_persistent_ckpt:
        compute_throughputs_and_append_to_progress_log(state, num_floating_point_operations_so_far)

    # Recover timing
    if energy_monitor is not None:
        energy_monitor.resume()
    timers("interval-time", log_level=0).start(barrier=True)


def checkpoint_and_decide_exit(
    state: GlobalState,
    model: list[MegatronModule],
    optimizer: MegatronOptimizer,
    opt_param_scheduler: OptimizerParamScheduler,
    num_floating_point_operations_so_far: float,
    checkpoint_manager: CheckpointManager,
    train_data_iterator: Optional[Union[RerunDataIterator, list[RerunDataIterator]]],
    pg_collection: Optional[ProcessGroupCollection] = None,
    callback_manager: Optional[CallbackManager] = None,
    module_name: str | None = None,
) -> bool:
    """Handles checkpointing decisions and determines if training should exit.

    Checks various conditions for saving a checkpoint (signal received, interval,
    duration) and determines if the training loop should terminate based on exit
    conditions (signal, duration, iteration interval).

    Args:
        state: The global state object.
        model: list of model chunks (MegatronModule instances).
        optimizer: The optimizer instance.
        opt_param_scheduler: The optimizer parameter scheduler instance.
        num_floating_point_operations_so_far: Cumulative TFLOPs up to this point.
        checkpoint_manager: The checkpoint manager for save operations.
        train_data_iterator: Optional training data iterator to save its state.
        pg_collection: Optional process group collection for MegatronMIMO topologies.
                       When None, save_checkpoint falls back to model-attached PGs.

    Returns:
        True if the training loop should exit, False otherwise.
    """
    saved_checkpoint = False

    # Exit based on signal handler.
    if state.cfg.train.exit_signal_handler:
        signal_handler = state.signal_handler
        if any(signal_handler.signals_received()):
            if state.cfg.checkpoint.save:
                save_checkpoint_and_time(
                    state,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    num_floating_point_operations_so_far,
                    checkpoint_manager,
                    train_data_iterator=train_data_iterator,
                    pg_collection=pg_collection,
                    callback_manager=callback_manager,
                    module_name=module_name,
                )
            end_active_mlflow_run("KILLED")
            barrier_and_log("exiting program after receiving SIGTERM.")

            return True

    # Regular save (persistent and non-persistent).
    if (
        state.cfg.checkpoint.save
        and state.cfg.checkpoint.save_interval
        and state.train_state.step % state.cfg.checkpoint.save_interval == 0
    ):
        save_checkpoint_and_time(
            state,
            model,
            optimizer,
            opt_param_scheduler,
            num_floating_point_operations_so_far,
            checkpoint_manager,
            train_data_iterator=train_data_iterator,
            pg_collection=pg_collection,
            callback_manager=callback_manager,
            module_name=module_name,
        )
        saved_checkpoint = True

    elif (
        state.cfg.checkpoint.save
        and state.cfg.checkpoint.non_persistent_save_interval
        and state.train_state.step % state.cfg.checkpoint.non_persistent_save_interval == 0
    ):
        save_checkpoint_and_time(
            state,
            model,
            optimizer,
            opt_param_scheduler,
            num_floating_point_operations_so_far,
            checkpoint_manager,
            non_persistent_ckpt=True,
            train_data_iterator=train_data_iterator,
            pg_collection=pg_collection,
            callback_manager=callback_manager,
            module_name=module_name,
        )
        saved_checkpoint = state.cfg.checkpoint.non_persistent_ckpt_type == "global"

    # Exit based on duration.
    if state.cfg.train.exit_duration_in_mins:
        train_time = (time.time() - state.start_time) / 60.0
        done_cuda = torch.tensor([train_time > state.cfg.train.exit_duration_in_mins], dtype=torch.int, device="cuda")
        torch.distributed.all_reduce(done_cuda, op=torch.distributed.ReduceOp.MAX)
        done = done_cuda.item()
        if done:
            if state.cfg.checkpoint.save and not saved_checkpoint:
                save_checkpoint_and_time(
                    state,
                    model,
                    optimizer,
                    opt_param_scheduler,
                    num_floating_point_operations_so_far,
                    checkpoint_manager,
                    train_data_iterator=train_data_iterator,
                    pg_collection=pg_collection,
                    callback_manager=callback_manager,
                    module_name=module_name,
                )
            barrier_and_log(f"exiting program after {train_time} minutes")

            return True

    # Exit based on iterations.
    if state.cfg.train.exit_interval and state.train_state.step % state.cfg.train.exit_interval == 0:
        if state.cfg.checkpoint.save and not saved_checkpoint:
            save_checkpoint_and_time(
                state,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpoint_manager,
                train_data_iterator=train_data_iterator,
                pg_collection=pg_collection,
                callback_manager=callback_manager,
                module_name=module_name,
            )
        barrier_and_log(f"exiting program at iteration {state.train_state.step}")

        return True

    # Exit based on NVRx straggler detection
    if check_nvrx_straggler_detection(state.nvrx_straggler_manager):
        if state.cfg.checkpoint.save is not None and not saved_checkpoint:
            save_checkpoint_and_time(
                state,
                model,
                optimizer,
                opt_param_scheduler,
                num_floating_point_operations_so_far,
                checkpoint_manager,
                train_data_iterator=train_data_iterator,
                pg_collection=pg_collection,
                callback_manager=callback_manager,
                module_name=module_name,
            )
        barrier_and_log("Exiting program due to straggler detection.")
        return True

    return False


def _finish_train(global_state: GlobalState, checkpoint_manager: CheckpointManager):
    """Cleanup function called at the end of training.

    Args:
        global_state: The global training state.
        checkpoint_manager: The checkpoint manager for finalizing async saves.
    """
    # Shutdown NVRx straggler detection if enabled
    safe_shutdown_nvrx_straggler_manager(global_state.nvrx_straggler_manager)

    fault_tolerance.on_checkpointing_start(global_state)
    checkpoint_manager.finalize_async_saves(state=global_state, blocking=True, terminate=True)
    fault_tolerance.on_checkpointing_end(global_state=global_state, is_async_finalization=True)
    fault_tolerance.shutdown(global_state)

    if global_state.wandb_logger:
        global_state.wandb_logger.finish()

    if global_state._comet_logger:
        global_state._comet_logger.end()

    _delete_cuda_graphs(None)
    if global_state._signal_handler is not None:
        global_state._signal_handler.release()
        global_state._signal_handler = None
    destroy_global_state()


def _resolve_reads_batch_on_skip(forward_step_func: ForwardStepCallable) -> ReadsBatchOnSkip | None:
    """Return the forward step's ``reads_batch_on_skip`` policy, looking through ``functools.partial``.

    See ``ReadsBatchOnSkip`` for the lookup order.
    """
    step = forward_step_func
    while getattr(step, "reads_batch_on_skip", None) is None and isinstance(step, functools.partial):
        step = step.func
    return getattr(step, "reads_batch_on_skip", None)


def _should_skip_and_handle_iteration(
    global_state: GlobalState,
    train_data_iterator: Optional[Union[RerunDataIterator, list[RerunDataIterator]]],
    pg_collection: ProcessGroupCollection,
    *,
    reads_batch_on_skip: ReadsBatchOnSkip | None = None,
) -> bool:
    """Check if the current iteration should be skipped and handle it if so.

    This function checks if the current training step is in the iterations_to_skip list,
    and if so, performs a dummy training step to consume data and update counters.

    Args:
        global_state: Global state containing training state and configuration
        train_data_iterator: Iterator over training data
        pg_collection: Process groups of this rank
        reads_batch_on_skip: The forward step's ``reads_batch_on_skip`` policy, if it has one

    Returns:
        bool: True if the iteration was skipped, False otherwise
    """
    cfg = global_state.cfg
    if (global_state.train_state.step + 1) not in cfg.train.iterations_to_skip:
        return False

    _check_skip_can_advance_train_data_iterator(
        cfg, train_data_iterator, pg_collection, reads_batch_on_skip=reads_batch_on_skip
    )
    # Perform dummy train step to fast forward train_data_iterator
    _dummy_train_step(global_state, train_data_iterator, pg_collection, reads_batch_on_skip=reads_batch_on_skip)

    # Update step and sample counters
    global_state.train_state.step += 1
    dp_size = get_data_distribution_group(pg_collection, cfg.model).size()
    batch_size = dp_size * cfg.train.micro_batch_size * get_num_microbatches()
    global_state.train_state.consumed_train_samples += batch_size
    global_state.train_state.skipped_train_samples += batch_size

    return True


def _dummy_train_step(
    global_state: GlobalState,
    train_data_iterator: Optional[Union[RerunDataIterator, list[RerunDataIterator]]],
    pg_collection: ProcessGroupCollection,
    *,
    reads_batch_on_skip: ReadsBatchOnSkip | None = None,
) -> None:
    """Single dummy training step to fast forward train_data_iterator.

    This function consumes data from the iterator without performing any actual computation,
    effectively skipping the iteration while maintaining data iterator consistency. The rank reads
    what a real iteration would read from the iterator (see ``_num_batches_read_on_skip``).

    Args:
        global_state: Global state containing configuration
        train_data_iterator: Iterator over training data
        pg_collection: Process groups of this rank
        reads_batch_on_skip: The forward step's ``reads_batch_on_skip`` policy, if it has one
    """
    cfg = global_state.cfg
    rerun_state_machine = get_rerun_state_machine()

    while rerun_state_machine.should_run_forward_backward(train_data_iterator):
        num_batches = _num_batches_read_on_skip(cfg, pg_collection, reads_batch_on_skip)
        if train_data_iterator is not None:
            for _ in range(num_batches):
                _ = next(train_data_iterator)


def _num_batches_read_on_skip(
    cfg: ConfigContainer,
    pg_collection: ProcessGroupCollection,
    reads_batch_on_skip: ReadsBatchOnSkip | None,
) -> int:
    """Return how many batches this rank reads from its training data iterator on a skipped iteration.

    1. Global-batch packing: TP rank 0 of the first/last pipeline stage reads ``num_microbatches``
       samples for the packing scheduler.
    2. ``dataloader_type="batch"``: every rank with an iterator reads one global batch, as
       ``train_step`` does through ``prepare_finetuning_batch`` before the forward step runs.
    3. Otherwise the forward step reads micro-batches itself. ``reads_batch_on_skip`` says whether
       it does on this rank for steps that define it; without it the first and last pipeline
       stages read. A reading rank reads ``num_microbatches`` batches.
    """
    pp_group = pg_collection.pp
    if global_batch_packing_enabled(cfg.model):
        # PP > 1 is rejected in validation, so the first and last stages are this rank.
        reads = pg_collection.tp.rank() == 0 and (is_pp_first_stage(pp_group) or is_pp_last_stage(pp_group))
        return get_num_microbatches() if reads else 0
    if cfg.dataset.dataloader_type == "batch":
        # The training loop reads the global batch on every rank, whatever the stage needs from it.
        return 1
    if reads_batch_on_skip is not None:
        reads = reads_batch_on_skip(cfg, pg_collection)
    else:
        reads = is_pp_first_stage(pp_group) or is_pp_last_stage(pp_group)
    return get_num_microbatches() if reads else 0


def _check_skip_can_advance_train_data_iterator(
    cfg: ConfigContainer,
    train_data_iterator: Optional[Union[RerunDataIterator, list[RerunDataIterator]]],
    pg_collection: ProcessGroupCollection,
    *,
    reads_batch_on_skip: ReadsBatchOnSkip | None,
) -> None:
    """Reject, on every training rank at once, a skipped iteration that a rank cannot perform.

    A skipped iteration reads from one training data iterator. It cannot advance a caller-supplied
    list of per-model-chunk iterators, because it does not know how many batches each chunk would
    read. Every rank reaches the same skipped iteration, reports whether it would read while holding
    such a list, and all ranks raise if any does, before any of them reads a batch or updates the
    skip counters.

    Raises:
        ValueError: If any rank would have to advance a list of per-model-chunk iterators.
    """
    unsupported = (
        isinstance(train_data_iterator, list)
        and _num_batches_read_on_skip(cfg, pg_collection, reads_batch_on_skip) > 0
    )
    if torch.distributed.is_initialized():
        # Every rank runs this loop, and some ranks may hold no iterator at all.
        device = "cuda" if torch.distributed.get_backend() == "nccl" else "cpu"
        unsupported_anywhere = torch.tensor([int(unsupported)], dtype=torch.int, device=device)
        torch.distributed.all_reduce(unsupported_anywhere, op=torch.distributed.ReduceOp.MAX)
        unsupported = bool(unsupported_anywhere.item())
    if unsupported:
        raise ValueError(
            "train.iterations_to_skip does not support a list of per-model-chunk training data iterators on a "
            "rank that reads batches. Pass one training data iterator, which Bridge shares between the model "
            "chunks, or remove the iterations from train.iterations_to_skip."
        )


def _configure_optimizer_state_offload(
    optimizer: MegatronOptimizer, model_config: Any, optimizer_config: Any
) -> tuple[bool, bool, bool]:
    """Wire Core's chunked state lifecycle while preserving the gradient finalizer.

    Returns whether offload is enabled, whether an explicit parameter gather must
    precede it, and whether MXFP8 staging must precede master-weight offload.
    Core versions without this optional feature keep the ordinary training path.
    """
    enabled = bool(
        getattr(optimizer_config, "chunked_optimizer_state_offload", False)
        and getattr(optimizer_config, "optimizer_state_offload_fraction", 1.0) > 0.0
    )
    if not enabled:
        return False, False, False

    sync_before_offload = optimizer.optimizer_state_offload_requires_pre_forward_param_sync()
    delay_master_offload = bool(
        optimizer_config.reuse_grad_buf_for_mxfp8_param_ag and optimizer_config.overlap_param_gather
    )
    finalizer = getattr(model_config, "finalize_model_grads_func", None)
    if getattr(finalizer, "_chunked_optimizer_state_offload_wrapped_optimizer", None) is not optimizer:
        base_finalizer = getattr(finalizer, "_chunked_optimizer_state_offload_base_finalize_model_grads_func", None)
        if base_finalizer is None:
            base_finalizer = finalizer or finalize_model_grads

        def finalize_with_state_reload(*args: Any, **kwargs: Any) -> Any:
            optimizer.prefetch_optimizer_state_for_gradient_finalization()
            return base_finalizer(*args, **kwargs)

        setattr(finalize_with_state_reload, "_chunked_optimizer_state_offload_wrapped_optimizer", optimizer)
        setattr(
            finalize_with_state_reload,
            "_chunked_optimizer_state_offload_base_finalize_model_grads_func",
            base_finalizer,
        )
        model_config.finalize_model_grads_func = finalize_with_state_reload
    return True, sync_before_offload, delay_master_offload


def _handle_mxfp8_param_buffer_copy(
    optimizer: MegatronOptimizer,
    model: list[MegatronModule],
) -> None:
    """Copy main params to param buffer for mxfp8 with grad buffer reuse.

    For mxfp8_param with reuse_grad_buf_for_mxfp8_param_ag and dp_ag_overlap,
    we need to call _copy_main_params_to_param_buffer() after the grad buffer
    is zeroed because param and grad buffer are shared.

    However, we should skip this on the first iteration when forward_pre_hook is disabled,
    because:
    1. A fresh run's first-iteration params are already in param.data from initialization.
    2. Without forward_pre_hook, finish_param_sync() won't be called to zero the grad buffer,
       so the main grads will be polluted by the main params.

    Exception: when a full-iteration CUDA graph has been captured, the all-gather
    and subsequent param_data zero are baked into the graph and replay
    unconditionally. We must populate param_data so the replayed AG gathers
    correct weights, even when forward pre-hooks are disabled (first iteration).

    Args:
        optimizer: The MegatronOptimizer instance
        model: List of model chunks (MegatronModule instances)
    """
    eligible_optimizers = [
        child
        for child in getattr(optimizer, "chained_optimizers", [optimizer])
        if isinstance(child, DistributedOptimizer)
        and child.ddp_config.reuse_grad_buf_for_mxfp8_param_ag
        and child.ddp_config.overlap_param_gather
    ]
    if not eligible_optimizers:
        return
    forward_pre_hook_enabled = bool(model[0].remove_forward_pre_hook_handles)
    full_cg_captured = FullCudaGraphWrapper.cuda_graph.get("training") is not None
    if forward_pre_hook_enabled or full_cg_captured:
        for child in eligible_optimizers:
            child._copy_main_params_to_param_buffer()


def _delete_local_cuda_graph_runners(model: list[MegatronModule]) -> None:
    torch.cuda.synchronize()
    for model_chunk in model:
        for module in model_chunk.modules():
            if isinstance(module, CudaGraphManager):
                for runner in module.cudagraph_runners:
                    runner.fwd_graph = None
                    runner.bwd_graph = None
                    runner.mempool = None
                module.cudagraph_runners.clear()
                module.custom_cudagraphs_lookup_table.clear()


def _release_cuda_graph_references(optimizer: MegatronOptimizer | None) -> None:
    """Release full-iteration graph references without synchronizing CUDA."""
    # MCore's gradient-conversion graph retains the forward/backward graph and
    # its NCCL buffers independently of FullCudaGraphWrapper's global handles.
    pending = [optimizer]
    while pending:
        opt = pending.pop()
        if hasattr(opt, "_cudagraphed_grad_copy"):
            opt._cudagraphed_grad_copy = None
        # Layer-wise optimizers can themselves be children of ChainedOptimizer.
        pending.extend(getattr(opt, "chained_optimizers", []))

    # Explicitly delete full CUDA graphs because of
    # https://github.com/pytorch/pytorch/issues/115388#issuecomment-3009880966
    for stage in ("training", "validation"):
        if stage in FullCudaGraphWrapper.cuda_graph:
            del FullCudaGraphWrapper.cuda_graph[stage]
        FullCudaGraphWrapper.cuda_graph[stage] = None
        FullCudaGraphWrapper.result[stage] = None
        FullCudaGraphWrapper.curr_iteration[stage] = 0

    # Explicitly delete optimizer CUDA graph
    if HAS_OPTIMIZER_CUDA_GRAPH:
        if OptimizerCudaGraphWrapper.cuda_graph is not None:
            del OptimizerCudaGraphWrapper.cuda_graph
        OptimizerCudaGraphWrapper.cuda_graph = None
        OptimizerCudaGraphWrapper.result = None
        OptimizerCudaGraphWrapper.curr_iteration = 0


def _delete_cuda_graphs(
    cuda_graph_helper: TECudaGraphHelper | None,
    model: list[MegatronModule] | None = None,
    optimizer: MegatronOptimizer | None = None,
):
    """
    Delete the CUDA graph object as they hold a reference to the some of the nccl buffers, thus blocking the
    process-destory (torch.dist.destroy_process_group()) at the end of the training loop.

    TODO: Move this method to MCore.

    Args:
        cuda_graph_helper: The TECudaGraphHelper object.
        model: The list of model chunks (MegatronModule instances).
        optimizer: Optimizer whose gradient conversion may retain the training graph.
    """

    print_rank_0("Deleting CUDA graphs")

    _release_cuda_graph_references(optimizer)

    # Cleanup CUDA graphs object for partial Cuda-graphs (implemented in TransformerEngine).
    # Guard on graphs_created(): with TE-scoped graphs (e.g. cuda_graph_scope="attn") the helper
    # may finish its capture phase without actually producing any graphs, in which case
    # delete_cuda_graphs() asserts. Mirrors the guard in upstream mcore training.py.
    if cuda_graph_helper is not None and cuda_graph_helper.graphs_created():
        cuda_graph_helper.delete_cuda_graphs()

    # Cleanup per-layer CUDA graphs owned by MCore CudaGraphManager (cuda_graph_impl="local").
    # TODO: Ideally, we should fix the delete_cuda_graphs() in MCore to maintain the recorded runners and clean them up properly.
    if model is not None:
        _delete_local_cuda_graph_runners(model)
    delete_local_cuda_graphs()

    # Run GC to collect the freshed object
    gc.collect()


def _maybe_register_fsdp_buffers(
    config: ConfigContainer,
    model: list[MegatronModule],
) -> None:
    """Manually register FSDP communication buffers if enabled."""
    # If fsdp_manual_registration is enabled, manually register FSDP communication buffers after one training step.
    if (
        config.ddp.use_megatron_fsdp
        and hasattr(config.ddp, "fsdp_manual_registration")
        and config.ddp.fsdp_manual_registration
    ):
        print_rank_0("[Megatron-FSDP] Registering FSDP communication buffers manually")
        for model_chunk in model:
            if isinstance(model_chunk, (FullyShardedDataParallelV1, FullyShardedDataParallelV2)) and getattr(
                model_chunk.ddp_config, "fsdp_manual_registration", False
            ):
                fsdp_param_and_grad_buffer = getattr(model_chunk, "param_and_grad_buffer", None)
                if fsdp_param_and_grad_buffer is not None:
                    fsdp_param_and_grad_buffer.manual_buffer_registration()
        print_rank_0("[Megatron-FSDP] Buffer registered")
