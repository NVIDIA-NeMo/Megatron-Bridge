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

import dataclasses
import datetime
import inspect
import os
import time
import warnings
from copy import copy
from typing import Callable, Optional

import torch
import torch.distributed
import torch.nn.functional as F
from megatron.core import parallel_state, tensor_parallel, tuning
from megatron.core.datasets.utils import compile_helpers
from megatron.core.fusions.fused_bias_dropout import bias_dropout_add_fused_train
from megatron.core.fusions.fused_bias_gelu import bias_gelu
from megatron.core.fusions.fused_bias_swiglu import bias_swiglu
from megatron.core.hyper_comm_grid import HyperCommGrid
from megatron.core.num_microbatches_calculator import (
    destroy_num_microbatches_calculator,
    init_num_microbatches_calculator,
)
from megatron.core.pipeline_parallel.multimodule_communicator import MultiModulePipelineCommunicator
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.router import MoEAuxLossAutoScaler
from megatron.core.utils import (
    configure_nvtx_profiling,
    get_pg_rank,
    get_te_version,
    is_te_min_version,
    is_torch_min_version,
    set_default_log_ranks,
)

from megatron.bridge.models import GPTModelProvider, T5ModelProvider
from megatron.bridge.models.common.dsa_metrics import reset_dsa_metric_tracker
from megatron.bridge.models.gpt.gpt_builder import GPTModelConfig
from megatron.bridge.models.hybrid.hybrid_builder import HybridModelConfig
from megatron.bridge.models.transformer_config import TransformerConfig, _set_moe_expert_tensor_parallel_default
from megatron.bridge.training.config import ConfigContainer, DistributedInitConfig, RerunStateMachineConfig, RNGConfig
from megatron.bridge.training.gtp import is_gtp_remat_active
from megatron.bridge.training.utils.pg_utils import DistTrainProcessGroupCollection
from megatron.bridge.utils.common_utils import (
    get_local_rank_preinit,
    get_master_addr_safe,
    get_master_port_safe,
    get_rank_safe,
    get_world_size_safe,
)


def initialize_megatron(
    cfg: ConfigContainer,
    allow_no_cuda: bool = False,
    skip_mpu_initialization: bool = False,
    get_embedding_ranks: Optional[Callable[[list[int], Optional[int]], list[int]]] = None,
    get_position_embedding_ranks: Optional[Callable[[list[int], Optional[int]], list[int]]] = None,
    restart_store: Optional[torch.distributed.Store] = None,
    pg_collection: ProcessGroupCollection | None = None,
) -> Callable[[], ProcessGroupCollection] | ProcessGroupCollection | None:
    """Initialize Megatron core components and distributed setup.

    Sets up logging, initializes distributed environment (torch.distributed),
    configures microbatch calculator, and sets random seeds.

    Args:
        cfg: The main configuration container.
        allow_no_cuda: If True, allows initialization without CUDA.
        skip_mpu_initialization: If True, skips MPU initialization (for external managers).
        get_embedding_ranks: Optional function to determine embedding layer ranks.
        get_position_embedding_ranks: Optional function to determine position embedding ranks.
        restart_store: Optional store for in-process restart.
        pg_collection: Retained collection when reusing an initialized standard Core grid.

    Returns:
        The initialized process-group collection, a callable returning it when
        lazy_mpu_init is True, or None when skip_mpu_initialization is True.
    """

    if not allow_no_cuda:
        # Make sure cuda is available.
        assert torch.cuda.is_available(), "Megatron requires CUDA."

    model_config = cfg.model
    dist_config = cfg.dist
    rng_config = cfg.rng
    rerun_state_machine_config = cfg.rerun_state_machine
    train_config = cfg.train
    use_inprocess_restart = cfg.inprocess_restart is not None and cfg.inprocess_restart.enabled

    # Configure NVTX profiling if requested
    if cfg.profiling is not None and cfg.profiling.nvtx_ranges:
        configure_nvtx_profiling(enabled=True)

    # Prep for checkpoint conversion.
    # if args.ckpt_convert_format is not None:
    #     assert args.ckpt_convert_save is not None
    #     assert args.load is not None
    #     args.exit_on_missing_checkpoint = True

    # TODO (maanug): determine if we want to support this behavior
    # if args.use_checkpoint_args or args_defaults.get("use_checkpoint_args", False):
    #     assert args.load is not None, "--use-checkpoint-args requires --load argument"
    #     load_args_from_checkpoint(args)

    init_num_microbatches_calculator(
        get_rank_safe(),
        train_config.rampup_batch_size,
        train_config.global_batch_size,
        train_config.micro_batch_size,
        cfg.data_parallel_size,
        train_config.decrease_batch_size_if_needed,
    )

    # init rerun global state
    init_rerun_state(rerun_state_machine_config)

    # Pin Triton autotune configs before any kernel runs, as Megatron-Core's training initializer does under
    # --deterministic-mode. Timed autotuning can pick different tilings between ranks and runs, which changes the
    # floating-point reduction order. Runs without deterministic_mode keep Triton's timed autotuning.
    if getattr(model_config, "deterministic_mode", False):
        tuning.install(deterministic=True)

    # torch.distributed initialization
    result = torch_dist_init(
        model_config=model_config,
        dist_config=dist_config,
        rng_config=rng_config,
        micro_batch_size=train_config.micro_batch_size,
        num_distributed_optimizer_instances=cfg.ddp.num_distributed_optimizer_instances,
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        skip_mpu_initialization=skip_mpu_initialization,
        restart_store=restart_store,
        use_inprocess_restart=use_inprocess_restart,
        pg_collection=pg_collection,
    )

    # Compile dataset helpers after distributed initialization
    # Use local rank to ensure each node compiles independently (multi-node without shared filesystem)
    if torch.distributed.is_initialized():
        if get_local_rank_preinit() == 0:
            start_time = time.time()
            print("> compiling dataset index builder ...")
            compile_helpers()
            print(
                ">>> done with dataset index builder. Compilation time: {:.3f} seconds".format(
                    time.time() - start_time
                ),
                flush=True,
            )
        torch.distributed.barrier()

    return result


def torch_dist_init(
    model_config: GPTModelProvider | T5ModelProvider | GPTModelConfig | HybridModelConfig,
    dist_config: DistributedInitConfig,
    rng_config: RNGConfig,
    micro_batch_size: int,
    num_distributed_optimizer_instances: int,
    get_embedding_ranks: Optional[Callable[[list[int], Optional[int]], list[int]]],
    get_position_embedding_ranks: Optional[Callable[[list[int], Optional[int]], list[int]]],
    skip_mpu_initialization: bool,
    restart_store: Optional[torch.distributed.Store] = None,
    use_inprocess_restart: bool = False,
    pg_collection: ProcessGroupCollection | None = None,
) -> Callable[[], ProcessGroupCollection] | ProcessGroupCollection | None:
    """Initialize torch.distributed and dependent components.

    Handles the core distributed setup, including process group initialization,
    MPU (Model Parallel Unit) setup, random seed setting, and optional
    compilation/warmup steps.

    Args:
        model_config: Configuration for the specific model (GPTConfig or T5Config).
        dist_config: Configuration for distributed initialization settings.
        rng_config: Configuration for random number generation.
        micro_batch_size: The micro batch size for JIT warmup.
        num_distributed_optimizer_instances: Number of parallel optimizer instances.
        get_embedding_ranks: Optional function to determine embedding layer ranks.
        get_position_embedding_ranks: Optional function to determine position embedding ranks.
        skip_mpu_initialization: If True, skip model-parallel initialization.
        restart_store: Optional store for in-process restart.
        use_inprocess_restart: Whether in-process restart is enabled.
        pg_collection: Retained collection when reusing an initialized standard Core grid.

    Returns:
        The initialized process-group collection, a callable returning it when
        lazy_mpu_init is True, or None when skip_mpu_initialization is True.
    """

    # Reset process-wide logging selection when initializing another training run.
    set_default_log_ranks({0})

    def finish_mpu_init() -> ProcessGroupCollection:
        # Pytorch distributed.
        initialized_pg_collection = _initialize_distributed(
            model_config=model_config.transformer
            if isinstance(model_config, (GPTModelConfig, HybridModelConfig))
            else model_config,
            dist_config=dist_config,
            num_distributed_optimizer_instances=num_distributed_optimizer_instances,
            get_embedding_ranks=get_embedding_ranks,
            get_position_embedding_ranks=get_position_embedding_ranks,
            restart_store=restart_store,
            use_inprocess_restart=use_inprocess_restart,
            pg_collection=pg_collection,
        )
        _bind_cuda_context_on_autograd_worker()

        # Random seeds for reproducibility.
        if get_rank_safe() == 0:
            print("> setting random seeds to {} ...".format(rng_config.seed))
        _set_random_seed(
            rng_config.seed,
            rng_config.data_parallel_random_init,
            rng_config.te_rng_tracker,
            rng_config.inference_rng_tracker,
            use_cudagraphable_rng=(model_config.cuda_graph_impl != "none"),
            pg_collection=initialized_pg_collection,
        )

        if model_config.num_moe_experts is not None:
            MoEAuxLossAutoScaler.set_loss_scale(torch.ones(1, device=torch.cuda.current_device()))
        return initialized_pg_collection

    if skip_mpu_initialization:
        return None

    if dist_config.lazy_mpu_init:
        # delayed initialization of DDP-related stuff
        # We only set basic DDP globals
        parallel_state.set_tensor_model_parallel_world_size(model_config.tensor_model_parallel_size)
        # and return function for external DDP manager
        # to call when it has DDP initialized
        parallel_state.set_tensor_model_parallel_rank(get_rank_safe())
        return finish_mpu_init
    # Megatron's MPU is the master. Complete initialization right away.
    pg_collection = finish_mpu_init()

    if model_config.tp_comm_overlap:
        _initialize_tp_communicators(model_config, micro_batch_size)

    return pg_collection


def init_rerun_state(rerun_state_machine_config: RerunStateMachineConfig) -> None:
    """Initialize the rerun state machine for result validation or stats.

    Sets up state saving and restoration functions, particularly for RNG trackers.

    Args:
        rerun_state_machine_config: Configuration for the rerun state machine.
    """
    from megatron.core.rerun_state_machine import (
        RerunDiagnostic,
        RerunErrorInjector,
        RerunMode,
        get_rerun_state_machine,
        initialize_rerun_state_machine,
    )

    def state_save_func():
        return {"rng_tracker_states": tensor_parallel.get_cuda_rng_tracker().get_states()}

    def state_restore_func(state_dict):
        if state_dict["rng_tracker_states"]:
            tensor_parallel.get_cuda_rng_tracker().set_states(state_dict["rng_tracker_states"])

    initialize_rerun_state_machine(
        state_save_func=state_save_func,
        state_restore_func=state_restore_func,
        mode=RerunMode(rerun_state_machine_config.rerun_mode),
        error_injector=RerunErrorInjector(
            error_injection_rate=rerun_state_machine_config.error_injection_rate,
            error_injection_type=RerunDiagnostic(rerun_state_machine_config.error_injection_type),
        ),
    )

    # Store config on the singleton for use in loss validation
    rsm = get_rerun_state_machine()
    rsm.spiky_loss_factor = rerun_state_machine_config.spiky_loss_factor


def set_jit_fusion_options(
    model_config: GPTModelProvider | T5ModelProvider | GPTModelConfig | HybridModelConfig, micro_batch_size: int
) -> None:
    """Set PyTorch JIT layer fusion options and warmup JIT functions.

    Configures the JIT fuser (nvFuser or legacy) based on the PyTorch version
    and warms up common fused kernels like bias_gelu and bias_dropout_add.

    Args:
        model_config: Configuration for the specific model (GPTConfig or T5Config).
        micro_batch_size: The micro batch size used for warmup tensor shapes.
    """
    # flags required to enable jit fusion kernels
    if is_torch_min_version("2.2.0a0"):
        pass  # we're using torch.compile for jit fusion
    elif is_torch_min_version("1.10.0a0"):
        # nvfuser
        torch._C._jit_set_profiling_executor(True)
        torch._C._jit_set_profiling_mode(True)
        torch._C._jit_override_can_fuse_on_cpu(False)
        torch._C._jit_override_can_fuse_on_gpu(False)
        torch._C._jit_set_texpr_fuser_enabled(False)
        torch._C._jit_set_nvfuser_enabled(True)
        torch._C._debug_set_autodiff_subgraph_inlining(False)
    else:
        # legacy pytorch fuser
        torch._C._jit_set_profiling_mode(False)
        torch._C._jit_set_profiling_executor(False)
        torch._C._jit_override_can_fuse_on_cpu(True)
        torch._C._jit_override_can_fuse_on_gpu(True)

    _warmup_jit_function(model_config, micro_batch_size)


def destroy_global_state() -> None:
    """Destroy Megatron global states.

    Cleans up resources used by microbatch calculator, global memory buffer,
    model parallel groups, and the rerun state machine.
    """
    from megatron.core.rerun_state_machine import destroy_rerun_state_machine

    reset_dsa_metric_tracker()
    destroy_num_microbatches_calculator()
    parallel_state.destroy_global_memory_buffer()
    parallel_state.destroy_model_parallel()
    destroy_rerun_state_machine()


def _initialize_tp_communicators(
    model_config: GPTModelProvider | T5ModelProvider | GPTModelConfig | HybridModelConfig, micro_batch_size: int
) -> None:
    """initializing the communicators with user buffers for high-performance tensor-model-parallel
    communication overlap"""

    try:
        import yaml
        from transformer_engine.pytorch import initialize_ub

    except ImportError:
        raise RuntimeError(
            "Tensor Parallel Communication/GEMM Overlap optimization needs 'yaml' and 'transformer_engine' packages"
        )

    if model_config.tp_comm_overlap_cfg is not None:
        if isinstance(model_config.tp_comm_overlap_cfg, str):
            with open(model_config.tp_comm_overlap_cfg, "r") as stream:
                ub_cfgs = yaml.safe_load(stream)
        else:
            ub_cfgs = model_config.tp_comm_overlap_cfg
    else:
        ub_cfgs = {}

    input_shape = [
        (model_config.seq_length * micro_batch_size) // model_config.context_parallel_size,
        model_config.hidden_size,
    ]

    if is_te_min_version("2.8.0"):
        from transformer_engine.pytorch import UserBufferQuantizationMode

        quantization_modes = [UserBufferQuantizationMode.FP8 if model_config.fp8 else UserBufferQuantizationMode.NONE]
        if (
            model_config.fp8 is not None
            and model_config.first_last_layers_bf16
            and (model_config.num_layers_at_start_in_bf16 > 0 or model_config.num_layers_at_end_in_bf16 > 0)
        ):
            quantization_modes.append(UserBufferQuantizationMode.NONE)
        # The process group with the target bootstrap backend is created in Transformer Engine.
        initialize_ub(
            shape=input_shape,
            tp_size=model_config.tensor_model_parallel_size,
            quantization_modes=quantization_modes,
            ub_cfgs=ub_cfgs,
            bootstrap_backend=model_config.tp_comm_bootstrap_backend,
        )
    elif is_te_min_version("1.9.0"):
        # The process group with the target bootstrap backend is created in Transformer Engine.
        initialize_ub(
            shape=input_shape,
            tp_size=model_config.tensor_model_parallel_size,
            use_fp8=(model_config.fp8 is not None),
            ub_cfgs=ub_cfgs,
            bootstrap_backend=model_config.tp_comm_bootstrap_backend,
        )
    else:
        if model_config.tp_comm_bootstrap_backend != "mpi":
            warnings.warn(f"Transformer Engine v{get_te_version()} supports only MPI bootstrap backend.")
        # Create a MPI process group to help with TP communication overlap bootstrap.
        torch.distributed.new_group(backend="mpi")

        initialize_ub(
            shape=input_shape,
            tp_size=model_config.tensor_model_parallel_size,
            use_fp8=(model_config.fp8 is not None),
            ub_cfgs=ub_cfgs,
        )


def _create_pg_collection(
    model_config: TransformerConfig,
    num_distributed_optimizer_instances: int,
    get_embedding_ranks: Optional[Callable[[list[int], Optional[int]], list[int]]] = None,
    get_position_embedding_ranks: Optional[Callable[[list[int], Optional[int]], list[int]]] = None,
    create_separate_param_all_gather_groups: bool = False,
    world_size: int = None,
    rank_offset: int = None,
    save_grid: bool = False,
) -> ProcessGroupCollection:
    """Create all process groups via HyperCommGrid and return a ProcessGroupCollection."""
    _set_moe_expert_tensor_parallel_default(model_config)
    hcp_sizes = getattr(model_config, "hierarchical_context_parallel_sizes", None)
    if hcp_sizes is not None:
        raise NotImplementedError(
            "Decentralized process groups (use_decentralized_pg=True) do not support "
            "hierarchical_context_parallel_sizes. Use cp_comm_type='a2a' or 'p2p' instead, "
            "or set use_decentralized_pg=False to use the MPU path which supports 'a2a+p2p'."
        )
    if world_size is None:
        world_size = torch.distributed.get_world_size()
    if rank_offset is None:
        rank_offset = 0
    tp_size = int(model_config.tensor_model_parallel_size)
    pp_size = int(model_config.pipeline_model_parallel_size)
    cp_size = int(model_config.context_parallel_size) if getattr(model_config, "context_parallel_size", 1) else 1
    model_size = tp_size * pp_size * cp_size
    if world_size % model_size != 0:
        raise RuntimeError(f"world_size ({world_size}) is not divisible by {model_size}")
    dp_size = world_size // model_size

    grid = HyperCommGrid(
        shape=[tp_size, cp_size, dp_size, pp_size],
        dim_names=["tp", "cp", "dp", "pp"],
        rank_offset=rank_offset,
        backend="nccl",
    )
    # Core groups
    tp_pg = grid.create_pg(["tp"])
    cp_pg = grid.create_pg(["cp"])
    pp_pg = grid.create_pg(["pp"])
    dp_pg = grid.create_pg(["dp"])
    mp_pg = grid.create_pg(["tp", "pp"])
    tp_cp_pg = grid.create_pg(["tp", "cp"])
    tp_dp_cp_pg = grid.create_pg(["tp", "dp", "cp"])
    dp_cp_pg = grid.create_pg(["dp", "cp"])

    # Expert/MoE related groups (refer to original parallel_state.initialize_model_parallel)
    expert_tp_size = (
        int(model_config.expert_tensor_parallel_size)
        if getattr(model_config, "expert_tensor_parallel_size", None)
        else tp_size
    )
    ep_size = (
        int(model_config.expert_model_parallel_size) if getattr(model_config, "expert_model_parallel_size", 1) else 1
    )
    # Expert data-parallel size folds CP into DP (as in original expert rank generator)
    expt_model_block = expert_tp_size * ep_size * pp_size
    if world_size % expt_model_block != 0:
        raise RuntimeError(
            f"world_size ({world_size}) is not divisible by expert_tensor_model_pipeline size ({expt_model_block})"
        )
    expt_dp_size = world_size // expt_model_block
    use_optimizer_instance_groups = num_distributed_optimizer_instances > 1
    inner_dp_dim: Optional[str] = None
    outer_dp_dim: Optional[str] = None
    if use_optimizer_instance_groups:
        assert expt_dp_size % num_distributed_optimizer_instances == 0, (
            "Expert DP size must be divisible by the number of optimizer instances."
        )
        inner_expt_dp_size = expt_dp_size // num_distributed_optimizer_instances
        expert_grid = HyperCommGrid(
            shape=[expert_tp_size, ep_size, inner_expt_dp_size, num_distributed_optimizer_instances, pp_size],
            dim_names=["tp", "ep", "inner_dp", "outer_dp", "pp"],
            rank_offset=rank_offset,
            backend="nccl",
        )
        dp_group_dims: list[str] = ["inner_dp", "outer_dp"]
        inner_dp_dim = "inner_dp"
        outer_dp_dim = "outer_dp"
    else:
        expert_grid = HyperCommGrid(
            shape=[expert_tp_size, ep_size, expt_dp_size, pp_size],
            dim_names=["tp", "ep", "dp", "pp"],
            rank_offset=rank_offset,
            backend="nccl",
        )
        dp_group_dims = ["dp"]
    ep_pg = expert_grid.create_pg(["ep"])
    expt_tp_pg = expert_grid.create_pg(["tp"])
    tp_ep_pg = expert_grid.create_pg(["tp", "ep"])
    tp_ep_pp_pg = expert_grid.create_pg(["tp", "ep", "pp"])
    expt_dp_pg = expert_grid.create_pg(dp_group_dims)

    # Embedding and position-embedding groups
    embd_pg = None
    pos_embd_pg = None
    # Enumerate ranks per PP group
    pp_rank_lists = grid.get_rank_enum(["pp"])
    # Determine embedding ranks for each pp group
    embedding_rank_lists: list[list[int]] = []
    pos_embedding_rank_lists: list[list[int]] = []
    for ranks in pp_rank_lists:
        if not ranks:
            continue
        if get_embedding_ranks is not None:
            # Use custom callback to determine embedding ranks
            embedding_rank_lists.append(get_embedding_ranks(ranks, pp_size))
        else:
            # Default: embedding_ranks are first and last pp stage (or only one if pp_size==1)
            embedding_rank_lists.append([ranks[0]] if len(ranks) == 1 else [ranks[0], ranks[-1]])
        if get_position_embedding_ranks is not None:
            # Use custom callback to determine position embedding ranks
            pos_embedding_rank_lists.append(get_position_embedding_ranks(ranks, pp_size))
        else:
            # Default: position embedding ranks are first pp stage only
            pos_embedding_rank_lists.append([ranks[0]])
    if embedding_rank_lists:
        embd_pg, _ = torch.distributed.new_subgroups_by_enumeration(embedding_rank_lists, backend="nccl")
    if pos_embedding_rank_lists:
        pos_embd_pg, _ = torch.distributed.new_subgroups_by_enumeration(pos_embedding_rank_lists, backend="nccl")

    # Build Partial-Distributed-Optimizer groups for Expert DP when multiple instances are used.
    intra_expt_dp_pg = None
    inter_dist_opt_pg = None
    intra_dist_opt_pg = None
    if inner_dp_dim is not None and outer_dp_dim is not None:
        intra_expt_dp_pg = expert_grid.create_pg([inner_dp_dim])
        inter_dist_opt_pg = expert_grid.create_pg([outer_dp_dim])
        # Match distributed optimizer instance grouping from parallel_state:
        # combine tp-ep-pp ranks across the intra-partial DP slice.
        intra_dist_opt_pg = expert_grid.create_pg(["tp", "ep", inner_dp_dim, "pp"])

    # Separate communicators let parameter all-gather overlap gradient reduce-scatter.
    dp_cp_ag_pg = None
    expt_dp_ag_pg = None
    if create_separate_param_all_gather_groups:
        # create_pg rejects duplicate dimensions; use the public rank enumeration
        # to create another communicator with the existing group's membership.
        dp_cp_rank_lists = grid.get_rank_enum(["dp", "cp"])
        if dp_cp_rank_lists:
            dp_cp_ag_pg, _ = torch.distributed.new_subgroups_by_enumeration(
                dp_cp_rank_lists,
                backend="nccl",
                group_desc="DATA_PARALLEL_GROUP_WITH_CP_AG",
            )

        if ep_size > 1:
            expt_dp_rank_lists = expert_grid.get_rank_enum(dp_group_dims)
            if expt_dp_rank_lists:
                expt_dp_ag_pg, _ = torch.distributed.new_subgroups_by_enumeration(
                    expt_dp_rank_lists,
                    backend="nccl",
                    group_desc="EXPERT_DATA_PARALLEL_GROUP_AG",
                )

    # Build ProcessGroupCollection with available groups.
    pg_collection = ProcessGroupCollection(
        tp=tp_pg,
        pp=pp_pg,
        mp=mp_pg,
        embd=embd_pg,
        pos_embd=pos_embd_pg,
        cp=cp_pg,
        tp_cp=tp_cp_pg,
        hcp=None,
        ep=ep_pg,
        expt_tp=expt_tp_pg,
        tp_ep=tp_ep_pg,
        tp_ep_pp=tp_ep_pp_pg,
        tp_dp_cp=tp_dp_cp_pg,
        dp=dp_pg,
        dp_cp=dp_cp_pg,
        dp_cp_ag=dp_cp_ag_pg,
        # GTP is rejected with decentralized process groups, so gtp_remat_size is 1.
        dp_cp_gtp_remat=dp_cp_pg,
        expt_dp=expt_dp_pg,
        expt_dp_ag=expt_dp_ag_pg,
        # Expert GTP is rejected as well. TE grouped-expert checkpointing reads this group for replica ids.
        expt_dp_gtp_remat=expt_dp_pg,
        intra_dp_cp=dp_cp_pg,
        intra_expt_dp=intra_expt_dp_pg if intra_expt_dp_pg is not None else expt_dp_pg,
        inter_dist_opt=inter_dist_opt_pg,
        intra_dist_opt=intra_dist_opt_pg,
    )
    if save_grid:
        model_config.grid = grid
    return pg_collection


def _create_dist_train_pgs(
    model_config: TransformerConfig,
    num_distributed_optimizer_instances: int,
    get_embedding_ranks: Optional[Callable[[list[int], Optional[int]], list[int]]],
    get_position_embedding_ranks: Optional[Callable[[list[int], Optional[int]], list[int]]],
    create_separate_param_all_gather_groups: bool = False,
) -> DistTrainProcessGroupCollection:
    """Create process group collections for vision and language models for dist train."""
    vision_model_config = copy(model_config)
    vision_model_config.world_size = model_config.dist_train.vision_world_size
    vision_model_config.rank_offset = 0
    vision_model_config.tensor_model_parallel_size = model_config.dist_train.vision_tensor_model_parallel_size
    vision_model_config.pipeline_model_parallel_size = model_config.dist_train.vision_pipeline_model_parallel_size
    vision_model_config.context_parallel_size = model_config.dist_train.vision_context_parallel_size
    vision_model_config.expert_tensor_parallel_size = model_config.dist_train.vision_expert_tensor_parallel_size
    vision_model_config.expert_model_parallel_size = model_config.dist_train.vision_expert_model_parallel_size
    language_model_config = copy(model_config)
    language_model_config.world_size = model_config.dist_train.language_world_size
    language_model_config.rank_offset = model_config.dist_train.vision_world_size
    set_default_log_ranks({0, language_model_config.rank_offset})
    vision_pg_collection = _create_pg_collection(
        vision_model_config,
        num_distributed_optimizer_instances,
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        world_size=model_config.dist_train.vision_world_size,
        rank_offset=0,
        save_grid=True,
        create_separate_param_all_gather_groups=create_separate_param_all_gather_groups,
    )
    language_pg_collection = _create_pg_collection(
        language_model_config,
        num_distributed_optimizer_instances,
        get_embedding_ranks=get_embedding_ranks,
        get_position_embedding_ranks=get_position_embedding_ranks,
        world_size=model_config.dist_train.language_world_size,
        rank_offset=model_config.dist_train.vision_world_size,
        save_grid=True,
        create_separate_param_all_gather_groups=create_separate_param_all_gather_groups,
    )
    grid_dict = {"vision_module": vision_model_config.grid, "language_module": language_model_config.grid}

    if is_rank_in_pg(vision_pg_collection):
        assert not is_rank_in_pg(language_pg_collection), (
            f"Rank {get_rank_safe()} should not be in both the vision and language process group collection."
        )
        pg_collection = vision_pg_collection
        model_config.add_encoder = True
        model_config.add_decoder = False
        model_config.dist_train.has_language_module = False
        pg_collection = DistTrainProcessGroupCollection(vision_pg_collection, language_model_module_name=None)
    elif is_rank_in_pg(language_pg_collection):
        assert not is_rank_in_pg(vision_pg_collection), (
            f"Rank {get_rank_safe()} should not be in both the vision and language process group collection."
        )
        pg_collection = language_pg_collection
        model_config.add_encoder = False
        model_config.add_decoder = True
        pg_collection = DistTrainProcessGroupCollection(
            language_pg_collection, language_model_module_name="language_module"
        )
    else:
        assert False, f"Rank {get_rank_safe()} should be in either the language or vision process group collection."

    topology = {
        "vision_module": ["language_module"],  # vision_module sends forward results to language_module
        "language_module": [],  # language_module is the last stage here
    }
    # Create multimodule communicator
    p2p_communicator = MultiModulePipelineCommunicator(
        grid_dict, topology, model_config, dim_mapping={"b": 0, "s": 1, "h": 2}
    )
    model_config._p2p_communicator = p2p_communicator

    if get_rank_safe() == 0:
        tp = int(vision_model_config.tensor_model_parallel_size)
        pp = int(vision_model_config.pipeline_model_parallel_size)
        cp = (
            int(vision_model_config.context_parallel_size)
            if getattr(vision_model_config, "context_parallel_size", 1)
            else 1
        )
        dp = vision_model_config.dist_train.vision_world_size // (tp * pp * cp)
        print(f"> initialized HyperCommGrid for vision model with tp={tp}, pp={pp}, cp={cp}, dp={dp}")
        tp = int(language_model_config.tensor_model_parallel_size)
        pp = int(language_model_config.pipeline_model_parallel_size)
        cp = (
            int(language_model_config.context_parallel_size)
            if getattr(language_model_config, "context_parallel_size", 1)
            else 1
        )
        dp = language_model_config.dist_train.language_world_size // (tp * pp * cp)
        print(f"> initialized HyperCommGrid for language model with tp={tp}, pp={pp}, cp={cp}, dp={dp}")

    return pg_collection


def _setup_flight_recorder_env(dist_config: DistributedInitConfig) -> None:
    """Set flight recorder env vars based on config or pre-existing environment.

    Priority: pre-existing env var > config value. If no dump path is provided
    (either via config or env), no env vars are set.
    """
    _fr_path = (
        os.environ.get("TORCH_FR_DUMP_TEMP_FILE")
        or os.environ.get("TORCH_NCCL_DEBUG_INFO_TEMP_FILE")
        or dist_config.flight_recorder_dump_path
    )
    if _fr_path is None:
        return

    _fr_env_defaults = {
        "TORCH_FR_DUMP_TEMP_FILE": _fr_path,
        "TORCH_NCCL_DEBUG_INFO_TEMP_FILE": _fr_path,
        "TORCH_NCCL_TRACE_BUFFER_SIZE": str(dist_config.flight_recorder_trace_buffer_size),
        "TORCH_NCCL_DUMP_ON_TIMEOUT": str(int(dist_config.flight_recorder_dump_on_timeout)),
        "TORCH_INCLUDE_STACK_TRACE": str(int(dist_config.flight_recorder_include_stack_trace)),
        "TORCH_INCLUDE_ONLY_ACTIVE": str(int(dist_config.flight_recorder_include_only_active)),
        "TORCH_NCCL_EXTRA_DUMP_ON_EXEC": str(int(dist_config.flight_recorder_extra_dump_on_exec)),
    }
    for _var, _default in _fr_env_defaults.items():
        if _var in os.environ:
            warnings.warn(
                f"Flight recorder: env var {_var} is already set to "
                f"'{os.environ[_var]}'; ignoring config value '{_default}'.",
                stacklevel=2,
            )
        else:
            os.environ[_var] = _default
    if get_rank_safe() == 0:
        print(
            "Flight recorder env vars:\n" + "\n".join(f"  {k}={os.environ[k]}" for k in _fr_env_defaults),
            flush=True,
        )


def _initialize_distributed(
    model_config: TransformerConfig,
    dist_config: DistributedInitConfig,
    num_distributed_optimizer_instances: int,
    get_embedding_ranks: Optional[Callable[[list[int], Optional[int]], list[int]]],
    get_position_embedding_ranks: Optional[Callable[[list[int], Optional[int]], list[int]]],
    restart_store: Optional[torch.distributed.Store] = None,
    use_inprocess_restart: bool = False,
    pg_collection: ProcessGroupCollection | None = None,
) -> ProcessGroupCollection:
    """Initialize torch.distributed and core model parallel."""

    _set_moe_expert_tensor_parallel_default(model_config)

    device_count = torch.cuda.device_count()
    if torch.distributed.is_initialized():
        if get_rank_safe() == 0:
            print(
                "torch distributed is already initialized, skipping initialization ...",
                flush=True,
            )

    else:
        if get_rank_safe() == 0:
            print("> initializing torch distributed ...", flush=True)

        # Manually set the device ids.
        if device_count > 0:
            if dist_config.external_gpu_device_mapping:
                torch.cuda.set_device(0)
            else:
                torch.cuda.set_device(get_local_rank_preinit())

        # Set to non-default stream for cudagraph capturing.
        if model_config.cuda_graph_impl == "transformer_engine":
            torch.cuda.set_stream(torch.cuda.Stream())

        # Ensure MASTER_ADDR and MASTER_PORT are set for distributed initialization
        # These may come from torchrun, SLURM, or defaults
        if "MASTER_ADDR" not in os.environ:
            os.environ["MASTER_ADDR"] = get_master_addr_safe()
        if "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = str(get_master_port_safe())

        _setup_flight_recorder_env(dist_config)

        # Call the init process
        init_process_group_kwargs = {
            "backend": dist_config.distributed_backend,
            "world_size": get_world_size_safe(),
            "rank": get_rank_safe(),
            "store": restart_store,
            "timeout": datetime.timedelta(minutes=dist_config.distributed_timeout_minutes),
        }

        torch.distributed.init_process_group(**init_process_group_kwargs)

        # Force NCCL backend initialization if using in-process restart
        if use_inprocess_restart:
            force_nccl_backend_init(torch.cuda.current_device())

        if dist_config.external_gpu_device_mapping:
            torch.distributed.barrier(device_ids=[0])
        else:
            torch.distributed.barrier(device_ids=[get_local_rank_preinit()])

    # Set the tensor model-parallel, pipeline model-parallel, and
    # data-parallel communicators.

    if device_count == 0:
        if dist_config.use_decentralized_pg or dist_config.distributed_backend == "nccl":
            raise RuntimeError("Cannot initialize parallel groups with no CUDA devices available (device_count=0)")

    if dist_config.use_decentralized_pg and is_gtp_remat_active(model_config):
        raise NotImplementedError(
            "GTP is not supported with dist.use_decentralized_pg=True. "
            "Use the standard MCore process-group runtime by setting dist.use_decentralized_pg=False."
        )

    if is_gtp_remat_active(model_config):
        from megatron.core.tensor_parallel.gtp_api import HAVE_GTP

        if not HAVE_GTP:
            raise RuntimeError("GTP requires TransformerEngine >= 2.19.")

    if dist_config.use_decentralized_pg:
        if pg_collection is not None:
            raise ValueError("A retained pg_collection is only supported for the standard Core grid")
        # Use HyperCommGrid to create local parallel groups passed through functions
        # instead of relying on mcore's global parallel state (mpu) variables.
        parallel_state._set_global_memory_buffer()
        if hasattr(model_config, "dist_train") and getattr(model_config.dist_train, "use_dist_train", False) is True:
            pg_collection = _create_dist_train_pgs(
                model_config,
                num_distributed_optimizer_instances,
                get_embedding_ranks=get_embedding_ranks,
                get_position_embedding_ranks=get_position_embedding_ranks,
                create_separate_param_all_gather_groups=dist_config.create_separate_param_all_gather_groups,
            )
            return pg_collection
        pg_collection = _create_pg_collection(
            model_config,
            num_distributed_optimizer_instances,
            get_embedding_ranks=get_embedding_ranks,
            get_position_embedding_ranks=get_position_embedding_ranks,
            create_separate_param_all_gather_groups=dist_config.create_separate_param_all_gather_groups,
        )
        if get_rank_safe() == 0:
            tp = int(model_config.tensor_model_parallel_size)
            pp = int(model_config.pipeline_model_parallel_size)
            cp = int(model_config.context_parallel_size) if getattr(model_config, "context_parallel_size", 1) else 1
            dp = torch.distributed.get_world_size() // (tp * pp * cp)
            print(f"> initialized HyperCommGrid with tp={tp}, pp={pp}, cp={cp}, dp={dp}")
        return pg_collection
    else:
        # Use the original mcore parallel_state.initialize_model_parallel approach
        if parallel_state.model_parallel_is_initialized():
            print("model parallel is already initialized")
            if pg_collection is None:
                pg_collection = ProcessGroupCollection.use_mpu_process_groups()
        else:
            # Guard for main/dev branch submodule compatibility while Bridge pins
            # MCore commits across the Dynamic CP rename.
            _init_mp_params = set(inspect.signature(parallel_state.initialize_model_parallel).parameters)
            _optional_kwargs = {}
            if "dynamic_context_parallel" in _init_mp_params and hasattr(model_config, "dynamic_context_parallel"):
                _optional_kwargs["dynamic_context_parallel"] = model_config.dynamic_context_parallel
            if "min_dynamic_context_parallel_size" in _init_mp_params and hasattr(
                model_config, "min_dynamic_context_parallel_size"
            ):
                _optional_kwargs["min_dynamic_context_parallel_size"] = model_config.min_dynamic_context_parallel_size
            if "hybrid_context_parallel" in _init_mp_params:
                _optional_kwargs["hybrid_context_parallel"] = model_config.hybrid_context_parallel
            for parameter, attribute in (
                ("gtp_remat_size", "gtp_weight_remat_size"),
                ("expert_gtp_remat_size", "expert_gtp_weight_remat_size"),
            ):
                if parameter in _init_mp_params:
                    _optional_kwargs[parameter] = getattr(model_config, attribute, 1)

            pg_collection = parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=model_config.tensor_model_parallel_size,
                pipeline_model_parallel_size=model_config.pipeline_model_parallel_size,
                virtual_pipeline_model_parallel_size=model_config.virtual_pipeline_model_parallel_size,
                pipeline_model_parallel_comm_backend=model_config.pipeline_model_parallel_comm_backend,
                context_parallel_size=model_config.context_parallel_size,
                hierarchical_context_parallel_sizes=model_config.hierarchical_context_parallel_sizes,
                expert_model_parallel_size=model_config.expert_model_parallel_size,
                num_distributed_optimizer_instances=num_distributed_optimizer_instances,
                expert_tensor_parallel_size=model_config.expert_tensor_parallel_size,
                distributed_timeout_minutes=dist_config.distributed_timeout_minutes,
                nccl_communicator_config_path=dist_config.nccl_communicator_config_path,
                order="tp-cp-ep-dp-pp" if not dist_config.use_tp_pp_dp_mapping else "tp-cp-ep-pp-dp",
                get_embedding_ranks=get_embedding_ranks,
                get_position_embedding_ranks=get_position_embedding_ranks,
                create_gloo_process_groups=dist_config.use_gloo_process_groups,
                use_sharp=dist_config.use_sharp,
                create_separate_param_all_gather_groups=dist_config.create_separate_param_all_gather_groups,
                high_priority_stream_groups=dist_config.high_priority_stream_groups,
                sharp_enabled_group=dist_config.sharp_enabled_group,
                **_optional_kwargs,
            )
            if get_rank_safe() == 0:
                print(
                    f"> initialized tensor model parallel with size "
                    f"{parallel_state.get_tensor_model_parallel_world_size()}"
                )
                print(
                    f"> initialized pipeline model parallel with size "
                    f"{parallel_state.get_pipeline_model_parallel_world_size()}"
                )

        if dist_config.create_separate_param_all_gather_groups:
            needs_expert_ag = (getattr(model_config, "expert_model_parallel_size", 1) or 1) > 1
            if pg_collection.dp_cp_ag is None or (needs_expert_ag and pg_collection.expt_dp_ag is None):
                raise RuntimeError(
                    "All-gather groups were requested but are missing from the process-group collection. "
                    "Pass the retained caller-owned pg_collection when reusing its parallel state."
                )
        return pg_collection


def _set_random_seed(
    seed_: int,
    data_parallel_random_init: bool = False,
    te_rng_tracker: bool = False,
    inference_rng_tracker: bool = False,
    use_cudagraphable_rng: bool = False,
    *,
    pg_collection: ProcessGroupCollection,
) -> None:
    """Set random seed for reproducability."""
    assert seed_ is not None and seed_ > 0, f"Seed ({seed_}) should be a positive integer."

    import random

    import numpy as np

    current_rank = torch.distributed.get_rank()
    # Ensure that different pipeline MP stages get different seeds.
    pp_rank = torch.distributed.get_group_rank(pg_collection.pp, current_rank)
    seed = seed_ + (100 * pp_rank)
    # Ensure different data parallel ranks get different seeds
    if data_parallel_random_init:
        dp_rank = torch.distributed.get_group_rank(pg_collection.dp, current_rank)
        seed = seed + (10 * dp_rank)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.device_count() > 0:
        # Derive TP/EP/ETP ranks from provided process groups using helper utils
        tp_rank = get_pg_rank(pg_collection.tp)
        ep_rank = get_pg_rank(pg_collection.ep)
        etp_rank = get_pg_rank(pg_collection.expt_tp)

        tensor_parallel.model_parallel_cuda_manual_seed(
            seed,
            te_rng_tracker,
            inference_rng_tracker,
            use_cudagraphable_rng,
            tp_rank=tp_rank,
            ep_rank=ep_rank,
            etp_rank=etp_rank,
        )


def _warmup_jit_function(
    model_config: GPTModelProvider | T5ModelProvider | GPTModelConfig | HybridModelConfig,
    micro_batch_size: int,
) -> None:
    """Compilie JIT functions before the main training steps"""
    if model_config.bf16:
        dtype = torch.bfloat16
    elif model_config.fp16:
        dtype = torch.float16
    else:
        dtype = torch.float32
    # Warmup fused bias+gelu
    bias = torch.rand(
        model_config.ffn_hidden_size // model_config.tensor_model_parallel_size,
        dtype=dtype,
        device="cuda",
    )
    input = torch.rand(
        (
            model_config.seq_length // model_config.context_parallel_size,
            micro_batch_size,
            model_config.ffn_hidden_size // model_config.tensor_model_parallel_size,
        ),
        dtype=dtype,
        device="cuda",
    )
    # Warmup JIT fusions with the input grad_enable state of both forward
    # prop and recomputation
    for bias_grad, input_grad in zip([True, True], [False, True]):
        bias.requires_grad, input.requires_grad = bias_grad, input_grad
        for _ in range(5):
            if model_config.activation_func == F.silu:
                output = bias_swiglu(input, bias)
            else:
                output = bias_gelu(bias, input)
    del bias, input, output

    # Warmup fused bias+dropout+add
    if model_config.sequence_parallel:
        tp_world_size = int(model_config.tensor_model_parallel_size)
        seq_length = model_config.seq_length // tp_world_size
    else:
        seq_length = model_config.seq_length
    input = torch.rand(
        (
            seq_length // model_config.context_parallel_size,
            micro_batch_size,
            model_config.hidden_size,
        ),
        dtype=dtype,
        device="cuda",
    )
    residual = torch.rand(
        (
            seq_length // model_config.context_parallel_size,
            micro_batch_size,
            model_config.hidden_size,
        ),
        dtype=dtype,
        device="cuda",
    )
    bias = torch.rand((model_config.hidden_size), dtype=dtype, device="cuda").expand_as(residual)
    dropout_rate = 0.1
    # Warmup JIT fusions with the input grad_enable state of both forward
    # prop and recomputation
    for input_grad, bias_grad, residual_grad in zip([False, True], [True, True], [True, True]):
        input.requires_grad = input_grad
        bias.requires_grad = bias_grad
        residual.requires_grad = residual_grad
        for _ in range(5):
            output = bias_dropout_add_fused_train([input, bias], residual, dropout_rate)
    del bias, input, residual, output
    torch.cuda.empty_cache()


def force_nccl_backend_init(device_id: torch.device) -> None:
    """Force NCCL backend initialization for in-process restart compatibility.

    The nvidia-resiliency-ext in-process restart uses destroy_process_group to
    terminate the NCCL backend, which does not terminate NCCL kernels if the NCCL
    backend wasn't fully initialized before additional distributed subgroups are created.

    This function forces full initialization of the NCCL backend by performing
    a simple all_reduce operation.

    Args:
        device_id: CUDA device ID to use for the dummy tensor operation
    """
    tensor = torch.ones(128, device=device_id)
    torch.distributed.all_reduce(tensor)
    torch.cuda.synchronize()


def _bind_cuda_context_on_autograd_worker() -> None:
    """Make PyTorch's autograd worker thread for the current GPU hold that GPU's CUDA context.

    PyTorch runs CUDA backward work on one worker thread per GPU. A worker calls ``cudaSetDevice`` only
    when its GPU is not already the thread's current device, so the worker for GPU 0 holds no CUDA
    context until its first CUDA runtime call. Transformer Engine 2.18 and later set up their
    runtime-compiled normalization kernels per thread through CUDA driver calls that do not bind a
    context. A recomputed TE norm that is the first CUDA work of a backward pass on GPU 0, for example
    in a pipeline stage that ends in an MoE layer, then fails with "CUDA Error: invalid device context".
    A one-element backward pass makes the worker's first CUDA call a kernel launch through the CUDA
    runtime, which binds the GPU's primary context to the worker for the rest of the process.

    Remove this once Bridge pins a Transformer Engine whose RTC helpers in ``common/util/rtc.cpp``
    (the occupancy query and the function-attribute setters) call ``cuda_driver::ensure_context_exists()``.
    """
    if not torch.cuda.is_available():
        return
    with torch.enable_grad():
        probe = torch.ones(1, device=torch.cuda.current_device(), requires_grad=True)
        (probe * 2.0).sum().backward()


def is_rank_in_pg(pg_collection: ProcessGroupCollection) -> bool:
    """Check if the current rank is in the process group collection."""
    current_rank = get_rank_safe()
    for field in dataclasses.fields(pg_collection):
        pg = getattr(pg_collection, field.name, None)
        if pg and current_rank in torch.distributed.get_process_group_ranks(pg):
            return True
    return False
