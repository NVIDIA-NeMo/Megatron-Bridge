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

import json
import math
import os
import warnings
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Literal, Optional, Tuple, Union

import torch
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig as MCoreGPTDatasetConfig
from megatron.core.distributed import DistributedDataParallelConfig as MCoreDistributedDataParallelConfig
from megatron.core.optimizer import OptimizerConfig as MCoreOptimizerConfig
from megatron.core.optimizer import (
    ParamGroupOverride,
    ParamKey,
    get_standard_config_overrides,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import MLATransformerConfig as MCoreMLATransformerConfig
from megatron.core.transformer.transformer_config import TransformerConfig as MCoreTransformerConfig
from megatron.training.config import CheckpointConfig as MTrainCheckpointConfig
from megatron.training.config import DistributedInitConfig as MTrainDistributedInitConfig
from megatron.training.config import LoggerConfig as MTrainLoggerConfig
from megatron.training.config import ProfilingConfig as MTrainProfilingConfig
from megatron.training.config import RerunStateMachineConfig as MTrainRerunStateMachineConfig
from megatron.training.config import RNGConfig, ValidationConfig
from megatron.training.config import SchedulerConfig as MTrainSchedulerConfig
from megatron.training.config import StragglerDetectionConfig as MTrainStragglerDetectionConfig
from megatron.training.config import TrainingConfig as MTrainTrainingConfig
from megatron.training.determinism import apply_determinism_to_args

from megatron.bridge.data.base import (
    DataloaderConfig,
    DatasetProvider,
)
from megatron.bridge.data.base import (
    DatasetBuildContext as DatasetBuildContext,
)
from megatron.bridge.data.builders.direct_hf_sft import DirectHFSFTDatasetConfig
from megatron.bridge.data.builders.dpo import DPODatasetConfig
from megatron.bridge.data.builders.energon import EnergonDatasetConfig

# Deprecated training.config import compatibility. New code imports dataset
# Config + Builder APIs from megatron.bridge.data.builders.
from megatron.bridge.data.builders.gpt_sft import (
    FinetuningDatasetConfig as FinetuningDatasetConfig,
)
from megatron.bridge.data.builders.gpt_sft import (
    GPTSFTDatasetConfig,
)
from megatron.bridge.data.builders.mock_vlm_sft import MockVLMSFTDatasetConfig
from megatron.bridge.data.sources.hf import HFDatasetSourceConfig as HFDatasetSourceConfig
from megatron.bridge.models import GPTModelProvider, T5ModelProvider
from megatron.bridge.models.gpt.gpt_builder import GPTModelConfig
from megatron.bridge.models.hybrid.hybrid_builder import HybridModelConfig
from megatron.bridge.models.hybrid.hybrid_provider import HybridModelProvider
from megatron.bridge.models.megatron_mimo.megatron_mimo_provider import MegatronMIMOProvider
from megatron.bridge.models.transformer_config import _enable_safe_hybridep_dispatch
from megatron.bridge.peft.base import PEFT
from megatron.bridge.training.comm_overlap import CommOverlapConfig
from megatron.bridge.training.dpo import DPOLossConfig
from megatron.bridge.training.flex_dispatcher_backend import validate_flex_dispatcher_backend
from megatron.bridge.training.mixed_precision import MixedPrecisionConfig, get_mixed_precision_config
from megatron.bridge.training.tokenizers.config import TokenizerConfig
from megatron.bridge.training.utils.config_utils import _ConfigContainerBase as Container
from megatron.bridge.training.utils.optimizer_utils import (
    normalize_optimizer_config,
    uses_distributed_optimizer,
    uses_layer_wise_optimizer,
)
from megatron.bridge.utils.common_utils import (
    get_world_size_safe,
    print_rank_0,
    warn_rank_0,
)
from megatron.bridge.utils.cuda_graph import (
    cuda_graph_module_names,
    is_full_iteration_cuda_graph,
    validate_cuda_graph_configuration,
)
from megatron.bridge.utils.gdn_utils import validate_cudnn_gdn_stack


def _apply_megatron_fsdp_grad_dtype_policy(ddp_config: MCoreDistributedDataParallelConfig) -> None:
    """Keep Megatron-FSDP gradient precision governed by its explicit dtype fields.

    ``grad_reduce_in_fp32`` sizes the gradient buffers of the standard DDP wrapper.
    Megatron-FSDP takes gradient precision from ``megatron_fsdp_main_grads_dtype`` and
    ``megatron_fsdp_grad_comm_dtype`` instead, and Megatron Core rejects the legacy flag
    unless those fields request FP32. Bridge precision recipes enable the flag by default,
    so clear it when the FSDP dtypes do not request FP32; the configured FSDP precision
    policy is unchanged. Set ``megatron_fsdp_main_grads_dtype=torch.float32`` to
    accumulate FSDP gradients in FP32.

    The policy applies both to Bridge's deferred config and to the Megatron Core config
    that some recipes construct directly.
    """
    if not (ddp_config.use_megatron_fsdp and ddp_config.grad_reduce_in_fp32):
        return
    main_grads_dtype = ddp_config.megatron_fsdp_main_grads_dtype
    grad_comm_dtype = ddp_config.megatron_fsdp_grad_comm_dtype
    if main_grads_dtype == torch.float32 and grad_comm_dtype in (None, torch.float32):
        return
    print_rank_0(
        "grad_reduce_in_fp32 does not apply to Megatron-FSDP gradients "
        f"(megatron_fsdp_main_grads_dtype={main_grads_dtype}, "
        f"megatron_fsdp_grad_comm_dtype={grad_comm_dtype}). Deactivating..."
    )
    ddp_config.grad_reduce_in_fp32 = False


@dataclass
class DistributedDataParallelConfig(MCoreDistributedDataParallelConfig):
    """MCore DDP configuration with Bridge's Megatron-FSDP precision policy.

    MCore resolves defaults and validates settings in ``finalize()``, after recipes
    and runtime configuration have finished editing the fields.
    """

    def finalize(self) -> None:
        """Apply Bridge's precision policy, then finalize the MCore configuration."""
        _apply_megatron_fsdp_grad_dtype_policy(self)
        super().finalize()


@dataclass
class OptimizerConfig(MCoreOptimizerConfig):
    """Megatron Core OptimizerConfig with deferred post-init.

    This class inherits from Megatron Core's OptimizerConfig but defers the
    execution of post_init() until finalize() is explicitly called. This allows
    for field modifications after construction but before computed fields are calculated.
    """

    use_layer_wise_param_layout: bool = False
    """Use the precomputed shard-aligned layout for the LayerWise optimizer.

    The default retains compact DDP buffers, LayerWise's variable-size parameter
    synchronization, and the optimizer representation used by existing checkpoints.
    Shard-aligned buffers are opt-in and require compatible parameter routing.
    This setting has no effect unless ``use_layer_wise_distributed_optimizer`` is enabled.
    """

    def __post_init__(self) -> None:
        """Skip MCore post_init during initial construction.

        The original post_init logic is deferred until finalize() is called.
        """
        pass

    def finalize(self) -> None:
        """Execute the deferred MCore validation and finalization.

        This method normalizes optimizer aliases, runs Megatron Core's
        ``OptimizerConfig.validate()`` and then ``finalize_optimizer_config()`` to
        resolve dtypes and derived fields based on the current field values.
        """
        normalize_optimizer_config(self)
        if hasattr(MCoreOptimizerConfig, "finalize_optimizer_config"):
            self.validate()
            self.finalize_optimizer_config()
        else:
            super().__post_init__()


@dataclass(kw_only=True)
class DistributedInitConfig(MTrainDistributedInitConfig):
    """Configuration settings for distributed training initialization."""

    use_torch_fsdp2: bool = False
    """Select Torch FSDP2 in Bridge's model-provider and checkpoint setup APIs."""

    external_gpu_device_mapping: bool = False
    """If True, indicates that GPU device mapping has been externally managed
    (e.g., via CUDA_VISIBLE_DEVICES environment variable). When True, uses device 0
    instead of local rank for CUDA device selection. This is useful when launching
    with external process managers that handle GPU visibility.
    """

    gtp_remat_reduce_scatter_with_fp32_accumulation: bool = False
    """Accumulate GTP remat reduce-scatter results locally in FP32."""

    gtp_remat_nccl_ub: bool = False
    """Register the dense GTP remat group with an NCCL symmetric-memory user buffer."""

    enable_megatron_core_experimental: bool = False
    """Enable experimental features for Megatron Core."""

    use_decentralized_pg: bool = False
    """Use ProcessGroupCollection passed through functions instead of relying on mcore's
    global parallel state (mpu) variables. When True, parallel groups are obtained from
    the pg_collection object rather than the global megatron.core.parallel_state module."""

    eval_context_parallel_size: int | None = None
    """If set and different from model.context_parallel_size, validation runs with this CP
    degree instead of the training CP degree. Requires use_decentralized_pg=True. The caller
    is responsible for constructing a separate eval ProcessGroupCollection and wiring it
    through GlobalState or the evaluate() call. See eval_context_parallel_rebinding.py
    and the examples/training_features/decentralized_pg/pretrain_qwen3_eval_cp.py showcase."""

    @property
    def lazy_init(self) -> bool:
        return self.lazy_mpu_init

    @lazy_init.setter
    def lazy_init(self, value: bool) -> None:
        self.lazy_mpu_init = value


@dataclass(kw_only=True)
class RerunStateMachineConfig(MTrainRerunStateMachineConfig):
    """Configuration for the rerun state machine used for result validation or stats."""

    rerun_mode: Literal["disabled", "validate_results", "report_determinism_stats"] = "disabled"
    """Use re-run engine to validate results (default) or to emit stats
    on variability of computations due to non-deterministic algorithms."""

    spiky_loss_factor: float = 10.0
    """Factor for detecting spiky loss. A loss is considered spiky if it exceeds
    this multiple of the max observed loss over the sample window."""


@dataclass(frozen=True)
class OptimizerConfigOverrideProviderContext:
    """Context for providing config overrides."""

    scheduler_config: "SchedulerConfig"
    optimizer_config: OptimizerConfig
    model: Union[MegatronModule, list[MegatronModule]]


@dataclass
class OptimizerConfigOverrideProvider:
    """Abstract base class for providing config overrides."""

    def build_config_overrides(
        self, context: OptimizerConfigOverrideProviderContext
    ) -> dict[ParamKey, ParamGroupOverride] | None:
        """Build optimizer parameter-group overrides.

        Args:
            context: Scheduler, optimizer, and model context for override construction.

        Returns:
            Mapping from ``ParamKey`` matchers to per-group optimizer overrides, or ``None``
            if no overrides are needed.
        """
        config_overrides = get_standard_config_overrides(config=context.optimizer_config)
        return config_overrides if config_overrides else None


@dataclass
class GPTDatasetConfig(MCoreGPTDatasetConfig, DataloaderConfig):
    """Megatron Core GPTDatasetConfig with deferred post-init.

    This class inherits from MCore's GPTDatasetConfig and DataloaderConfig but defers the
    execution of post_init() until finalize() is explicitly called. This allows
    for field modifications after construction but before computed fields are calculated.
    """

    seq_length: int = field(kw_only=True)
    """Bridge-facing sequence length copied to Megatron Core during ``finalize()``."""

    data_path: str | list[str] | None = None
    """CLI-friendly alternative to ``blend``.  Accepts a single path string,
    a space-separated multi-path string, or a list of paths (with optional
    interleaved weights, matching Megatron-LM ``--data-path`` semantics).
    Converted to ``blend`` automatically during ``finalize()``."""

    per_dataset_sequences_path: str | None = None
    """Path to a JSON file containing precomputed sequence and document counts
    per dataset path.  The file is generated by
    ``tools/build_sequences_per_dataset.py`` from Megatron-LM.  When provided,
    the JSON is loaded and passed as ``sequences_per_dataset`` during
    ``finalize()``, which speeds up dataloader initialization by skipping
    per-dataset index file reads."""

    def __init__(
        self,
        seq_length: int | None = None,
        skip_getting_attention_mask_from_dataset: bool = True,
        data_path: str | list[str] | None = None,
        per_dataset_sequences_path: str | None = None,
        *args,
        **kwargs,
    ):
        """
        Args:
            seq_length (int | None): The sequence length.
            skip_getting_attention_mask_from_dataset (bool): if set, the dataset will pass a None attention mask
                and the attention mask is autogenerated from the attn backend.
            data_path: CLI-friendly data path(s). Converted to ``blend`` in ``finalize()``.
            per_dataset_sequences_path: Path to a JSON file with precomputed sequence/document
                counts per dataset.  Converted to ``sequences_per_dataset`` in ``finalize()``.
        """
        self.skip_getting_attention_mask_from_dataset = skip_getting_attention_mask_from_dataset
        self.data_path = data_path
        self.per_dataset_sequences_path = per_dataset_sequences_path

        if seq_length is not None:
            kwargs["sequence_length"] = seq_length
        elif "sequence_length" not in kwargs:
            raise ValueError("Either `seq_length` or `sequence_length` must be provided.")

        dataloader_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in DataloaderConfig.__dataclass_fields__}
        MCoreGPTDatasetConfig.__init__(self, *args, **kwargs)
        DataloaderConfig.__init__(self, **dataloader_kwargs)
        self.seq_length = self.sequence_length

    def __post_init__(self) -> None:
        """Skip MCore post_init during initial construction.

        The original post_init logic is deferred until finalize() is called.
        """
        pass

    def to_cfg_dict(self) -> dict[str, Any]:
        """Serialize the Bridge-facing fields without MCore's internal sequence-length copy."""
        config_dict = {
            "_target_": f"{self.__class__.__module__}.{self.__class__.__qualname__}",
        }
        for config_field in fields(self):
            if config_field.name.startswith("_") or config_field.name == "sequence_length":
                continue
            config_dict[config_field.name] = Container._convert_value_to_dict(getattr(self, config_field.name))
        return config_dict

    def finalize(self) -> None:
        """Execute the deferred MCore validation and Bridge-specific checks.

        This method runs Megatron Core's tokenizer-free ``GPTDatasetConfig`` checks
        and then performs Bridge-specific validation. The tokenizer is bound later
        during setup; ``BlendedMegatronDatasetBuilder`` runs the full ``validate()``
        before building datasets.
        """
        self.sequence_length = self.seq_length

        if self.blend is None and self.data_path is not None:
            from megatron.core.datasets.utils import get_blend_from_list

            if isinstance(self.data_path, str):
                paths = self.data_path.split()
            else:
                paths = list(self.data_path)
            self.blend = get_blend_from_list(paths)

        # Load sequences_per_dataset from JSON file if path is provided
        if self.per_dataset_sequences_path is not None and self.sequences_per_dataset is None:
            with open(self.per_dataset_sequences_path, "r") as f:
                self.sequences_per_dataset = json.load(f)

        # Run MCore's checks that do not need the tokenizer.
        if hasattr(MCoreGPTDatasetConfig, "validate_without_tokenizer"):
            MCoreGPTDatasetConfig.validate_without_tokenizer(self)
        else:
            # Older dev validates the blend before the tokenizer is available.
            super(MCoreGPTDatasetConfig, self).__post_init__()

        assert self.reset_position_ids is not None, "reset_position_ids must be defined."
        assert self.reset_attention_mask is not None, "reset_attention_mask must be defined."
        assert self.eod_mask_loss is not None, "eod_mask_loss must be defined."

        DataloaderConfig.finalize(self)


@dataclass
class GPTFIMDatasetConfig(GPTDatasetConfig):
    """Configuration object forGPT FIM datasets"""

    def __init__(
        self,
        fim_rate: float = None,
        fim_spm_rate: float = None,
        fim_extra_tokens: Dict = None,
        fim_split_sample: Optional[str] = None,
        fim_fragment_rate: Optional[float] = None,
        fim_no_prefix: Optional[str] = None,
        **kwargs,
    ):
        """
        Args:
            fim_rate: float: probability to convert a training sample into a FIM format.
            fim_spm_rate (float): probability that the a FIM sample uses the SPM format over the PSM format.
            fim_extra_tokens (Dict): should consist of prefix, middle, suffix, PAD, and EOD tokens.
            fim_split_sample (str): string around which to split the sample for FIM.
            fim_fragment_rate (float): rate of FIM on each fragment when split_sample is not None.
            fim_no_prefix (str): do not apply FIM to fragments that start with this prefix.
        """
        self.fim_data = True
        self.fim_rate = fim_rate
        self.fim_spm_rate = fim_spm_rate
        self.fim_extra_tokens = fim_extra_tokens
        self.fim_split_sample = fim_split_sample
        self.fim_fragment_rate = fim_fragment_rate
        self.fim_no_prefix = fim_no_prefix

        super().__init__(**kwargs)


@dataclass
class MockGPTDatasetConfig(GPTDatasetConfig):
    """Modifies GPTDatasetConfig to enforce necessary options for creating a mock dataset."""

    def __init__(
        self,
        seq_length: int,
        **kwargs,
    ):
        super().__init__(seq_length=seq_length, **kwargs)

    def finalize(self):
        """ """
        # Raise TypeError if `blend` or `blend_per_split` is not None
        if self.__dict__.get("blend", None):
            raise TypeError("got an unexpected keyword argument 'blend'")
        if self.__dict__.get("blend_per_split", None):
            raise TypeError("got an unexpected keyword argument 'blend_per_split'")
        if self.__dict__.get("blend", None) and self.__dict__.get("blend_per_split", None):
            raise TypeError("got an unexpected keyword argument")

        # Drop `blend` and `blend_per_split` from __dict__
        self.__dict__.pop("blend", None)
        self.__dict__.pop("blend_per_split", None)

        return super().finalize()


@dataclass(kw_only=True)
class SchedulerConfig(MTrainSchedulerConfig):
    """Configuration settings for the learning rate scheduler and weight decay."""

    max_steps: int | None = None
    """Number of steps used to configure schedules during shortened test runs.

    Set this to ``y`` together with ``TrainingConfig.train_iters=x`` when a
    test should run only the first ``x`` steps of a full ``y``-step training
    run. This keeps the learning-rate and weight-decay schedules the same as
    the full ``y``-step run. ``max_steps`` must be greater than or equal to
    ``train_iters``. When unset, existing scheduler behavior is unchanged.
    """

    def finalize(self) -> None:
        """Post-initialization checks for scheduler config."""
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueError(f"scheduler.max_steps must be positive, got {self.max_steps}.")

        if self.start_weight_decay is not None:
            assert self.start_weight_decay >= 0.0, "start_weight_decay should be positive."
            assert self.end_weight_decay >= self.start_weight_decay

        if self.override_opt_param_scheduler:
            assert not self.use_checkpoint_opt_param_scheduler, "both override and use-checkpoint are set."

        # Validate mutual exclusivity between iteration-based and sample-based scheduler fields
        has_iter_fields = (
            self.lr_decay_iters is not None or self.lr_warmup_iters != 0 or self.lr_wsd_decay_iters is not None
        )
        has_sample_fields = (
            self.lr_decay_samples is not None or self.lr_warmup_samples != 0 or self.lr_wsd_decay_samples is not None
        )

        assert not (has_iter_fields and has_sample_fields), (
            f"Cannot mix iteration-based and sample-based scheduler fields. "
            f"Found iteration fields: lr_decay_iters={self.lr_decay_iters}, lr_warmup_iters={self.lr_warmup_iters}, lr_wsd_decay_iters={self.lr_wsd_decay_iters}. "
            f"Found sample fields: lr_decay_samples={self.lr_decay_samples}, lr_warmup_samples={self.lr_warmup_samples}, lr_wsd_decay_samples={self.lr_wsd_decay_samples}. "
            f"Use either iteration fields OR sample fields, not both."
        )

        # Validate mutual exclusivity between lr_warmup_fraction and specific warmup fields
        if self.lr_warmup_fraction is not None:
            assert self.lr_warmup_iters == 0 and self.lr_warmup_samples == 0, (
                f"Cannot specify lr_warmup_fraction={self.lr_warmup_fraction} with lr_warmup_iters={self.lr_warmup_iters} or lr_warmup_samples={self.lr_warmup_samples}. "
                f"Use either lr_warmup_fraction OR lr_warmup_iters OR lr_warmup_samples."
            )


@dataclass(kw_only=True)
class TrainingConfig(MTrainTrainingConfig):
    """Configuration settings related to the training loop and validation."""

    num_epochs: float | None = None
    """Number of passes over a finite training dataset. Supports fractional epochs."""

    _train_iters_from_num_epochs: bool = field(default=False, init=False, repr=False)

    check_optimizer_step_success: bool = True
    """Checks optimizer.step() succeeded at each training step ."""

    skip_sync_grad_norm_across_mp: bool = False
    """Skips syncing the grad norm across the model parallel group."""

    # ---------------- Validation config. ----------------

    eval_iters: int | None = None
    """Number of iterations to run for evaluation validation/test for. Deprecated in favor of ValidationConfig."""

    eval_interval: int | None = None
    """Interval between running evaluation on validation set. Deprecated in favor of ValidationConfig."""

    skip_train: bool | None = None
    """If set, bypass the training loop, optionally do evaluation for validation/test, and exit. Deprecated in favor of ValidationConfig."""

    def finalize(self) -> None:
        """Validate training mode specification and calculate train_iters from train_samples if needed."""
        has_train_iters = self.train_iters is not None
        has_train_samples = self.train_samples is not None
        has_num_epochs = self.num_epochs is not None
        num_training_modes = sum(
            (
                has_train_iters and not self._train_iters_from_num_epochs,
                has_train_samples,
                has_num_epochs,
            )
        )

        assert num_training_modes > 0, "One of train_iters, train_samples, or num_epochs must be provided"
        assert num_training_modes == 1, "Cannot specify more than one of train_iters, train_samples, or num_epochs"
        if has_num_epochs:
            assert self.num_epochs > 0, "num_epochs must be a positive number"
            assert self.rampup_batch_size is None, "Batch size rampup not supported with epoch-based training"
            assert self.global_batch_size is not None, "global_batch_size must be set when using num_epochs"
        if has_train_samples:
            assert self.train_samples > 0, "train_samples must be positive"
            assert self.rampup_batch_size is None, "Batch size rampup not supported with sample-based training yet"

            # Calculate train_iters from train_samples (rampup_batch_size already validated as None)
            assert self.global_batch_size is not None, "global_batch_size must be set when using train_samples"
            self.train_iters = self.train_samples // self.global_batch_size
            print_rank_0(f"Setting training iterations to {self.train_iters} based on {self.train_samples} samples")


@dataclass(kw_only=True)
class CheckpointConfig(MTrainCheckpointConfig):
    """Configuration settings for model checkpointing (saving and loading)."""

    stage_precision_aware_optimizer_state_on_cpu: bool = False
    """Stage expanded precision-aware Transformer Engine optimizer state on CPU.

    Enable this when reduced-precision Adam state fits during training but its
    portable FP32 checkpoint representation would exceed available GPU memory.
    The checkpoint values and dtypes are unchanged; only their device during
    state-dict construction is affected. Supported only for ``torch_dist``
    checkpoints.
    """

    pretrained_checkpoint: Optional[str] = None
    """Directory containing a pretrained model checkpoint for finetuning.

    This can be either:
      - A parent checkpoint directory (e.g. ``/checkpoints/my_model/``) that
        contains tracker files (``latest_train_state.pt``) and ``iter_*``
        subdirectories.
      - A specific iteration directory (e.g.
        ``/checkpoints/my_model/iter_0001000/``) that directly contains the
        checkpoint payload (``run_config.yaml``, weight shards, etc.).
    """

    storage_writers_per_rank: int = 1
    """Number of storage writers per rank for torch_dist checkpoint format.
    Affects the number of checkpoint files: saving_ranks * storage_writers_per_rank."""

    use_persistent_ckpt_worker: bool = True
    """Use a persistent background worker for async checkpoint saves. When enabled, creates a dedicated
    worker thread/process for handling async saves. When disabled, uses temporal workers that are
    created and destroyed for each save operation."""

    async_write_results_mp_mode: str = "fork"
    """Multiprocessing start method for the async write results queue.
    Options: ``"fork"`` (default), ``"spawn"``, ``"forkserver"``."""

    strict_fsdp_dtensor_load: bool = False
    """Whether to enforce strict loading for FSDP DTensor checkpoints. When False, allows partial loading."""

    save_rng_state_per_dp_rank: bool = False
    """Save distinct RNG states for data-parallel ranks whose runtime RNG streams can diverge."""

    custom_manager_class: str | None = None
    """Fully qualified class name for a custom CheckpointManager implementation.

    When set, checkpoint operations will instantiate and delegate to this class instead of the default
    checkpoint manager. The custom class must implement the `CheckpointManager` protocol
    defined in `megatron.bridge.training.checkpointing`.

    Example: ``'mypackage.checkpoint.MyCheckpointManager'``
    """

    dist_ckpt_workers: int = 1
    """Specifies the number of distributed checkpoint workers for asynchronous saving."""

    also_save_hf_checkpoint: bool = False
    """Whether to export an additional HuggingFace artifact alongside each Megatron checkpoint.

    When enabled, the native Megatron checkpoint under each ``iter_*/`` directory keeps the same
    behavior as normal checkpoint saves.  In addition, model weights are exported as HuggingFace
    ``*.safetensors`` under ``iter_*/hf/`` together with HF ``config.json`` / tokenizer /
    (optional) custom modeling files.

    When ``cfg.peft`` is configured, the extra HF export writes a HuggingFace
    PEFT-compatible ``adapter_model.safetensors`` + ``adapter_config.json`` instead of the
    full base weights.

    Warning:
        Full-model HF export is synchronous and runs on the checkpoint save critical path.  It can
        considerably slow down checkpoint saving and is intended for small models or debugging.
        For larger models, prefer a separate background conversion job that scans for new native
        Megatron checkpoints and exports HF weights outside the training step.
    """

    hf_source_path: Optional[str] = None
    """Override for the HuggingFace model identifier (or local path) used as a template when
    saving/loading checkpoints with ``also_save_hf_checkpoint=True`` (or when ``pretrained_checkpoint``
    points to a HuggingFace directory).

    When unset, Bridge resolves a source in this order (see training checkpointing helpers):
      1. the source recorded on ``cfg.model`` by recipes / AutoBridge (preferred):
         ``extra_checkpoint_metadata["hf_model_id"]`` for builder-backed configs, ``hf_model_id`` for providers;
      2. ``cfg.tokenizer.tokenizer_model`` (fallback; may refer to tokenizer assets rather than model ids).

    Explicit ``hf_source_path`` always overrides both when set.
    """

    hf_trust_remote_code: bool = False
    """Whether to trust remote code when constructing the ``AutoBridge`` for HF save/load.
    Required for models with custom modeling files."""

    hf_distributed_save: bool = False
    """When ``also_save_hf_checkpoint=True``, enable distributed weights saving where multiple ranks
    share the safetensors write workload. See ``SafeTensorsStateSource.save_generator``."""

    hf_save_every_n_ranks: int = 1
    """Interval for saving HF safetensors shards across ranks in distributed mode.
    Only effective when ``hf_distributed_save=True``."""

    def finalize(self) -> None:
        """Post-initialization checks for checkpoint config."""
        if self.pretrained_checkpoint is not None:
            from megatron.bridge.training.utils.checkpoint_utils import file_exists

            assert file_exists(self.pretrained_checkpoint), (
                f"Pretrained checkpoint {self.pretrained_checkpoint} does not exist"
            )

        if self.load_main_params_from_ckpt:
            assert not self.load_optim, "load_main_params_from_ckpt must be used with load_optim=False"

        if self.stage_precision_aware_optimizer_state_on_cpu and self.ckpt_format != "torch_dist":
            raise ValueError("stage_precision_aware_optimizer_state_on_cpu=True requires ckpt_format='torch_dist'.")

        if self.async_save:
            assert self.save is not None, "async_save is enabled, but save is not set. Set save to a valid path."
            assert self.use_persistent_ckpt_worker, "async_save requires use_persistent_ckpt_worker=True."

        if self.save_retain_interval is not None:
            if self.save_retain_interval <= 0:
                raise ValueError("save_retain_interval must be positive.")
            if self.save_interval is None or self.save_interval <= 0:
                raise ValueError("save_retain_interval requires a positive save_interval.")
            if self.save_retain_interval % self.save_interval != 0:
                raise ValueError("save_retain_interval must be divisible by save_interval.")
            if self.most_recent_k != -1:
                raise ValueError("save_retain_interval and most_recent_k cannot be enabled together.")

        if self.also_save_hf_checkpoint:
            if self.ckpt_format == "fsdp_dtensor":
                raise ValueError(
                    "also_save_hf_checkpoint=True is not supported together with ckpt_format='fsdp_dtensor'. "
                    "Use ckpt_format='torch_dist' when exporting additional HF weights during training."
                )
            if self.non_persistent_ckpt_type == "local":
                raise ValueError(
                    "also_save_hf_checkpoint=True is not compatible with local non-persistent checkpoints. "
                    "Use non_persistent_ckpt_type='global' or disable non-persistent saving."
                )

        # Validate ckpt_step if specified
        if self.ckpt_step is not None:
            if self.load is None:
                raise ValueError(
                    f"ckpt_step={self.ckpt_step} specified but checkpoint.load is None. "
                    f"Please set checkpoint.load to the base checkpoint directory."
                )


@dataclass(kw_only=True)
class LoggerConfig(MTrainLoggerConfig):
    """Configuration settings for logging, including TensorBoard and WandB."""

    skip_train_metrics_log: bool = False
    """Skips logging of training metrics to all logging backends and to the console as well."""

    timing_log_level: Literal[-1, 0, 1, 2] = 0
    """Granularity level to measure and report timing.
    -1: To disable timing logging as the timer start from 0 and above.
    0: report only iteration time and make sure timing does not introduce extra overhead.
    1: report timing for operations that are executed very limited times (basically once) during each iteration
        (such as gradient all-reduce)
    2: report timing for operations that migh be executed numerous times during each iteration.
    Note that setting the level to 1 or 2 might cause increase in iteration time.
    """

    mlflow_experiment: Optional[str] = None
    """The MLFlow experiment name."""

    mlflow_run_name: Optional[str] = None
    """The MLFlow run name."""

    mlflow_tracking_uri: Optional[str] = None
    """Optional MLFlow tracking URI."""

    mlflow_tags: Optional[dict[str, str]] = None
    """Optional tags to apply to the MLFlow run."""

    mlflow_description: Optional[str] = None
    """Optional description for the MLFlow run, rendered in the UI Description panel."""

    mlflow_log_artifacts: bool = True
    """Whether to upload checkpoint artifacts to MLFlow via HTTP after each save."""

    comet_project: Optional[str] = None
    """The Comet ML project name. Comet logging is disabled when this is None."""

    comet_experiment_name: Optional[str] = None
    """The Comet ML experiment name."""

    comet_workspace: Optional[str] = None
    """The Comet ML workspace. If not set, uses the default workspace for the API key."""

    comet_api_key: Optional[str] = None
    """The Comet ML API key. Can also be set via COMET_API_KEY environment variable."""

    comet_tags: Optional[list[str]] = None
    """Optional list of tags to apply to the Comet ML experiment."""

    logging_level: int | None = None
    """Logging level. When unset, use the environment override or default to INFO."""

    def finalize(self) -> None:
        """Validate logger settings and optional MLFlow dependency."""
        if self.mlflow_experiment and (self.mlflow_run_name is None or self.mlflow_run_name == ""):
            raise ValueError("Set logger.mlflow_run_name when enabling MLFlow logging.")

        using_mlflow = any(
            [
                self.mlflow_experiment,
                self.mlflow_run_name,
                self.mlflow_tracking_uri,
                self.mlflow_tags,
                self.mlflow_description,
            ]
        )

        if using_mlflow:
            try:
                import importlib

                importlib.import_module("mlflow")
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "MLFlow logging is configured, but the 'mlflow' package is not installed. "
                    "Install it via pip install mlflow or uv add mlflow"
                ) from exc

        if self.comet_project and (self.comet_experiment_name is None or self.comet_experiment_name == ""):
            raise ValueError("Set logger.comet_experiment_name when enabling Comet ML logging.")

        using_comet = any(
            [
                self.comet_project,
                self.comet_experiment_name,
                self.comet_workspace,
                self.comet_api_key,
                self.comet_tags,
            ]
        )

        if using_comet:
            try:
                import importlib

                importlib.import_module("comet_ml")
            except ModuleNotFoundError as exc:
                raise ModuleNotFoundError(
                    "Comet ML logging is configured, but the 'comet_ml' package is not installed. "
                    "Install it via pip install comet-ml or uv add comet-ml"
                ) from exc


@dataclass(kw_only=True)
class ProfilingConfig(MTrainProfilingConfig):
    """Configuration settings for profiling the training process."""

    profile_ranks: list[int] = field(default_factory=lambda: [0])
    """Ranks to capture in memory snapshots / nsys / pytorch profiler.

    An empty list captures on all ranks, including memory snapshots and
    allocator history. Default ``[0]`` gives rank-0 capture
    whenever ``record_memory_history=True`` or an nsys/pytorch profiler is
    enabled, with no further override required.
    """

    memory_snapshot_path: str = "/nemo_run/snapshot.pickle"
    """Path the per-rank pickle is written to (``_{rank}`` is inserted before
    the extension). Defaults to ``/nemo_run/snapshot.pickle`` so the file lands
    directly under the NeMo-Run experiment directory (bound at ``/nemo_run``
    inside the container). Override for non-NeMo-Run setups.
    """

    def finalize(self) -> None:
        """Validate profiling configuration."""
        assert not (self.use_pytorch_profiler and self.use_nsys_profiler), (
            "Exactly one of pytorch or nsys profiler should be enabled, not both, when ProfilingConfig is active."
        )
        assert self.profile_step_start >= 0, f"profile_step_start must be >= 0, got {self.profile_step_start}"
        assert self.profile_step_end >= 0, f"profile_step_end must be >= 0, got {self.profile_step_end}"
        assert self.profile_step_end > self.profile_step_start, (
            f"profile_step_end ({self.profile_step_end}) must be > profile_step_start ({self.profile_step_start})"
        )


@dataclass(kw_only=True)
class TensorInspectConfig:
    """Configuration for Nvidia-DL-Framework-Inspect integration."""

    enabled: bool = False
    """Enable tensor inspection and statistics collection."""

    features: dict[str, Any] | str | Path | None = None
    """Feature configuration as a Python dict or a YAML file path."""

    feature_dirs: list[str] | None = None
    """Directories containing feature implementations (searched recursively)."""

    allow_custom_feature_dirs: bool = False
    """Allow user-provided feature implementation directories."""

    log_dir: str | None = None
    """Root directory to store inspection logs/statistics. Defaults to checkpoint save dir if unset."""

    init_training_step: int = 0
    """Initial training step for the inspector (used when resuming)."""

    _feature_dirs_from_default: bool = field(default=False, init=False, repr=False)

    def finalize(self) -> None:
        """Populate sensible defaults when inspection is enabled.

        - If feature_dirs is unset, default to the installed TransformerEngine
          debug features package path (transformer_engine.debug.features), when available.
        """
        if not self.enabled:
            return
        if not self.feature_dirs:
            try:
                import importlib

                te_features_mod = importlib.import_module("transformer_engine.debug.features")
                te_features_dir = Path(te_features_mod.__file__).parent
                if te_features_dir.exists():
                    self.feature_dirs = [str(te_features_dir)]
                    self._feature_dirs_from_default = True
            except Exception:
                pass


@dataclass
class FaultToleranceConfig:
    """Configuration settings related to fault tolerance mechanisms (NVIDIA internal use)."""

    enable_ft_package: bool = False
    """If set, Fault Tolerance package is enabled. Note: This feature is for Nvidia internal use only."""

    calc_ft_timeouts: bool = False
    """If set, FT package will try to automatically compute the timeouts.
    Note: This feature is for Nvidia internal use only.
    """

    simulate_fault: bool = False
    """Sets a simulated fault for fault tolerance. NOTE: This if for fault tolerance testing only."""

    simulated_fault_type: Literal["rank_hung", "rank_killed", "random"] = "random"
    """How the simulated fault should behave. 'random' will randomly choose one of the other two options."""

    simulated_fault_rank: Optional[int] = None
    """Rank on which simulated fault should occur."""

    simulated_fault_base_delay: int = 0
    """Base delay before simulated fault thread is started. A small random delay is added to this."""


@dataclass(kw_only=True)
class StragglerDetectionConfig(MTrainStragglerDetectionConfig):
    """Configuration settings for detecting and logging GPU stragglers."""

    enable_straggler_on_startup: bool = True
    """If set, StragglerDetector is enabled on startup."""


@dataclass
class NVRxStragglerDetectionConfig:
    """Configuration settings for NVIDIA Resiliency Extension straggler detection."""

    enabled: bool = False
    """Enable NVRx straggler detection."""

    report_time_interval: float = 300.0
    """Interval [seconds] of the straggler check."""

    calc_relative_gpu_perf: bool = True
    """Calculate relative GPU performance scores."""

    calc_individual_gpu_perf: bool = True
    """Calculate individual GPU performance scores."""

    num_gpu_perf_scores_to_print: int = 5
    """How many best and worst perf scores to print (0 - does not print periodically,
    but only if stragglers are detected)."""

    gpu_relative_perf_threshold: float = 0.7
    """Threshold for relative GPU performance scores."""

    gpu_individual_perf_threshold: float = 0.7
    """Threshold for individual GPU performance scores."""

    stop_if_detected: bool = False
    """Set to True, to terminate the workload if stragglers are detected."""

    enable_logging: bool = True
    """Set to True, to log GPU performance scores."""

    profiling_interval: int = 1
    """Profiling interval passed to straggler.Detector.initialize."""

    logger_name: str = "megatron.bridge.NVRxStragglerDetection"
    """Logger name for straggler detection messages."""

    def finalize(self) -> None:
        """Validate NVRx straggler detection configuration."""
        if self.enabled:
            if not (self.calc_relative_gpu_perf or self.calc_individual_gpu_perf):
                raise ValueError(
                    "At least one of calc_relative_gpu_perf or calc_individual_gpu_perf must be True "
                    "when NVRx straggler detection is enabled."
                )
            if self.report_time_interval <= 0:
                raise ValueError("report_time_interval must be positive.")
            if not (0.0 <= self.gpu_relative_perf_threshold <= 1.0):
                raise ValueError("gpu_relative_perf_threshold must be between 0.0 and 1.0.")
            if not (0.0 <= self.gpu_individual_perf_threshold <= 1.0):
                raise ValueError("gpu_individual_perf_threshold must be between 0.0 and 1.0.")


@dataclass
class InProcessRestartConfig:
    """Configuration settings for NVIDIA Resiliency Extension in-process restart functionality."""

    enabled: bool = False
    """Enable in-process restart mechanism from nvidia-resiliency-ext."""

    max_iterations: Optional[int] = None
    """Maximum number of in-process restart iterations."""

    monitor_thread_interval: float = 1.0
    """Monitoring interval (in seconds) for the monitoring thread."""

    monitor_process_interval: float = 1.0
    """Monitoring interval (in seconds) for the monitoring process."""

    progress_watchdog_interval: float = 1.0
    """Interval (in seconds) for automatic progress watchdog timestamp updates."""

    heartbeat_interval: float = 30.0
    """Monitoring interval (in seconds) for detecting unresponsive ranks."""

    soft_timeout: float = 60.0
    """Soft progress timeout (in seconds)."""

    hard_timeout: float = 90.0
    """Hard progress timeout (in seconds)."""

    heartbeat_timeout: float = 60.0
    """Timeout (in seconds) for a missing rank detection heartbeat."""

    barrier_timeout: float = 120.0
    """Timeout (in seconds) for internal distributed barrier."""

    completion_timeout: float = 120.0
    """Timeout (in seconds) for barrier on completion on all ranks."""

    last_call_wait: float = 1.0
    """Time interval (in seconds) for other ranks to report concurrent terminal failures."""

    termination_grace_time: float = 1.0
    """Interval (in seconds) between SIGTERM and SIGKILL issued on hard timeout."""

    granularity: Literal["node", "rank"] = "node"
    """Granularity for in-process restart."""

    active_world_size: Optional[int] = None
    """The number of ranks initially executing the workload.
    The remaining ranks from the allocation are set aside as warm reserve.
    If None, defaults to WORLD_SIZE environment variable."""

    empty_cuda_cache: bool = True
    """Empty CUDA cache during restart finalization."""

    max_rank_faults: Optional[int] = None
    """Maximum number of rank faults allowed before terminating the job."""

    monitor_process_logdir: Optional[str] = None
    """Directory for monitor process log files. If None, monitor process logging is disabled."""


# ---------------- Container config (standalone top-level config) ----------------
@dataclass(kw_only=True)
class ConfigContainer(Container):
    """Top-level container holding all configuration objects."""

    env_vars: dict[str, str | int | float | bool] = field(default_factory=dict)
    """Environment variable defaults applied before runtime config finalization.

    Values already present in the process environment take precedence, allowing
    launchers and users to override recipe defaults.
    """

    rng: RNGConfig = field(default_factory=RNGConfig)
    rerun_state_machine: RerunStateMachineConfig = field(default_factory=RerunStateMachineConfig)
    train: TrainingConfig
    model: (
        GPTModelProvider
        | T5ModelProvider
        | HybridModelProvider
        | MegatronMIMOProvider
        | GPTModelConfig
        | HybridModelConfig
    )
    optimizer: OptimizerConfig
    optimizer_config_override_provider: OptimizerConfigOverrideProvider = field(
        default_factory=OptimizerConfigOverrideProvider
    )
    ddp: DistributedDataParallelConfig = field(default_factory=DistributedDataParallelConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    scheduler: SchedulerConfig
    dataset: (
        GPTDatasetConfig
        | GPTSFTDatasetConfig
        | DirectHFSFTDatasetConfig
        | EnergonDatasetConfig
        | MockVLMSFTDatasetConfig
        | DPODatasetConfig
        | DatasetProvider
    )
    logger: LoggerConfig
    tokenizer: TokenizerConfig
    checkpoint: CheckpointConfig
    dist: DistributedInitConfig = field(default_factory=DistributedInitConfig)
    ft: Optional[FaultToleranceConfig] = None
    straggler: Optional[StragglerDetectionConfig] = None
    nvrx_straggler: Optional[NVRxStragglerDetectionConfig] = None
    profiling: ProfilingConfig = field(default_factory=ProfilingConfig)
    peft: Optional[PEFT] = None
    dpo: Optional[DPOLossConfig] = None
    comm_overlap: Optional[CommOverlapConfig] = None
    mixed_precision: Optional[Union[MixedPrecisionConfig, str]] = None
    tensor_inspect: TensorInspectConfig | None = None
    inprocess_restart: Optional[InProcessRestartConfig] = None
    _checkpoint_load_required: bool = field(default=False, init=False, repr=False)

    def get_data_parallel_size(self, world_size: int) -> int:
        """Calculate the data parallel size based on the model configuration."""
        model_cfg = self.model
        if hasattr(model_cfg, "dist_train") and getattr(model_cfg.dist_train, "use_dist_train", False) is True:
            # use language world size to calculate data parallel size for dist train
            world_size = model_cfg.dist_train.language_world_size
        total_model_size = (
            model_cfg.tensor_model_parallel_size
            * model_cfg.pipeline_model_parallel_size
            * model_cfg.context_parallel_size
        )
        assert world_size % total_model_size == 0, f"""
        world size ({world_size}) is not divisible by total_model_size ({model_cfg.tensor_model_parallel_size=} * {model_cfg.pipeline_model_parallel_size=} * {model_cfg.context_parallel_size=})
        """
        return world_size // total_model_size

    def set_data_parallel_size(self) -> None:
        """Calculate and set data_parallel_size for this config and comm_overlap config.

        This method calculates the data parallel size needed by setup methods, without
        triggering full validation or finalization of Megatron Core configs.
        """
        # Calculate data parallel size (needed for comm overlap setup)
        world_size = get_world_size_safe()
        self.data_parallel_size = self.get_data_parallel_size(world_size)

        # Set data_parallel_size on comm_overlap config if present
        if self.comm_overlap is not None:
            self.comm_overlap.data_parallel_size = self.data_parallel_size

    def _validate_and_apply_deterministic_mode(self) -> None:
        """Apply and validate deterministic mode requirements.

        This enforces restrictions and settings that must hold when
        the model is configured to run in deterministic mode.
        """
        if not getattr(self.model, "deterministic_mode", False):
            return

        # Megatron-Core's --deterministic-mode setup, so both frameworks enforce the same rules.
        apply_determinism_to_args(
            SimpleNamespace(
                cross_entropy_loss_fusion=getattr(self.model, "cross_entropy_loss_fusion", False),
                tp_comm_overlap=self.comm_overlap.tp_comm_overlap if self.comm_overlap is not None else False,
                moe_router_fusion=getattr(self.model, "moe_router_fusion", False),
                moe_router_aux_loss_fusion=getattr(self.model, "moe_router_aux_loss_fusion", None),
            )
        )

    def _validate_and_apply_megatron_fsdp_configs(self) -> None:
        """Validate and apply configuration required by the selected Megatron-FSDP version."""
        megatron_fsdp_version = self.ddp.megatron_fsdp_version
        if megatron_fsdp_version == 1:
            self._validate_and_apply_megatron_fsdp_v1_configs()
        elif megatron_fsdp_version == 2:
            self._validate_and_apply_megatron_fsdp_v2_configs()
        else:
            raise ValueError(f"Unsupported megatron_fsdp_version: {megatron_fsdp_version}")

    def _validate_and_apply_megatron_fsdp_v1_configs(self) -> None:
        """Validate and apply the established MFSDP V1 training contract."""
        # Megatron-FSDP always uses a distributed optimizer.
        if not self.ddp.use_distributed_optimizer or not self.optimizer.use_distributed_optimizer:
            print_rank_0("use_distributed_optimizer=True is required for Megatron-FSDP. Activating...")
        self.ddp.use_distributed_optimizer = True
        self.optimizer.use_distributed_optimizer = True

        if self.optimizer.use_precision_aware_optimizer:
            print_rank_0("Megatron-FSDP installs gradients in `param.decoupled_grad` when using FusedAdam.")
            # Megatron-FSDP uses a decoupled gradient for FusedAdam.
            # Aligned with FusedAdam(use_decoupled_grad=True) and
            # clip_grad_norm(use_decoupled_grad=True)!
            self.ddp.megatron_fsdp_use_decoupled_grad = True

        if self.ddp.average_in_collective and not self.ddp.disable_symmetric_registration:
            print_rank_0("average_in_collective not supported with NCCL symmetric registration. Deactivating...")
            self.ddp.average_in_collective = False

        # reuse_grad_buf_for_mxfp8_param_ag is not implemented for Megatron-FSDP
        if self.ddp.reuse_grad_buf_for_mxfp8_param_ag or self.optimizer.reuse_grad_buf_for_mxfp8_param_ag:
            print_rank_0("reuse_grad_buf_for_mxfp8_param_ag not implemented for Megatron FSDP. Deactivating...")
            self.ddp.reuse_grad_buf_for_mxfp8_param_ag = False
            self.optimizer.reuse_grad_buf_for_mxfp8_param_ag = False

        # Assertions / Guards
        if self.checkpoint.save is not None or self.checkpoint.load is not None:
            # only check if saving or loading
            assert self.checkpoint.ckpt_format == "fsdp_dtensor", (
                "Megatron-FSDP requires the fsdp_dtensor checkpointing format!"
            )
        assert os.getenv("CUDA_DEVICE_MAX_CONNECTIONS") != "1", (
            "FSDP requires CUDA_DEVICE_MAX_CONNECTIONS > 1 or unset."
        )
        if self.ddp.nccl_ub:
            # Without manual registration, UBR is really slow.
            self.ddp.fsdp_manual_registration = True
        else:
            # Only compatible with NCCL UBR.
            assert not self.ddp.fsdp_manual_registration, "DDP.fsdp_manual_registration requires DDP.nccl_ub!"
        sharding_strategies = {self.ddp.data_parallel_sharding_strategy}
        if self.ddp.expert_data_parallel_sharding_strategy is not None:
            sharding_strategies.add(self.ddp.expert_data_parallel_sharding_strategy)
        if sharding_strategies & {"optim_grads", "optim_grads_params"} and self.model.gradient_accumulation_fusion:
            warn_rank_0("Verify that fused gradient accumulation is supported by TransformerEngine for Megatron-FSDP.")
        if self.model.init_model_with_meta_device and sharding_strategies == {"no_shard"}:
            raise ValueError("Meta device initialization is not supported with only no_shard strategies.")
        if "optim_grads_params" in sharding_strategies:
            assert self.train.check_weight_hash_across_dp_replicas_interval is None, (
                "TrainingConfig.check_weight_hash_across_dp_replicas_interval is not "
                "supported with the Megatron-FSDP optim_grads_params sharding strategy"
            )
        assert not self.dist.use_tp_pp_dp_mapping, "use_tp_pp_dp_mapping is not supported with Megatron FSDP"

    def _validate_and_apply_megatron_fsdp_v2_configs(self) -> None:
        """Validate and apply the experimental MFSDP V2 training contract.

        MFSDP V2 owns its sharded parameter and gradient storage, so it must use
        its dedicated optimizer rather than Bridge's distributed-optimizer path.
        Tensor/pipeline parallelism remains unsupported and is rejected here
        before model construction. Checkpoints use the fsdp_dtensor format.
        """
        unsupported_parallelisms = (
            "tensor_model_parallel_size",
            "pipeline_model_parallel_size",
        )
        configured_parallelisms = [
            f"{name}={getattr(self.model, name)}"
            for name in unsupported_parallelisms
            if getattr(self.model, name) != 1
        ]
        if len(configured_parallelisms) > 0:
            raise ValueError("MFSDP V2 requires TP=PP=1; unsupported settings: " + ", ".join(configured_parallelisms))
        if self.model.expert_model_parallel_size > 1:
            if self.model.num_moe_experts is None:
                raise ValueError("MFSDP V2 expert parallelism requires an MoE model.")
        if self.model.virtual_pipeline_model_parallel_size is not None:
            raise ValueError("MFSDP V2 does not currently support multiple model chunks.")
        if self.dist.use_tp_pp_dp_mapping:
            raise ValueError("MFSDP V2 does not support use_tp_pp_dp_mapping.")
        if self.rng.data_parallel_random_init:
            raise ValueError("MFSDP V2 does not support data_parallel_random_init.")
        if self.checkpoint.save is not None or self.checkpoint.load is not None:
            if self.checkpoint.ckpt_format != "fsdp_dtensor":
                raise ValueError("MFSDP V2 requires the fsdp_dtensor checkpointing format.")
        if self.checkpoint.pretrained_checkpoint is not None:
            raise ValueError("MFSDP V2 checkpoint loading is not yet supported.")
        if self.optimizer.loss_scale is not None:
            raise ValueError("MFSDP V2 does not support loss scaling.")
        if self.optimizer.optimizer_cpu_offload:
            raise ValueError("MFSDP V2 does not support optimizer CPU offload.")
        if self.optimizer.use_layer_wise_distributed_optimizer:
            raise ValueError("MFSDP V2 does not support layer-wise distributed optimizer.")
        if self.model.calculate_per_token_loss:
            raise ValueError("MFSDP V2 does not support per-token loss normalization.")
        if self.model.fp4 or self.ddp.fp4_param_gather:
            raise ValueError("MFSDP V2 does not support FP4.")

        self.ddp.use_distributed_optimizer = False
        self.optimizer.use_distributed_optimizer = False
        self.ddp.overlap_grad_reduce = False
        self.ddp.overlap_param_gather = False
        self.optimizer.overlap_param_gather = False
        self.optimizer.overlap_param_gather_with_optimizer_step = False
        self.model.gradient_accumulation_fusion = False
        self.ddp.fsdp_all_gather_in_start_param_sync = False

    def _validate_hf_checkpoint_export_source(self) -> None:
        """Validate that HF sidecar export has a source for HF config/tokenizer assets."""
        if not self.checkpoint.also_save_hf_checkpoint:
            return
        if self.checkpoint.hf_source_path:
            return
        # Builder-backed configs record their source in metadata, providers in hf_model_id.
        metadata = getattr(self.model, "extra_checkpoint_metadata", None) or {}
        if metadata.get("hf_model_id") or getattr(self.model, "hf_model_id", None):
            return
        if getattr(self.tokenizer, "tokenizer_model", None):
            return

        raise ValueError(
            "also_save_hf_checkpoint=True requires an HF source to template config/tokenizer files. "
            "Set cfg.checkpoint.hf_source_path, record the source on cfg.model (AutoBridge and recipes "
            "do this), or set cfg.tokenizer.tokenizer_model when it points at an HF model id."
        )

    def _validate_thd_per_token_loss_mode(self, feature: str) -> None:
        """Constraints shared by every runtime THD packing mode that normalizes loss per token.

        Packed microbatches hold one bin, their token counts differ across ranks, and
        their shapes change every step, hence: micro batch 1, per-token loss with a
        non-averaging collective, no CUDA graphs, and no pipeline parallelism.
        """
        if self.train.micro_batch_size != 1:
            raise ValueError(f"{feature} requires train.micro_batch_size=1.")
        if not self.model.calculate_per_token_loss:
            raise ValueError(f"{feature} requires model.calculate_per_token_loss=True.")
        if self.ddp.average_in_collective:
            raise ValueError(f"{feature} requires ddp.average_in_collective=False.")
        if getattr(self.model, "cuda_graph_impl", None) not in (None, "none") or getattr(
            self.model, "vision_cuda_graph_impl", None
        ) not in (None, "none"):
            raise ValueError(f"{feature} does not support CUDA graphs.")
        if getattr(self.model, "pipeline_model_parallel_size", 1) > 1:
            raise ValueError(f"{feature} does not yet support pipeline parallelism.")

    def _validate_global_batch_packing(self) -> None:
        """Check and complete the configuration for global-batch online packing and dynamic CP.

        ``dataset.enable_global_batch_packing`` drives ``model.sequence_packing_scheduler``
        (``default_dynamic_cp`` when ``model.dynamic_context_parallel`` is set, else
        ``dp_balanced``), the way in-batch packing drives ``variable_seq_lengths``.
        """
        from megatron.bridge.training.global_batch_packing import (
            DYNAMIC_CP_SCHEDULERS,
            probe_global_batch_packing_support,
        )

        feature = "Global-batch packing"
        model = self.model
        if not hasattr(model, "sequence_packing_scheduler"):
            raise ValueError(
                f"{feature}: the pinned Megatron-Core does not expose online sequence packing "
                "(no sequence_packing_scheduler field on the model config)."
            )
        if not getattr(self.dataset, "yields_unpacked_samples", False):
            raise ValueError(
                f"{feature} needs a dataset that yields unpacked per-sample dicts "
                "(tokens/labels/loss_mask/position_ids/original_seq_len/padded_seq_len, one sequence per "
                "sample): GPTSFTDatasetConfig with enable_global_batch_packing=True, or a DatasetProvider whose "
                "yields_unpacked_samples is True."
            )
        dynamic_cp = bool(getattr(model, "dynamic_context_parallel", False))
        scheduler = getattr(model, "sequence_packing_scheduler", None)
        if scheduler is None:
            scheduler = "default_dynamic_cp" if dynamic_cp else "dp_balanced"
            model.sequence_packing_scheduler = scheduler
        if dynamic_cp and scheduler not in DYNAMIC_CP_SCHEDULERS:
            raise ValueError(
                f"model.dynamic_context_parallel requires a dynamic-CP scheduler {DYNAMIC_CP_SCHEDULERS}, "
                f"got model.sequence_packing_scheduler={scheduler!r}."
            )
        if scheduler in DYNAMIC_CP_SCHEDULERS and not dynamic_cp:
            raise ValueError(
                f"model.sequence_packing_scheduler={scheduler!r} requires model.dynamic_context_parallel=True."
            )
        unsupported = probe_global_batch_packing_support(scheduler, dynamic_cp=dynamic_cp)
        if unsupported is not None:
            raise ValueError(f"{feature}: {unsupported}")

        self._validate_thd_per_token_loss_mode(feature)
        if self.dataset.dataloader_type not in ("single", "cyclic"):
            raise ValueError(
                f"{feature} consumes per-sample microbatches; set dataset.dataloader_type to 'single' or 'cyclic' "
                f"(got {self.dataset.dataloader_type!r})."
            )
        if getattr(model, "virtual_pipeline_model_parallel_size", None) not in (None, 1):
            raise ValueError(f"{feature} does not yet support virtual pipeline parallelism.")
        if getattr(self.ddp, "use_megatron_fsdp", False):
            raise ValueError(f"{feature} is not supported with Megatron FSDP.")
        if getattr(model, "max_seqlen_per_dp_cp_rank", None) is None:
            raise ValueError(
                "model.max_seqlen_per_dp_cp_rank must be set explicitly for global-batch packing: it is the token "
                "capacity of one rank per microbatch, so a bin holds at most that many tokens per rank of its CP "
                "group (under dynamic CP, also the length above which a sequence needs a larger group)."
            )

        cp_size = model.context_parallel_size
        pool = cp_size
        if dynamic_cp:
            pool = self.get_data_parallel_size(get_world_size_safe()) * cp_size
            if self.dist.use_decentralized_pg:
                raise ValueError(
                    "model.dynamic_context_parallel requires dist.use_decentralized_pg=False: Megatron-Core resolves "
                    "dynamic CP groups from parallel_state."
                )
            if pool < 2 or pool & (pool - 1):
                raise ValueError(
                    f"Dynamic context parallelism needs a power-of-two dp * cp pool of at least 2, got {pool}."
                )
            min_cp = getattr(model, "min_dynamic_context_parallel_size", 1)
            if min_cp < 1 or min_cp & (min_cp - 1) or min_cp > pool:
                raise ValueError(
                    f"model.min_dynamic_context_parallel_size must be a power of two in [1, dp * cp = {pool}], got {min_cp}."
                )
            self._validate_dynamic_cp_gated_delta_net_heads(pool)
        capacity = pool * model.max_seqlen_per_dp_cp_rank
        seq_length = getattr(self.dataset, "seq_length", None) or model.seq_length
        offline_packing_specs = getattr(self.dataset, "offline_packing_specs", None)
        if getattr(self.dataset, "enable_offline_packing", False) and offline_packing_specs is not None:
            # A sequence of an offline packed row can be as long as the row.
            seq_length = max(seq_length, offline_packing_specs.packed_sequence_size)
        if capacity < seq_length:
            raise ValueError(
                f"Bin capacity too small: {pool} ranks x max_seqlen_per_dp_cp_rank "
                f"{model.max_seqlen_per_dp_cp_rank} = {capacity} tokens < seq_length {seq_length}; the longest sample "
                "could never be scheduled."
            )
        if seq_length > model.seq_length:
            raise ValueError(
                f"Samples of up to {seq_length} tokens (dataset.seq_length or the offline packed row length) exceed "
                f"model.seq_length={model.seq_length}."
            )

    def _validate_dynamic_cp_gated_delta_net_heads(self, pool: int) -> None:
        """Require Gated DeltaNet's heads to split over the largest dynamic CP group, the whole ``dp * cp`` pool.

        Megatron-Core's Gated DeltaNet shards its key and value heads across the context-parallel group of a
        microbatch, and rejects at model construction a pool whose size does not divide them.
        """
        model = self.model
        has_gated_delta_net = "G" in (getattr(model, "hybrid_layer_pattern", None) or "") or getattr(
            model, "experimental_attention_variant", None
        ) in ("gdn", "gated_delta_net")
        if not has_gated_delta_net:
            return
        tp_size = getattr(model, "tensor_model_parallel_size", None) or 1
        for name in ("linear_num_key_heads", "linear_num_value_heads"):
            heads = getattr(model, name, None)
            if heads is not None and (heads // tp_size) % pool:
                raise ValueError(
                    f"Dynamic context parallelism can run a bin on the whole dp * cp pool of {pool} ranks, but Gated "
                    f"DeltaNet splits its {heads // tp_size} heads per tensor-parallel rank (model.{name}={heads}) "
                    "across the bin's group. Use a dp * cp pool that divides them, for example fewer GPUs per job, "
                    "or static context parallelism (model.dynamic_context_parallel=False)."
                )

    def _validate_fixed_thd_dsv4_packing(self) -> None:
        """Require prepacked, fixed-width batches for the fixed-THD DSv4 contract."""
        if getattr(self.dataset, "enable_global_batch_packing", False):
            raise ValueError(
                "Fixed-THD DSv4 consumes prepacked batches and does not run the online scheduler; "
                "dataset.enable_global_batch_packing must be False."
            )
        specs = getattr(self.dataset, "offline_packing_specs", None)
        dataset_kwargs = getattr(self.dataset, "dataset_kwargs", None) or {}
        pad_to_max_length = (
            getattr(self.dataset, "pad_to_max_length", False) is True
            or dataset_kwargs.get("pad_to_max_length", False) is True
        )
        if not (
            getattr(self.dataset, "enable_offline_packing", False) is True
            and specs is not None
            and specs.pad_cu_seqlens
            and pad_to_max_length
        ):
            raise ValueError(
                "Fixed-THD DSv4 requires dataset.enable_offline_packing=True, pad_to_max_length=True, "
                "and offline_packing_specs.pad_cu_seqlens=True."
            )
        if specs.packed_sequence_size != self.model.seq_length:
            raise ValueError("Fixed-THD DSv4 requires offline_packing_specs.packed_sequence_size=model.seq_length.")

    def _apply_global_batch_packing_padding(self, collate_padding_multiple: int) -> None:
        """Push the CP alignment multiple to the dataset that yields unpacked samples."""
        if hasattr(self.dataset, "global_batch_packing_pad_to_multiple_of"):
            self.dataset.global_batch_packing_pad_to_multiple_of = collate_padding_multiple
        dataset_seq_length = getattr(self.dataset, "seq_length", None)
        if dataset_seq_length is not None and dataset_seq_length % collate_padding_multiple:
            raise ValueError(
                f"{type(self.dataset).__name__}.seq_length must be divisible by the CP/SP collate padding multiple "
                f"({collate_padding_multiple}) for global-batch packing."
            )

    def _disable_native_energon_packing_moe_overlap(self) -> None:
        """Disable EP overlap until packed VLM schedule plans preserve every model input."""
        enable_energon_packing = isinstance(self.dataset, EnergonDatasetConfig) and (
            self.dataset.packing_buffer_size is not None
        )
        if not enable_energon_packing:
            return

        # The same request can live on the model, on CommOverlapConfig, and on
        # its resolved user config. CommOverlapConfig.setup() runs after this
        # method and copies its value back to the model, so clearing only the
        # model would allow a stale wrapper value to re-enable the unsafe path.
        overlap_configs: list[object] = [self.model]
        if self.comm_overlap is not None:
            overlap_configs.append(self.comm_overlap)
            resolved_overlap = getattr(self.comm_overlap, "user_comm_overlap_cfg", None)
            if resolved_overlap is not None:
                overlap_configs.append(resolved_overlap)

        overlap_fields = ("overlap_moe_expert_parallel_comm", "delay_wgrad_compute")
        overlap_requested = any(
            getattr(config, field_name, False) is True for config in overlap_configs for field_name in overlap_fields
        )
        if not overlap_requested:
            return

        warnings.warn(
            "Disabling MoE expert-parallel communication overlap and delayed weight-gradient compute because "
            "overlap switches MCore to combined-1F1B schedule-plan execution, but the current VLM path does not "
            "forward visual inputs or packed-sequence metadata through that plan.",
            stacklevel=3,
        )
        for config in overlap_configs:
            for field_name in overlap_fields:
                if hasattr(config, field_name):
                    setattr(config, field_name, False)

    def _validate_dpo_contract(self) -> None:
        """Constraints the DPO loss places on the run."""
        if self.dpo is None:
            raise ValueError("DPO requires dpo to be a DPOLossConfig.")
        if not getattr(self.model, "calculate_per_token_loss", False):
            raise ValueError("DPO requires model.calculate_per_token_loss=True.")
        if self.ddp.average_in_collective:
            raise ValueError("DPO requires ddp.average_in_collective=False.")
        if getattr(self.model, "context_parallel_size", 1) != 1:
            raise ValueError("DPO does not support context parallelism (model.context_parallel_size must be 1).")
        if getattr(self.model, "mtp_num_layers", None):
            raise ValueError("DPO does not support MTP heads (model.mtp_num_layers must be None).")
        row_counts = (
            ("train.micro_batch_size", self.train.micro_batch_size),
            ("train.global_batch_size", self.train.global_batch_size),
            ("validation.eval_micro_batch_size", self.validation.eval_micro_batch_size),
            ("validation.eval_global_batch_size", self.validation.eval_global_batch_size),
        )
        for name, value in row_counts:
            if value is not None and value % 2 != 0:
                raise ValueError(f"DPO requires an even {name} (one pair is two rows), got {value}.")
        if self.dist.eval_context_parallel_size is not None:
            raise ValueError("DPO does not support dist.eval_context_parallel_size.")

    def validate(self) -> None:
        """Performs validation checks on the combined configuration.

        Calculates dependent values like data_parallel_size and scheduler steps.
        Ensures compatibility between different configuration settings.
        """
        from megatron.bridge.training.global_batch_packing import fixed_thd_dsv4_packing_enabled

        _validate_and_sync_distributed_optimizer_settings(self)
        if self.optimizer.optimizer not in ("adam", "sgd") and (
            self.ddp.use_megatron_fsdp or self.dist.use_torch_fsdp2
        ):
            raise ValueError("Emerging optimizers such as Muon do not support Megatron-FSDP or Torch-FSDP2.")

        if self.train.num_epochs is not None and not isinstance(self.dataset, GPTSFTDatasetConfig):
            raise ValueError(
                "num_epochs is only supported for finite GPTSFTDatasetConfig datasets because other dataset "
                "providers may build a requested number of samples instead of exposing their true dataset size."
            )
        if self.train.num_epochs is not None and self.dataset.dataloader_type != "batch":
            raise ValueError('num_epochs is currently supported only with dataloader_type="batch"')

        enable_in_batch_packing = getattr(self.dataset, "enable_in_batch_packing", False)
        enable_energon_packing = isinstance(self.dataset, EnergonDatasetConfig) and (
            self.dataset.packing_buffer_size is not None
        )
        enable_offline_packing = getattr(self.dataset, "enable_offline_packing", False)
        offline_packing_specs = getattr(self.dataset, "offline_packing_specs", None)
        enable_global_batch_packing = getattr(self.dataset, "enable_global_batch_packing", False)
        fixed_thd_dsv4 = fixed_thd_dsv4_packing_enabled(self.model)
        if fixed_thd_dsv4:
            self._validate_fixed_thd_dsv4_packing()
        uses_thd = (
            enable_offline_packing or enable_in_batch_packing or enable_energon_packing or enable_global_batch_packing
        )

        if enable_offline_packing and enable_in_batch_packing:
            raise ValueError("enable_offline_packing and enable_in_batch_packing are mutually exclusive.")
        # Offline packing combines with global-batch packing: each packed row yields its sequences, and the
        # scheduler re-bins them. In-batch and Energon packing already emit THD bins.
        if enable_global_batch_packing and (enable_in_batch_packing or enable_energon_packing):
            raise ValueError(
                "enable_global_batch_packing is mutually exclusive with in-batch and Energon packing: "
                "the scheduler packs unpacked samples itself."
            )
        if (
            not enable_global_batch_packing
            and not fixed_thd_dsv4
            and (
                getattr(self.model, "sequence_packing_scheduler", None) is not None
                or getattr(self.model, "dynamic_context_parallel", False)
            )
        ):
            raise ValueError(
                "model.sequence_packing_scheduler / model.dynamic_context_parallel are driven by the dataset: set "
                "dataset.enable_global_batch_packing=True on a GPTSFTDatasetConfig."
            )
        if enable_offline_packing and offline_packing_specs is None:
            raise ValueError("offline_packing_specs must be set when enable_offline_packing=True.")
        if offline_packing_specs is not None and not enable_offline_packing:
            raise ValueError("enable_offline_packing must be True when offline_packing_specs is set.")

        if offline_packing_specs is not None:
            pad_cu_seqlens = offline_packing_specs.pad_cu_seqlens
            dataset_kwargs = getattr(self.dataset, "dataset_kwargs", None) or {}
            pad_to_max_length = (
                getattr(self.dataset, "pad_to_max_length", False) is True
                or dataset_kwargs.get("pad_to_max_length", False) is True
            )
            if pad_cu_seqlens and not pad_to_max_length:
                raise ValueError("offline_packing_specs.pad_cu_seqlens=True requires dataset pad_to_max_length=True.")

            cuda_graph_impl = getattr(self.model, "cuda_graph_impl", "none")
            cuda_graph_modules = cuda_graph_module_names(self.model)
            is_full_iteration_graph = is_full_iteration_cuda_graph(self.model)
            # Every training graph needs a static token width. Only graphs that include
            # packed attention also consume cu_seqlens and require static boundary shapes.
            uses_training_cuda_graphs = is_full_iteration_graph or cuda_graph_impl == "transformer_engine"
            if uses_training_cuda_graphs and not pad_to_max_length:
                raise ValueError("Offline packing with CUDA graphs requires dataset pad_to_max_length=True.")

            captures_packed_attention = is_full_iteration_graph or (
                cuda_graph_impl == "transformer_engine" and (not cuda_graph_modules or "attn" in cuda_graph_modules)
            )
            if captures_packed_attention and not pad_cu_seqlens:
                raise ValueError(
                    "Packed attention CUDA graphs require offline_packing_specs.pad_cu_seqlens=True. "
                    "Enable it for full-iteration, whole-layer, or attention-scoped capture."
                )

        # Validate declarative SFT values before deriving runtime padding
        # multiples so normalization cannot hide an invalid user value.
        if isinstance(
            self.dataset,
            (GPTSFTDatasetConfig, DirectHFSFTDatasetConfig, EnergonDatasetConfig, MockVLMSFTDatasetConfig),
        ):
            self.dataset.validate()

        if isinstance(self.dataset, EnergonDatasetConfig) and (
            self.dataset.micro_batch_size != self.train.micro_batch_size
        ):
            raise ValueError(
                "EnergonDatasetConfig.micro_batch_size must match train.micro_batch_size "
                f"({self.dataset.micro_batch_size} != {self.train.micro_batch_size})."
            )

        if enable_energon_packing:
            self._validate_thd_per_token_loss_mode("Energon native sequence packing")
            dist_train = getattr(self.model, "dist_train", None)
            if dist_train is not None and getattr(dist_train, "use_dist_train", False):
                raise ValueError("Energon native sequence packing does not support Qwen3-VL DistTrain.")
            self._disable_native_energon_packing_moe_overlap()

        if enable_global_batch_packing:
            self._validate_global_batch_packing()

        if hasattr(self.dataset, "pad_to_max_length"):
            requires_fixed_seq_len = (
                getattr(self.model, "pipeline_model_parallel_size", 1) > 1
                or getattr(self.model, "expert_model_parallel_size", 1) > 1
            )
            self.dataset.pad_to_max_length = self.dataset.pad_to_max_length or requires_fixed_seq_len

        cp_size = getattr(self.model, "context_parallel_size", 1)
        eval_cp_size = self.dist.eval_context_parallel_size
        cp_sizes = {cp_size, eval_cp_size} if eval_cp_size is not None else {cp_size}
        tp_size = getattr(self.model, "tensor_model_parallel_size", 1)
        has_sp = getattr(self.model, "sequence_parallel", False)
        cp_multiples = [2 * size if size > 1 else 1 for size in cp_sizes]
        sp_multiples = [size * tp_size if has_sp and tp_size > 1 else 1 for size in cp_sizes]
        if enable_global_batch_packing and getattr(self.model, "dynamic_context_parallel", False):
            # Dynamic CP may run a sequence on any group of the dp x cp pool, up to the whole pool.
            # The pool is a power of two (checked in _validate_global_batch_packing), so multiples
            # of the full pool cover every smaller group, for both the CP zigzag split (2 x group)
            # and the sequence-parallel shard of each CP chunk (group x tp).
            dp_size = self.get_data_parallel_size(get_world_size_safe())
            cp_multiples = [2 * dp_size * size for size in cp_sizes]
            sp_multiples = [dp_size * size * tp_size if has_sp and tp_size > 1 else 1 for size in cp_sizes]
        collate_padding_multiple = math.lcm(*cp_multiples, *sp_multiples)
        if enable_global_batch_packing:
            self._apply_global_batch_packing_padding(collate_padding_multiple)
        if (
            isinstance(
                self.dataset,
                (DirectHFSFTDatasetConfig, EnergonDatasetConfig, MockVLMSFTDatasetConfig, DPODatasetConfig),
            )
            or (isinstance(self.dataset, GPTSFTDatasetConfig) and enable_in_batch_packing)
        ) and self.dataset.seq_length % collate_padding_multiple != 0:
            raise ValueError(
                f"{type(self.dataset).__name__}.seq_length must be divisible by the CP/SP collate padding multiple "
                f"({collate_padding_multiple})."
            )

        # Propagate in-batch packing flag to model config so TransformerConfig.finalize()
        # can enable variable_seq_lengths for pipeline parallelism.
        transformer_config = getattr(self.model, "transformer", self.model)
        if enable_in_batch_packing or enable_energon_packing or enable_global_batch_packing:
            # Any runtime-packed THD mode yields microbatches of data-dependent length, so PP
            # stages must exchange tensor shapes (variable_seq_lengths) instead of using static buffers.
            transformer_config._enable_in_batch_packing = True
            if hasattr(self.dataset, "in_batch_packing_pad_to_multiple_of"):
                self.dataset.in_batch_packing_pad_to_multiple_of = collate_padding_multiple
        elif isinstance(
            self.dataset,
            (DirectHFSFTDatasetConfig, EnergonDatasetConfig, MockVLMSFTDatasetConfig),
        ):
            self.dataset.pad_to_multiple_of = math.lcm(
                self.dataset.pad_to_multiple_of,
                collate_padding_multiple,
            )
        elif isinstance(self.dataset, DPODatasetConfig):
            self._validate_dpo_contract()
            self.dataset.pad_seq_length_to_mult = collate_padding_multiple
            # Pair batches are padded to their own longest row, so the activation width changes per
            # micro batch and pipeline stages must exchange shapes, as with in-batch packing.
            if getattr(self.model, "pipeline_model_parallel_size", 1) > 1:
                transformer_config.variable_seq_lengths = True

        _enable_safe_hybridep_dispatch(transformer_config, uses_thd=uses_thd)

        if hasattr(self.dataset, "finalize"):
            self.dataset.finalize()
        # Match Megatron-LM's ownership before optimizer finalization and GTP validation.
        _sync_mxfp8_reuse_grad_buf_settings(self)
        if hasattr(self.optimizer, "finalize"):
            self.optimizer.finalize()
        if isinstance(self.ddp, MCoreDistributedDataParallelConfig):
            # Recipes may use MCore's config directly, bypassing Bridge's subclass.
            _apply_megatron_fsdp_grad_dtype_policy(self.ddp)
        if hasattr(self.ddp, "finalize"):
            self.ddp.finalize()

        # Guard post-construction CUDA graph overrides before MCore post-init can
        # migrate deprecated scope fields into a different implementation.
        validate_cuda_graph_configuration(self.model)
        if hasattr(self.model, "finalize"):
            self.model.finalize()

        from megatron.bridge.training.gtp import is_gtp_remat_active

        if is_gtp_remat_active(self.model):
            if self.dist.use_decentralized_pg:
                raise ValueError(
                    "GTP is not supported with dist.use_decentralized_pg=True. "
                    "Set dist.use_decentralized_pg=False to use the standard MCore process-group runtime."
                )
            if self.ddp.average_in_collective:
                raise ValueError("GTP requires ddp.average_in_collective=False.")
            if (
                self.checkpoint.dist_ckpt_optim_fully_reshardable
                and self.checkpoint.distrib_optim_fully_reshardable_mem_efficient
            ):
                raise ValueError(
                    "GTP does not support memory-efficient fully reshardable optimizer checkpoints: "
                    "the GTP optimizer process groups do not provide the required Gloo group. "
                    "Set checkpoint.distrib_optim_fully_reshardable_mem_efficient=False or "
                    "checkpoint.dist_ckpt_optim_fully_reshardable=False."
                )
            if transformer_config.fp8 and transformer_config.fp8_recipe == "mxfp8":
                if self.ddp.use_megatron_fsdp:
                    raise ValueError(
                        "GTP + mxfp8 is not supported with Megatron FSDP because "
                        "reuse_grad_buf_for_mxfp8_param_ag is required."
                    )
                if not self.ddp.fp8_param_gather:
                    raise ValueError(
                        "GTP + mxfp8 requires ddp.fp8_param_gather=True because GTP does not keep "
                        "or re-quantize a BF16 weight."
                    )
                if not self.ddp.reuse_grad_buf_for_mxfp8_param_ag:
                    raise ValueError(
                        "GTP + mxfp8 requires ddp.reuse_grad_buf_for_mxfp8_param_ag=True because "
                        "MXFP8 parameters cannot be mapped into the contiguous parameter buffer."
                    )

        self.logger.finalize()
        self.train.finalize()
        self.scheduler.finalize()
        self.checkpoint.finalize()
        if self.profiling is not None:
            self.profiling.finalize()
        if self.nvrx_straggler is not None:
            self.nvrx_straggler.finalize()
        if self.tensor_inspect is not None:
            self.tensor_inspect.finalize()

        # Sync config. If TE RNG tracker is set in either ways, set them in both places.
        if self.rng.te_rng_tracker or self.model.use_te_rng_tracker:
            self.model.use_te_rng_tracker = self.rng.te_rng_tracker = True

        # Re-run post-inits of sub-configs
        for f in fields(self):
            sub_cfg = getattr(self, f.name)
            if hasattr(sub_cfg, "__post_init__") and not hasattr(sub_cfg, "finalize"):
                sub_cfg.__post_init__()

        # Distributed - ensure data_parallel_size is calculated (might already be set by set_data_parallel_size)
        if not hasattr(self, "data_parallel_size") or self.data_parallel_size is None:
            world_size = get_world_size_safe()
            self.data_parallel_size = self.get_data_parallel_size(world_size)
            # Set data_parallel_size on comm_overlap config if present
            if self.comm_overlap is not None:
                self.comm_overlap.data_parallel_size = self.data_parallel_size

        # Resolve eval batch size defaults from training config
        if self.validation.eval_global_batch_size is None:
            assert self.train.global_batch_size is not None, (
                "train.global_batch_size must be set when eval_global_batch_size is not explicitly configured"
            )
            self.validation.eval_global_batch_size = self.train.global_batch_size
        if self.validation.eval_micro_batch_size is None:
            assert self.train.micro_batch_size is not None, (
                "train.micro_batch_size must be set when eval_micro_batch_size is not explicitly configured"
            )
            self.validation.eval_micro_batch_size = self.train.micro_batch_size
        if (
            isinstance(self.dataset, EnergonDatasetConfig)
            and self.dataset.do_validation
            and self.dataset.micro_batch_size != self.validation.eval_micro_batch_size
        ):
            raise ValueError(
                "EnergonDatasetConfig.micro_batch_size must match validation.eval_micro_batch_size "
                f"({self.dataset.micro_batch_size} != {self.validation.eval_micro_batch_size})."
            )

        # Eval batch size divisibility check. Eval-time CP changes the DP degree,
        # so validation batch semantics must use the eval layout rather than the
        # training layout stored in ``self.data_parallel_size``.
        eval_data_parallel_size = self.data_parallel_size
        if self.dist.eval_context_parallel_size is not None:
            model_cfg = self.model
            eval_world_size = get_world_size_safe()
            if hasattr(model_cfg, "dist_train") and getattr(model_cfg.dist_train, "use_dist_train", False) is True:
                eval_world_size = model_cfg.dist_train.language_world_size
            eval_model_parallel_size = (
                model_cfg.tensor_model_parallel_size
                * model_cfg.pipeline_model_parallel_size
                * self.dist.eval_context_parallel_size
            )
            assert eval_world_size % eval_model_parallel_size == 0, (
                f"world size ({eval_world_size}) is not divisible by eval model parallel size "
                f"({eval_model_parallel_size})"
            )
            eval_data_parallel_size = eval_world_size // eval_model_parallel_size

        eval_dp_product = self.validation.eval_micro_batch_size * eval_data_parallel_size
        assert self.validation.eval_global_batch_size % eval_dp_product == 0, (
            f"eval_global_batch_size ({self.validation.eval_global_batch_size}) must be divisible by "
            f"eval_micro_batch_size * eval_data_parallel_size ({self.validation.eval_micro_batch_size} * "
            f"{eval_data_parallel_size} = {eval_dp_product})"
        )

        if getattr(self.model, "freeze_base_model_for_mtp", False):
            if not self.model.mtp_num_layers:
                raise ValueError("freeze_base_model_for_mtp requires mtp_num_layers.")
        if getattr(self.model, "moe_shortcut_connection", False) and (
            self.dist.use_torch_fsdp2 or self.ddp.use_megatron_fsdp
        ):
            raise ValueError("moe_shortcut_connection is not supported with FSDP.")
        # Core also enables LayerWise for legacy dist_* optimizer names.
        if (
            self.optimizer.use_layer_wise_distributed_optimizer or self.optimizer.optimizer.startswith("dist_")
        ) and self.model.moe_single_grouped_weight:
            raise ValueError("Layer-wise distributed optimizer does not support moe_single_grouped_weight.")

        # Megatron-FSDP and Torch FSDP2 are mutually-exclusive.
        if self.ddp.use_megatron_fsdp and self.dist.use_torch_fsdp2:
            raise ValueError("use_megatron_fsdp and use_torch_fsdp2 are mutually exclusive.")
        # Validate Megatron-FSDP configuration.
        if self.ddp.use_megatron_fsdp:
            self._validate_and_apply_megatron_fsdp_configs()

        # Validate reuse_grad_buf_for_mxfp8_param_ag when FSDP is not enabled
        is_fsdp = self.ddp.use_megatron_fsdp
        if (
            not is_fsdp
            and self.mixed_precision is not None
            and self.mixed_precision.fp8_param_gather
            and self.mixed_precision.fp8_recipe == "mxfp8"
        ):
            assert self.mixed_precision.reuse_grad_buf_for_mxfp8_param_ag, (
                "When fp8_param_gather=True and fp8_recipe='mxfp8', "
                "reuse_grad_buf_for_mxfp8_param_ag must be set to True"
            )

        # Deterministic mode validations and settings
        self._validate_and_apply_deterministic_mode()

        # Run validations
        _validate_and_sync_distributed_optimizer_settings(self)
        _validate_mixed_precision_consistency(self)
        _validate_fine_grained_activation_offloading(self)
        validate_cudnn_gdn_stack(self.model)

        # CUDA graph scope validation: check_for_nan_in_loss must be disabled with full_iteration graph
        if is_full_iteration_cuda_graph(self.model):
            assert not self.rerun_state_machine.check_for_nan_in_loss, (
                "check_for_nan_in_loss must be disabled when using full_iteration CUDA graph. "
                "Set rerun_state_machine.check_for_nan_in_loss=False."
            )
        validate_cuda_graph_configuration(self.model)

        # ModelOpt/Quantization checks
        if getattr(self.model, "restore_modelopt_state", False):
            assert not self.model.gradient_accumulation_fusion, (
                "Gradient accumulation fusion is not supported with ModelOpt/Quantized models. "
                "Please set model.gradient_accumulation_fusion=False"
            )
            from megatron.bridge.training.post_training.checkpointing import _validate_modelopt_checkpointing

            _validate_modelopt_checkpointing(self.checkpoint.non_persistent_ckpt_type)

        # Checkpoint
        self._validate_hf_checkpoint_export_source()
        if self.checkpoint.save is not None or self.checkpoint.load is not None:
            # only check if saving or loading
            if self.checkpoint.ckpt_format == "fsdp_dtensor":
                assert self.ddp.use_megatron_fsdp and not self.dist.use_torch_fsdp2, (
                    "fsdp_dtensor checkpoint format only supports Megatron FSDP"
                )

        # Enforce async_save format restriction
        if self.checkpoint.async_save:
            assert self.checkpoint.ckpt_format in ["torch_dist", "fsdp_dtensor"], (
                "async_save is only supported with ckpt_format='torch_dist','fsdp_dtensor'"
            )

        # Set defaults for tensor inspect callback
        if self.tensor_inspect is not None and self.tensor_inspect.enabled:
            if self.tensor_inspect.log_dir is None:
                self.tensor_inspect.log_dir = self.checkpoint.save or "."
            if self.tensor_inspect.init_training_step == 0 and self.checkpoint.ckpt_step is not None:
                self.tensor_inspect.init_training_step = int(self.checkpoint.ckpt_step)

        self.model.use_cpu_initialization = self.model.use_cpu_initialization or self.dist.lazy_mpu_init

        # Gloo process groups are not supported when using decentralized process groups (NCCL only).
        if self.dist.use_decentralized_pg:
            assert not self.dist.use_gloo_process_groups, (
                "Gloo process groups are not supported when use_decentralized_pg=True. "
                "Decentralized process groups only support NCCL backend."
            )

        # Make sure all functionality that requires Gloo process groups is disabled.
        if not self.dist.use_gloo_process_groups:
            if uses_distributed_optimizer(self.optimizer):
                # If using distributed optimizer, must use distributed checkpointing.
                # Legacy checkpointing uses Gloo process groups to collect full distributed
                # optimizer state in the CPU memory of DP rank 0.
                assert self.checkpoint.ckpt_format in ["torch_dist", "fsdp_dtensor"], (
                    "Legacy checkpointing requires ckpt_format='torch_dist' or 'fsdp_dtensor'"
                )

        if self.checkpoint.dist_ckpt_optim_fully_reshardable:
            assert (
                not self.checkpoint.distrib_optim_fully_reshardable_mem_efficient or self.dist.use_gloo_process_groups
            ), "distrib_optim_fully_reshardable_mem_efficient requires dist.use_gloo_process_groups=True"

        # Cross-validation between training and scheduler configs
        self._validate_training_scheduler_compatibility()

        # Epoch-based training is resolved after the finite dataset is built.
        if self.train.train_iters is not None:
            self._calculate_scheduler_steps()

        if self.model.context_parallel_size > 1:
            assert self.model.seq_length % (self.model.context_parallel_size * 2) == 0, (
                "Sequence length must be divisible by 2 * context parallel size if context parallel is used."
            )
            if isinstance(
                self.dataset,
                (
                    GPTSFTDatasetConfig,
                    DirectHFSFTDatasetConfig,
                    EnergonDatasetConfig,
                    MockVLMSFTDatasetConfig,
                ),
            ):
                # check calculate_per_token_loss to be True
                # check average_in_collective to be False
                # for context parallel to solve the issue of nan loss on ranks with all tokens masked
                # (only happens in SFT)
                assert self.model.calculate_per_token_loss, (
                    "When finetuning with CP>1, calculate_per_token_loss must be True"
                )
                assert not self.ddp.average_in_collective, (
                    "When finetuning with CP>1, average_in_collective must be False"
                )

        self._validate_cp_comm_type()

        if enable_offline_packing:
            assert offline_packing_specs is not None
            if offline_packing_specs.packed_sequence_size <= 0:
                raise ValueError("offline_packing_specs.packed_sequence_size must be greater than 0.")
            packed_sequence_size = offline_packing_specs.packed_sequence_size
            if self.train.micro_batch_size > 1:
                raise ValueError(
                    "Micro batch size should be 1 when training with packed sequence, but your micro batch size "
                    f"is {self.train.micro_batch_size}. \nThe following config is equivalent to your current setting "
                    f"for a packed dataset. Please update your config to the following: \n"
                    f"Set micro batch size to 1 (currently {self.train.micro_batch_size})\n"
                    f"Set global batch size to {self.train.global_batch_size // self.train.micro_batch_size} "
                    f"(currently {self.train.global_batch_size}) \n"
                    f"Set packed sequence length to {packed_sequence_size * self.train.micro_batch_size} "
                    f"(currently {packed_sequence_size}) \n"
                    f"For details please visit "
                    f"https://docs.nvidia.com/nemo-framework/user-guide/latest/sft_peft/packed_sequence.html"
                )

        if enable_in_batch_packing and self.train.micro_batch_size == 1:
            raise ValueError(
                "micro_batch_size should be greater than 1 when using enable_in_batch_packing=True. "
                "In-batch packing concatenates multiple sequences within a microbatch, so at least 2 sequences "
                "are required per micro-batch."
            )

        if self.peft is not None:
            assert self.checkpoint.pretrained_checkpoint is not None, "PEFT requires a pretrained checkpoint path"

        self._validate_packed_expert_config()

        if self.dataset is not None:
            # Only validate sequence length for canonical dataset configs.
            # DatasetProvider instances may not have sequence_length attributes
            if isinstance(
                self.dataset,
                (
                    GPTDatasetConfig,
                    GPTSFTDatasetConfig,
                    DirectHFSFTDatasetConfig,
                    EnergonDatasetConfig,
                    MockVLMSFTDatasetConfig,
                ),
            ):
                data_seq_length = self.dataset.seq_length

                assert self.model.seq_length == data_seq_length, (
                    f"Please ensure sequence length configuration in model config and "
                    f"dataset config match.\nSequence length in model config: {self.model.seq_length}, "
                    f"Sequence length in dataset config: {data_seq_length}"
                )

        # Validate the selected flex dispatcher backend for the current GPU architecture
        if isinstance(self.model, (GPTModelConfig, HybridModelConfig)):
            validate_flex_dispatcher_backend(self.model.transformer)
        else:
            validate_flex_dispatcher_backend(self.model)

        for f in fields(ValidationConfig):
            train_val = getattr(self.train, f.name, None)
            if train_val is not None:
                warnings.warn(
                    f"TrainingConfig.{f.name} is deprecated and will be removed in a future release. Use ValidationConfig.{f.name} instead.",
                    stacklevel=2,
                )
                setattr(self.validation, f.name, train_val)

    def _validate_packed_expert_config(self) -> None:
        """Enforce the contract of packed NVFP4 experts (``expert_weight_format="nvfp4"`` on the model config).

        The packed experts stay frozen and are loaded from an experts-only ModelOpt NVFP4 export through the HF
        import, so the run must be a PEFT run initialized from that HF directory, wrapped with plain DDP (no
        Megatron-FSDP, no Torch FSDP2), with ``expert_tensor_parallel_size=1`` and a bf16 recipe without fp8/fp4.
        Megatron-native checkpoints of the packed base are not supported in this version; resume uses the HF base
        load plus the adapter-only training checkpoints. Conversely, a model with bf16 experts cannot start from an
        NVFP4 export: the packed experts are not dequantized on load.
        """
        model_cfg = self.model
        transformer = getattr(model_cfg, "transformer", model_cfg)
        expert_weight_format = getattr(transformer, "expert_weight_format", None)
        if expert_weight_format is None:
            return
        from megatron.bridge.training.utils.checkpoint_utils import is_hf_checkpoint_dir

        if expert_weight_format != "nvfp4":
            pretrained = self.checkpoint.pretrained_checkpoint
            if pretrained is not None and is_hf_checkpoint_dir(pretrained):
                from megatron.bridge.models.conversion.quantization_utils import is_nvfp4_export

                if is_nvfp4_export(pretrained):
                    raise ValueError(
                        f"checkpoint.pretrained_checkpoint={pretrained!r} is an NVFP4 export, but the model keeps its "
                        f"experts in {expert_weight_format}; set expert_weight_format='nvfp4' to load the packed "
                        "experts or start from the bf16 checkpoint (an NVFP4 export is not dequantized on load)."
                    )
            return
        prefix = "expert_weight_format='nvfp4'"
        if self.peft is None:
            raise ValueError(
                f"{prefix} keeps the routed experts frozen and packed; it requires a PEFT config (cfg.peft)."
            )
        from megatron.bridge.peft.dora import DoRA

        if isinstance(self.peft, DoRA):
            raise ValueError(
                f"{prefix} does not support DoRA: its magnitude is initialized from the base weight, which packed "
                "experts do not hold. Use LoRA."
            )
        if self.ddp.use_megatron_fsdp or self.dist.use_torch_fsdp2:
            raise ValueError(f"{prefix} supports plain DDP only (no Megatron-FSDP, no Torch FSDP2).")
        if (transformer.expert_tensor_parallel_size or 1) != 1:
            raise ValueError(f"{prefix} requires expert_tensor_parallel_size=1.")
        if getattr(transformer, "fp8", None) or getattr(transformer, "fp4", None):
            raise ValueError(
                f"{prefix} runs bf16 grouped GEMMs on dequantized experts; use a mixed-precision recipe without fp8/fp4."
            )
        if not getattr(transformer, "bf16", False):
            raise ValueError(f"{prefix} expects bf16 execution (model.bf16=True).")
        pretrained = self.checkpoint.pretrained_checkpoint
        if pretrained is None or not is_hf_checkpoint_dir(pretrained):
            raise ValueError(
                f"{prefix} loads the packed experts from an experts-only ModelOpt NVFP4 export; "
                "checkpoint.pretrained_checkpoint must be that HuggingFace directory (Megatron-native checkpoints "
                f"of the packed base are not supported), got {pretrained!r}."
            )
        # Megatron-Core lays the experts out on their own grid (ETP x EP x PP); the ranks left over are the
        # expert-data-parallel replicas of every packed expert, whatever the dense TP/CP layout.
        world_size = get_world_size_safe()
        expert_parallel = transformer.expert_model_parallel_size or 1
        expert_tensor_parallel = transformer.expert_tensor_parallel_size or 1
        pipeline_parallel = transformer.pipeline_model_parallel_size or 1
        expert_grid = expert_tensor_parallel * expert_parallel * pipeline_parallel
        if world_size % expert_grid == 0 and world_size // expert_grid > 1:
            replicas = world_size // expert_grid
            warn_rank_0(
                f"{prefix}: with {world_size} ranks, expert_model_parallel_size={expert_parallel}, "
                f"expert_tensor_parallel_size={expert_tensor_parallel} and "
                f"pipeline_model_parallel_size={pipeline_parallel}, every packed expert is replicated on {replicas} "
                "expert-data-parallel ranks. Raise expert_model_parallel_size to spread the packed experts over "
                "more GPUs."
            )

    def _validate_cp_comm_type(self) -> None:
        """Validate cp_comm_type and hierarchical_context_parallel_sizes consistency."""
        cp_comm_type = getattr(self.model, "cp_comm_type", None)
        hcp_sizes = getattr(self.model, "hierarchical_context_parallel_sizes", None)
        cp_size = getattr(self.model, "context_parallel_size", 1)

        if cp_size > 1 and cp_comm_type is not None:
            if isinstance(cp_comm_type, list):
                assert len(cp_comm_type) == self.model.num_layers, (
                    f"Length of cp_comm_type ({len(cp_comm_type)}) must equal num_layers ({self.model.num_layers})."
                )
            else:
                assert isinstance(cp_comm_type, str), (
                    f"cp_comm_type must be a str or list of str, got {type(cp_comm_type)}."
                )

        cp_comm_types = cp_comm_type if isinstance(cp_comm_type, list) else [cp_comm_type or "p2p"]
        if any("a2a+p2p" in ct for ct in cp_comm_types):
            assert hcp_sizes is not None, (
                "hierarchical_context_parallel_sizes must be set when cp_comm_type "
                "contains 'a2a+p2p'. Without it, CP communication is silently disabled "
                "and each rank attends only to its local chunk, producing artificially "
                "high throughput but broken training. Example: for cp=16 across 4 nodes "
                "of 8 GPUs, set hierarchical_context_parallel_sizes=[8, 2]."
            )

        if hcp_sizes is not None:
            from math import prod

            assert prod(hcp_sizes) == cp_size, (
                f"Product of hierarchical_context_parallel_sizes {hcp_sizes} "
                f"(={prod(hcp_sizes)}) must equal context_parallel_size (={cp_size})."
            )

    def _validate_training_scheduler_compatibility(self) -> None:
        """Cross-validation between training and scheduler configs."""
        has_train_samples = self.train.train_samples is not None

        if has_train_samples:
            # Sample-based training validation
            assert self.scheduler.max_steps is None, (
                "scheduler.max_steps is only supported for iteration-based training; "
                "use sample-based scheduler fields with train_samples"
            )
            assert self.scheduler.lr_decay_iters is None, (
                "Use lr_decay_samples for sample-based training, not lr_decay_iters"
            )
            assert self.scheduler.lr_warmup_iters == 0, (
                "Use lr_warmup_samples for sample-based training, not lr_warmup_iters"
            )
            assert not (self.scheduler.lr_warmup_fraction is not None and self.scheduler.lr_warmup_samples != 0), (
                "Can only specify one of lr_warmup_fraction or lr_warmup_samples"
            )
        else:
            # Iteration-based training validation
            assert self.scheduler.lr_decay_samples is None, (
                "Use lr_decay_iters for iteration-based training, not lr_decay_samples"
            )
            assert self.scheduler.lr_warmup_samples == 0, (
                "Use lr_warmup_iters for iteration-based training, not lr_warmup_samples"
            )
            assert not (self.scheduler.lr_warmup_fraction is not None and self.scheduler.lr_warmup_iters != 0), (
                "Can only specify one of lr_warmup_fraction or lr_warmup_iters"
            )

    def _resolve_num_epochs(self, train_dataset_size: int) -> None:
        """Calculate training iterations from the size of a finite training dataset."""
        assert self.train.num_epochs is not None, "num_epochs must be set before resolving epoch-based training"
        assert train_dataset_size > 0, "train dataset must contain at least one sample"
        assert self.train.global_batch_size is not None, "global_batch_size must be set when using num_epochs"

        train_iters_per_epoch = math.ceil(train_dataset_size / self.train.global_batch_size)
        self.train.train_iters = math.ceil(self.train.num_epochs * train_iters_per_epoch)
        self.train._train_iters_from_num_epochs = True
        print_rank_0(
            f"Setting training iterations to {self.train.train_iters} based on {self.train.num_epochs} epochs, "
            f"{train_dataset_size} train samples, {train_iters_per_epoch} iterations per epoch, "
            f"and global batch size {self.train.global_batch_size}"
        )
        self._calculate_scheduler_steps()

    def _calculate_scheduler_steps(self) -> None:
        """Calculate scheduler steps for both iteration-based and sample-based training."""
        is_sample_based = self.train.train_samples is not None

        if is_sample_based:
            if self.scheduler.lr_decay_samples is None:
                self.scheduler.lr_decay_samples = self.train.train_samples
            self.scheduler.lr_decay_steps = self.scheduler.lr_decay_samples
            self.scheduler.wd_incr_steps = self.train.train_samples

            if self.scheduler.lr_wsd_decay_samples is not None:
                self.scheduler.wsd_decay_steps = self.scheduler.lr_wsd_decay_samples

            # Warmup calculation for sample-based training
            if self.scheduler.lr_warmup_fraction is not None:
                self.scheduler.lr_warmup_steps = self.scheduler.lr_warmup_fraction * self.scheduler.lr_decay_steps
            else:
                self.scheduler.lr_warmup_steps = self.scheduler.lr_warmup_samples
        else:
            # Iteration-based training
            scheduler_max_steps = self.scheduler.max_steps
            if scheduler_max_steps is not None:
                if scheduler_max_steps < self.train.train_iters:
                    raise ValueError(
                        f"scheduler.max_steps ({scheduler_max_steps}) must be greater than or equal to "
                        f"train.train_iters ({self.train.train_iters})."
                    )
                self.scheduler.lr_decay_iters = scheduler_max_steps
            elif self.scheduler.lr_decay_iters is None:
                self.scheduler.lr_decay_iters = self.train.train_iters
            if self.scheduler.lr_wsd_decay_iters is None and self.scheduler.lr_decay_style == "WSD":
                self.scheduler.lr_wsd_decay_iters = self.scheduler.lr_decay_iters
            self.scheduler.lr_decay_steps = self.scheduler.lr_decay_iters * self.train.global_batch_size
            weight_decay_iters = scheduler_max_steps or self.train.train_iters
            self.scheduler.wd_incr_steps = weight_decay_iters * self.train.global_batch_size

            if self.scheduler.lr_wsd_decay_iters is not None:
                self.scheduler.wsd_decay_steps = self.scheduler.lr_wsd_decay_iters * self.train.global_batch_size

            if self.scheduler.lr_warmup_fraction is not None:
                self.scheduler.lr_warmup_steps = self.scheduler.lr_warmup_fraction * self.scheduler.lr_decay_steps
            else:
                self.scheduler.lr_warmup_steps = self.scheduler.lr_warmup_iters * self.train.global_batch_size

        # Enforce the Megatron Core invariant: lr_warmup_steps must be < lr_decay_steps.
        # This can be violated when train_iters is small (e.g. smoke runs) while
        # lr_warmup_iters is tuned for a full-length training run.
        if self.scheduler.lr_decay_steps <= 0:
            raise ValueError(
                f"lr_decay_steps must be > 0, got {self.scheduler.lr_decay_steps}. "
                "Please increase train_iters/train_samples or lr_decay_iters/lr_decay_samples."
            )
        if self.scheduler.lr_warmup_steps >= self.scheduler.lr_decay_steps:
            capped = self.scheduler.lr_decay_steps - 1
            warnings.warn(
                f"lr_warmup_steps ({self.scheduler.lr_warmup_steps}) >= lr_decay_steps "
                f"({self.scheduler.lr_decay_steps}); capping lr_warmup_steps to {capped}. "
                "Reduce lr_warmup_iters (or lr_warmup_samples) for short training runs.",
                UserWarning,
                stacklevel=2,
            )
            self.scheduler.lr_warmup_steps = capped

    def log_non_default_values(self) -> None:
        """Log configuration values that differ from Megatron Core defaults.

        For configs that inherit from Megatron Core (e.g., OptimizerConfig, DDPConfig,
        TransformerConfig), this method logs only the values that differ from the Mcore
        defaults. This makes it easier to spot unintended deviations from baseline settings.

        For configs that don't inherit from Mcore, key values are logged via
        `_get_key_config_values`, which excludes None values and callables.
        """
        if isinstance(self.model, (GPTModelConfig, HybridModelConfig)):
            transformer_cfg = self.model.transformer
        else:
            transformer_cfg = self.model
        # Determine the correct Mcore parent class for the model config
        # Some models (e.g., DeepSeek) use MLATransformerConfig instead of TransformerConfig
        model_mcore_class = _get_mcore_transformer_parent(transformer_cfg)

        # Map of config names to their (config object, Mcore parent class or None)
        mcore_configs = [
            ("optimizer", self.optimizer, MCoreOptimizerConfig),
            ("ddp", self.ddp, MCoreDistributedDataParallelConfig),
            ("model", transformer_cfg, model_mcore_class),
        ]

        # Non-Mcore configs - log all values
        non_mcore_configs = [
            ("train", self.train),
            ("validation", self.validation),
            ("scheduler", self.scheduler),
            ("dataset", self.dataset),
            ("checkpoint", self.checkpoint),
            ("logger", self.logger),
            ("tokenizer", self.tokenizer),
            ("rng", self.rng),
        ]

        log_lines = [""]
        log_lines.append("=" * 70)
        log_lines.append("Configuration Summary (Non-Default Values vs Megatron Core)")
        log_lines.append("=" * 70)

        # Log non-default values for Mcore configs
        for config_name, config_obj, mcore_class in mcore_configs:
            non_defaults = _get_non_default_values(config_obj, mcore_class)
            if non_defaults:
                log_lines.append(f"\n[{config_name}] Non-default values (vs Mcore {mcore_class.__name__}):")
                for field_name, (current_val, default_val) in sorted(non_defaults.items()):
                    log_lines.append(f"  {field_name}: {current_val!r}  (Mcore default: {default_val!r})")

        # Log key values for non-Mcore configs
        log_lines.append("\n" + "-" * 70)
        log_lines.append("Other Configuration Values:")
        log_lines.append("-" * 70)

        for config_name, config_obj in non_mcore_configs:
            if config_obj is None:
                continue
            key_values = _get_key_config_values(config_obj)
            if key_values:
                log_lines.append(f"\n[{config_name}]:")
                for field_name, value in sorted(key_values.items()):
                    log_lines.append(f"  {field_name}: {value!r}")

        log_lines.append("\n" + "=" * 70)

        print_rank_0("\n".join(log_lines))


def _get_mcore_transformer_parent(model_config: Any) -> type:
    """Determine the correct Mcore TransformerConfig parent class for a model.

    Some models (e.g., DeepSeek v3) inherit from MLATransformerConfig instead of
    the base TransformerConfig. This function checks the inheritance chain to find
    the appropriate Mcore class to use as the baseline for comparison.

    Args:
        model_config: The model configuration object.

    Returns:
        The appropriate Mcore TransformerConfig class (MCoreMLATransformerConfig or
        MCoreTransformerConfig).
    """
    # Check if the model inherits from MLATransformerConfig
    if isinstance(model_config, MCoreMLATransformerConfig):
        return MCoreMLATransformerConfig
    return MCoreTransformerConfig


def _get_non_default_values(config_obj: Any, mcore_class: type) -> Dict[str, Tuple[Any, Any]]:
    """Get values that differ from Mcore parent class defaults.

    Args:
        config_obj: The config object to compare.
        mcore_class: The Megatron Core parent class to compare against.

    Returns:
        Dictionary mapping field name to (current_value, default_value) for non-default fields.
    """
    non_defaults = {}

    # Get default values from Mcore class
    mcore_defaults = {}
    for f in fields(mcore_class):
        if f.name.startswith("_"):
            continue
        if f.default is not MISSING:
            mcore_defaults[f.name] = f.default
        elif f.default_factory is not MISSING:
            mcore_defaults[f.name] = f.default_factory()

    # Compare current values against Mcore defaults
    for f in fields(config_obj):
        if f.name.startswith("_"):
            continue
        field_name = f.name
        current_value = getattr(config_obj, field_name, None)

        if field_name in mcore_defaults:
            default_value = mcore_defaults[field_name]
            # Skip callable values (like functions) and complex objects
            if callable(current_value) or callable(default_value):
                continue
            # Compare values
            try:
                if current_value != default_value:
                    non_defaults[field_name] = (current_value, default_value)
            except (TypeError, ValueError):
                # Some types may not be directly comparable (e.g., torch.dtype)
                if str(current_value) != str(default_value):
                    non_defaults[field_name] = (current_value, default_value)

    return non_defaults


def _get_key_config_values(config_obj: Any) -> Dict[str, Any]:
    """Get key configuration values for non-Mcore configs.

    Args:
        config_obj: The config object to extract values from.

    Returns:
        Dictionary mapping field name to value for key fields.
    """
    values = {}
    if not hasattr(config_obj, "__dataclass_fields__"):
        return values

    for f in fields(config_obj):
        if f.name.startswith("_"):
            continue
        value = getattr(config_obj, f.name, None)
        # Skip None values and complex objects
        if value is None:
            continue
        if callable(value):
            continue
        values[f.name] = value

    return values


def apply_environment_variables(cfg: ConfigContainer) -> None:
    """Apply recipe environment variable defaults to the current process.

    Existing process values are preserved so explicit launcher or shell
    settings take precedence over recipe defaults.

    Args:
        cfg: Configuration container with environment variable defaults.

    Raises:
        ValueError: If an environment variable name is empty.
        TypeError: If an environment variable value is not a scalar.
    """
    for name, value in cfg.env_vars.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Environment variable names must be non-empty strings.")
        if not isinstance(value, (str, int, float, bool)):
            raise TypeError(f"Environment variable {name!r} must have a scalar value, got {type(value).__name__}.")
        os.environ.setdefault(name, str(value))


def apply_ncclep_one_gpu_per_rank(cfg: ConfigContainer) -> None:
    """Bind NCCL EP recipes to one GPU per rank before CUDA is initialized.

    The NCCL EP plugin allocates its buffers with ``ncclMemAlloc``, which maps them into every GPU
    visible to the process; on Grace+Blackwell nodes each mapped GPU adds ~11 us to every ``munmap``
    of the process, i.e. host-side overhead on every training step. When the resolved recipe uses
    the ``ncclep`` flex backend and the launcher exposes several devices to this rank (Slurm's
    default per-node list), keep only the local rank's device in ``CUDA_VISIBLE_DEVICES`` and make
    the trainer select device 0 (``dist.external_gpu_device_mapping``). ``scripts/performance/
    bootstrap.py`` does the same for perf recipes before the trainer imports torch; this covers
    recipes launched through ``pretrain()`` directly.

    No-op when the recipe does not use NCCL EP, when no local rank can be determined, or when CUDA
    is already initialized in this process (the visible-device list can no longer change). A
    launcher that already exposes exactly one device only gets ``external_gpu_device_mapping``.
    Also a no-op with a MoE megakernel backend: it owns dispatch and combine, so NCCL EP is not its
    transport, and its symmetric-memory buffers need each rank's real device index.
    """
    model = getattr(cfg, "model", None)
    if getattr(model, "moe_megakernel_backend", None) is not None:
        return
    if getattr(model, "moe_token_dispatcher_type", None) != "flex":
        return
    if getattr(model, "moe_flex_dispatcher_backend", None) != "ncclep":
        return
    local_rank = os.environ.get("LOCAL_RANK") or os.environ.get("SLURM_LOCALID")
    if local_rank is None:
        return
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = [device for device in visible.split(",") if device] if visible else None
    if devices is not None and len(devices) == 1:
        cfg.dist.external_gpu_device_mapping = True
        return

    import torch

    if torch.cuda.is_initialized():
        warnings.warn(
            "NCCL EP one-GPU-per-rank binding skipped: CUDA was initialized before runtime_config_update, "
            "so CUDA_VISIBLE_DEVICES can no longer be narrowed; all devices stay visible to this rank."
        )
        return
    if devices is None:
        os.environ["CUDA_VISIBLE_DEVICES"] = local_rank
    elif int(local_rank) < len(devices):
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[int(local_rank)]
    else:
        warnings.warn(
            f"NCCL EP one-GPU-per-rank binding skipped: local rank {local_rank} is not in "
            f"CUDA_VISIBLE_DEVICES={visible}; all listed devices stay visible to this rank."
        )
        return
    cfg.dist.external_gpu_device_mapping = True
    print_rank_0(
        f"NCCL EP one-GPU-per-rank binding: CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} "
        f"(was {visible}), dist.external_gpu_device_mapping=True"
    )


def runtime_config_update(cfg: ConfigContainer) -> None:
    """Apply runtime configuration updates prior to initialization.

    This function handles all configuration modifications that need to happen
    after initial config creation but before final validation and model setup.

    Steps:
    1. Resolve mixed precision configuration from string if needed
    2. Apply mixed precision settings to model, optimizer, and DDP configs
    3. Calculate data parallel size (needed for comm overlap)
    4. Apply communication overlap configuration
    5. Validate configuration after all modifications

    Args:
        cfg: Configuration container to update
    """
    # Environment settings may affect runtime finalization and must be applied first.
    apply_environment_variables(cfg)
    # Must also run before CUDA initialization (it edits CUDA_VISIBLE_DEVICES).
    apply_ncclep_one_gpu_per_rank(cfg)

    # Apply mixed precision configuration if provided
    if cfg.mixed_precision is not None:
        if isinstance(cfg.mixed_precision, str):
            cfg.mixed_precision = get_mixed_precision_config(cfg.mixed_precision)
        cfg.mixed_precision.finalize()
        cfg.mixed_precision.setup(cfg.model, cfg.optimizer, cfg.ddp)

    # Calculate data parallel size (needed for comm overlap methods)
    cfg.set_data_parallel_size()

    # EP overlap switches MCore to combined-1F1B schedule-plan execution. The current
    # VLM plan does not forward visual inputs or packed-sequence metadata, so clear every
    # user-facing copy before CommOverlapConfig can apply the requested value to the model.
    cfg._disable_native_energon_packing_moe_overlap()

    # Apply communication overlap configuration if provided
    if cfg.comm_overlap is not None:
        cfg.comm_overlap.finalize()
        cfg.comm_overlap.setup(cfg.model, cfg.optimizer, cfg.ddp)

    # Normalize distribution and validate only after explicit overlap overrides
    # have replaced inherited recipe settings, and before model construction.
    cfg.validate()


def megatron_mimo_runtime_config_update(cfg: ConfigContainer) -> None:
    """MegatronMIMO-equivalent of ``runtime_config_update``.

    The standard ``runtime_config_update`` cannot be used directly because it
    accesses ``cfg.model`` attributes (``bf16``, ``tensor_model_parallel_size``,
    ``cuda_graph_impl``, …) that do not exist on ``MegatronMIMOProvider``.

    This function cherry-picks the safe, model-agnostic parts:

    Keeps (safe for MegatronMIMO):
    - Recipe environment variable defaults
    - ``data_parallel_size = 1`` (MegatronMIMO-specific hard-code)
    - Sub-config finalization (dataset, optimizer, ddp, logger, train, scheduler, checkpoint)
    - Distributed optimizer sync validation
    - Deterministic mode validation

    Skips (would crash or is N/A):
    - Mixed precision resolution (per-module, not container-level)
    - Communication overlap setup (not supported for MegatronMIMO)
    - Model-level validations (FSDP, CUDA graphs, TE RNG tracker sync, etc.)

    See ``playground/runtime_config_update_analysis.md`` for the full analysis.
    """
    apply_environment_variables(cfg)
    apply_ncclep_one_gpu_per_rank(cfg)

    if cfg.train.num_epochs is not None:
        raise ValueError("num_epochs is not supported for MegatronMIMO datasets")

    # MegatronMIMO: data_parallel_size is always 1 from the training loop's perspective.
    cfg.data_parallel_size = 1

    # Finalize sub-configs that don't depend on model construction order.
    # NOTE: cfg.model.finalize() is NOT called here — it validates parallelism
    # config and is called inside setup_megatron_mimo() right before build_infra().
    if hasattr(cfg.dataset, "finalize"):
        cfg.dataset.finalize()
    if hasattr(cfg.optimizer, "finalize"):
        cfg.optimizer.finalize()
    if isinstance(cfg.ddp, MCoreDistributedDataParallelConfig):
        _apply_megatron_fsdp_grad_dtype_policy(cfg.ddp)
    if hasattr(cfg.ddp, "finalize"):
        cfg.ddp.finalize()
    cfg.logger.finalize()
    cfg.train.finalize()
    cfg.scheduler.finalize()
    cfg.checkpoint.finalize()

    if cfg.validation.eval_global_batch_size is None:
        assert cfg.train.global_batch_size is not None, (
            "train.global_batch_size must be set when eval_global_batch_size is not explicitly configured"
        )
        cfg.validation.eval_global_batch_size = cfg.train.global_batch_size
    if cfg.validation.eval_micro_batch_size is None:
        assert cfg.train.micro_batch_size is not None, (
            "train.micro_batch_size must be set when eval_micro_batch_size is not explicitly configured"
        )
        cfg.validation.eval_micro_batch_size = cfg.train.micro_batch_size

    if cfg.profiling is not None:
        cfg.profiling.finalize()
        if cfg.profiling.nvtx_ranges:
            from megatron.core.utils import configure_nvtx_profiling

            configure_nvtx_profiling(enabled=True)

    _validate_and_sync_distributed_optimizer_settings(cfg)

    # The component training loop does not stage reused gradient buffers before
    # overlapped parameter gathering.
    if cfg.ddp.overlap_param_gather and (
        cfg.ddp.reuse_grad_buf_for_mxfp8_param_ag or cfg.optimizer.reuse_grad_buf_for_mxfp8_param_ag
    ):
        raise ValueError(
            "overlap_param_gather with reuse_grad_buf_for_mxfp8_param_ag is not supported for MegatronMIMO"
        )

    # Safe validations
    cfg._validate_and_apply_deterministic_mode()


def _validate_and_sync_distributed_optimizer_settings(config: ConfigContainer) -> None:
    """Validate and synchronize distributed optimizer settings between DDP and optimizer configs.

    This function ensures that distributed optimizer settings are consistent across
    DDP and optimizer configurations. Emerging optimizers use layer-wise
    distribution; Adam and SGD use the ordinary distributed optimizer.

    Args:
        config: The configuration container to validate and potentially modify.
    """
    ddp_setting = config.ddp.use_distributed_optimizer
    optimizer_setting = config.optimizer.use_distributed_optimizer

    normalize_optimizer_config(config.optimizer, ddp_use_distributed_optimizer=ddp_setting)
    if uses_layer_wise_optimizer(config.optimizer):
        if config.ddp.num_distributed_optimizer_instances != 1:
            raise ValueError("Layer-wise optimizers require num_distributed_optimizer_instances=1.")
        # This flag selects the ordinary DistributedOptimizer DDP layout. The
        # model wrapper enables it only when a shard-aligned LayerWise layout is
        # requested; compact LayerWise mode intentionally leaves it disabled.
        config.ddp.use_distributed_optimizer = False
    elif ddp_setting or optimizer_setting:
        if ddp_setting != optimizer_setting:
            warn_rank_0(
                f"Distributed optimizer settings were not in sync: "
                f"ddp.use_distributed_optimizer={ddp_setting}, "
                f"optimizer.use_distributed_optimizer={optimizer_setting}. "
                f"Automatically enabling distributed optimizer for both settings."
            )
        config.ddp.use_distributed_optimizer = True
        config.optimizer.use_distributed_optimizer = True

    ddp_overlap = config.ddp.overlap_param_gather
    optimizer_overlap = config.optimizer.overlap_param_gather

    if ddp_overlap or optimizer_overlap:
        if ddp_overlap != optimizer_overlap:
            warn_rank_0(
                f"overlap_param_gather settings were not in sync: "
                f"ddp.overlap_param_gather={ddp_overlap}, "
                f"optimizer.overlap_param_gather={optimizer_overlap}. "
                f"Automatically enabling overlap_param_gather for both settings."
            )
        config.ddp.overlap_param_gather = True
        config.optimizer.overlap_param_gather = True


def _sync_mxfp8_reuse_grad_buf_settings(config: ConfigContainer) -> None:
    """Derive DDP reuse from the optimizer and optimizer FP8 recipe from the model, as in Megatron-LM."""
    ddp_reuse = config.ddp.reuse_grad_buf_for_mxfp8_param_ag
    optimizer_reuse = config.optimizer.reuse_grad_buf_for_mxfp8_param_ag

    if ddp_reuse != optimizer_reuse:
        warn_rank_0(
            f"reuse_grad_buf_for_mxfp8_param_ag settings were not in sync: "
            f"ddp.reuse_grad_buf_for_mxfp8_param_ag={ddp_reuse}, "
            f"optimizer.reuse_grad_buf_for_mxfp8_param_ag={optimizer_reuse}. "
            f"Using the optimizer setting for DDP."
        )
    config.ddp.reuse_grad_buf_for_mxfp8_param_ag = optimizer_reuse

    model_recipe = config.model.fp8_recipe
    if config.optimizer.fp8_recipe is not None and config.optimizer.fp8_recipe != model_recipe:
        warn_rank_0(
            f"fp8_recipe settings were not in sync: model.fp8_recipe={model_recipe}, "
            f"optimizer.fp8_recipe={config.optimizer.fp8_recipe}. Using the model setting for the optimizer."
        )
    config.optimizer.fp8_recipe = model_recipe


def _validate_mixed_precision_consistency(config: ConfigContainer) -> None:
    """Validate that mixed precision settings are consistent between model and optimizer configs.

    Args:
        config: The configuration container to validate.

    Raises:
        AssertionError: If precision settings are inconsistent in a way that would
            indicate ambiguous behavior.
    """
    model_cfg = config.model
    optimizer_cfg = config.optimizer

    # Mutually exclusive: cannot have both bf16 and fp16 enabled
    assert not (model_cfg.bf16 and model_cfg.fp16), (
        "Model config cannot have both bf16=True and fp16=True. Please set only one precision mode."
    )
    assert not (optimizer_cfg.bf16 and optimizer_cfg.fp16), (
        "Optimizer config cannot have both bf16=True and fp16=True. Please set only one precision mode."
    )

    # Validate across model and optimizer configs
    if optimizer_cfg.use_precision_aware_optimizer:
        # For bf16 training: optimizer.bf16 must match model.bf16
        if model_cfg.bf16:
            assert optimizer_cfg.bf16, (
                "optimizer.bf16=True must be set when model.bf16=True and use_precision_aware_optimizer=True."
            )
        # For fp16 training: optimizer.fp16 must match model.fp16
        if model_cfg.fp16:
            assert optimizer_cfg.fp16, (
                "optimizer.fp16=True must be set when model.fp16=True and use_precision_aware_optimizer=True."
            )
        # For fp32 training (neither bf16 nor fp16 on model)
        if not model_cfg.bf16 and not model_cfg.fp16:
            assert not optimizer_cfg.bf16 and not optimizer_cfg.fp16, (
                "optimizer.bf16 and optimizer.fp16 must both be False when "
                "model is using fp32 precision (model.bf16=False, model.fp16=False) and "
                "use_precision_aware_optimizer=True."
            )


def _validate_fine_grained_activation_offloading(config: ConfigContainer) -> None:
    """Validate fine-grained activation offloading configuration.

    This function ensures that fine-grained activation offloading is only enabled
    with compatible configurations (transformer_engine implementation) and that
    necessary environment variables are set for newer TE versions.

    Args:
        config: The configuration container to validate.

    Raises:
        ValueError: If fine-grained activation offloading is enabled with incompatible settings.
    """
    from megatron.core.utils import is_te_min_version

    model_cfg = config.model

    if not model_cfg.fine_grained_activation_offloading:
        return

    # Fine-grained activation offloading requires transformer_engine implementation
    if model_cfg.transformer_impl != "transformer_engine":
        raise ValueError(
            "Fine-grained activation offloading is only supported with transformer_engine implementation. "
            f"Current transformer_impl: {model_cfg.transformer_impl}"
        )

    # For TE >= 2.10.0, NVTE_CPU_OFFLOAD_V1 must be set to avoid offloading weights
    if is_te_min_version("2.10.0"):
        if os.getenv("NVTE_CPU_OFFLOAD_V1", "0") != "1":
            raise ValueError(
                "For fine-grained activation offloading with TE >= 2.10.0, "
                "NVTE_CPU_OFFLOAD_V1 environment variable should be set to 1 to avoid offloading weights."
            )
