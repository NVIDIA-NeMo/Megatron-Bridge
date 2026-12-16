# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

"""Exercise chunked offload through the actual Bridge training-step boundary."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import megatron.bridge.training.train as train_module


pytestmark = pytest.mark.unit


@pytest.mark.parametrize("sync_before_offload", [False, True])
@pytest.mark.parametrize("delay_master_offload", [False, True])
@pytest.mark.parametrize("attempts", [1, 2])
def test_train_step_offloads_masters_after_staging_and_restores_before_step(
    monkeypatch: pytest.MonkeyPatch, sync_before_offload: bool, delay_master_offload: bool, attempts: int
) -> None:
    events = []
    resident = True
    optimizer_config = SimpleNamespace(
        chunked_optimizer_state_offload=True,
        optimizer_state_offload_fraction=1.0,
        reuse_grad_buf_for_mxfp8_param_ag=delay_master_offload,
        overlap_param_gather=True,
        barrier_with_L1_time=False,
        log_num_zeros_in_grad=False,
    )

    def finalizer(*args, **kwargs):
        assert resident
        assert args == ("model",) and kwargs == {"num_tokens": 32}
        events.append("finalize")
        return "preserved"

    model_config = SimpleNamespace(seq_length=8, finalize_model_grads_func=finalizer)

    def offload(offload_master=True):
        nonlocal resident
        events.append("offload_master" if offload_master else "offload_state")
        if offload_master:
            resident = False

    def restore():
        nonlocal resident
        resident = True
        events.append("restore")

    def sync(*, force_sync):
        assert force_sync and resident
        events.append("sync")

    def prefetch():
        nonlocal resident
        resident = True
        events.append("prefetch")

    def step():
        assert resident
        events.append("step")
        return True, 1.0, 0

    optimizer = SimpleNamespace(
        optimizer_state_offload_requires_pre_forward_param_sync=lambda: sync_before_offload,
        ensure_master_weights_for_pre_forward_param_sync=restore,
        start_param_sync_for_bucket_group_subset=sync,
        offload_optimizer_state_for_forward=offload,
        prefetch_optimizer_state_for_gradient_finalization=prefetch,
        zero_grad=lambda: events.append("zero_optimizer"),
        step=step,
    )
    model = [SimpleNamespace(zero_grad_buffer=lambda: events.append("zero_model"))]

    def copy_params(**kwargs):
        assert kwargs == {"optimizer": optimizer, "model": model}
        if delay_master_offload:
            assert resident, "MXFP8 staging must not read offloaded master weights"
        events.append("copy")

    def schedule(**kwargs):
        assert not resident, "FP32 masters must leave GPU memory before forward/backward"
        events.append("forward_backward")
        assert model_config.finalize_model_grads_func("model", num_tokens=32) == "preserved"
        return []

    state = SimpleNamespace(
        cfg=SimpleNamespace(
            data_parallel_size=1,
            model=SimpleNamespace(seq_length=8, qk_clip=False, log_max_attention_logit=False),
            dataset=SimpleNamespace(dataloader_type="single"),
            dist=SimpleNamespace(use_decentralized_pg=True),
            optimizer=optimizer_config,
            train=SimpleNamespace(
                check_optimizer_step_success=False,
                empty_unused_memory_level=0,
                micro_batch_size=1,
                skip_sync_grad_norm_across_mp=True,
            ),
        ),
        timers=Mock(),
    )
    rerun = Mock()
    rerun.should_checkpoint_and_exit.return_value = (False, False, 0)
    monkeypatch.setattr(train_module, "get_model_config", lambda _: model_config)
    monkeypatch.setattr(train_module, "get_num_microbatches", lambda: 32)
    monkeypatch.setattr(train_module, "get_rerun_state_machine", lambda: rerun)
    monkeypatch.setattr(train_module, "_handle_mxfp8_param_buffer_copy", copy_params)
    monkeypatch.setattr(train_module, "nvtx_range_push", lambda **_: None)
    monkeypatch.setattr(train_module, "nvtx_range_pop", lambda **_: None)

    expected_attempt = []
    if not sync_before_offload:
        expected_attempt.append("offload_state" if delay_master_offload else "offload_master")
    expected_attempt.extend(["zero_model", "zero_optimizer"])
    if sync_before_offload:
        expected_attempt.extend(["restore", "sync", "offload_state" if delay_master_offload else "offload_master"])
    expected_attempt.append("copy")
    if delay_master_offload:
        expected_attempt.append("offload_master")
    expected_attempt.extend(["forward_backward", "prefetch", "finalize"])

    # Repeated steps and retried forward/backward passes must not stack finalizer wrappers.
    for _ in range(2):
        events.clear()
        rerun.should_run_forward_backward.side_effect = [True] * attempts + [False]
        result = train_module.train_step(
            forward_step_func=Mock(),
            data_iterator=None,
            model=model,
            optimizer=optimizer,
            scheduler=Mock(),
            global_state=state,
            pg_collection=SimpleNamespace(mp=Mock()),
            forward_backward_func=schedule,
            p2p_communicator=SimpleNamespace(is_pp_last_stage=False),
        )
        assert result[1] == 0
        assert events == expected_attempt * attempts + ["step"]


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(),
        SimpleNamespace(chunked_optimizer_state_offload=False),
        SimpleNamespace(chunked_optimizer_state_offload=True, optimizer_state_offload_fraction=0.0),
    ],
)
def test_disabled_offload_needs_no_new_core_methods(config: SimpleNamespace) -> None:
    finalizer = Mock()
    model_config = SimpleNamespace(finalize_model_grads_func=finalizer)
    assert train_module._configure_optimizer_state_offload(object(), model_config, config) == (False, False, False)
    assert model_config.finalize_model_grads_func is finalizer


def test_replacing_optimizer_preserves_base_finalizer_without_stale_prefetch() -> None:
    config = SimpleNamespace(
        chunked_optimizer_state_offload=True,
        optimizer_state_offload_fraction=1.0,
        reuse_grad_buf_for_mxfp8_param_ag=False,
        overlap_param_gather=False,
    )
    first, second = Mock(), Mock()
    first.optimizer_state_offload_requires_pre_forward_param_sync.return_value = False
    second.optimizer_state_offload_requires_pre_forward_param_sync.return_value = False
    base = Mock(spec=lambda *args, **kwargs: None, return_value=42)
    model_config = SimpleNamespace(finalize_model_grads_func=base)
    train_module._configure_optimizer_state_offload(first, model_config, config)
    train_module._configure_optimizer_state_offload(second, model_config, config)
    assert model_config.finalize_model_grads_func("model") == 42
    base.assert_called_once_with("model")
    first.prefetch_optimizer_state_for_gradient_finalization.assert_not_called()
    second.prefetch_optimizer_state_for_gradient_finalization.assert_called_once_with()
