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
"""Shared setup of the TrainingEngine tests.

Every rank runs the same pytest session (the launcher starts one process per GPU), and every test is a
collective: all ranks build the same engines and make the same calls in the same order. A test must
therefore pass or fail on every rank alike, so its assertions use numbers that were reduced over the
ranks or sent from rank 0 (``checks.on_rank0``).
"""

import os


# Deterministic Transformer Engine kernels: the tests compare gradients of two runs of the same data.
os.environ.setdefault("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "0")

import pytest  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def ensure_test_data(tmp_path_factory):
    """Override the parent fixture: the engine tests generate or are given their data."""
    yield tmp_path_factory.mktemp("test_data")


@pytest.fixture(autouse=True)
def reset_env_vars():
    """Override the parent fixture: the engine's runtime is initialized once per process and reads the
    environment it set up (recipe ``env_vars``, the rendezvous address) for as long as the process lives."""
    yield
