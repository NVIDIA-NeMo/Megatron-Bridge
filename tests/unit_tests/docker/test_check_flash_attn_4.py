# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Dependency-free tests for the FlashAttention-4 import check run by the Docker images."""

import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
CHECK = ROOT / "docker/common/check_flash_attn_4.py"
# The base image's flash-attn 2 package lets flash-attn-4 install its flash_attn/cute subpackage
# into any site directory, with its own directory first.
FA2_INIT = "from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n"


def install(site: Path, name: str, version: str, files: dict[str, str]) -> None:
    """Write a minimal installed distribution: its files plus METADATA and RECORD."""
    for relative, text in files.items():
        path = site / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    info = site / f"{name.replace('-', '_')}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
    record = [*files, f"{info.name}/METADATA", f"{info.name}/RECORD"]
    (info / "RECORD").write_text("".join(f"{relative},,\n" for relative in record))


def run_check(*sites: Path) -> subprocess.CompletedProcess:
    """Run the check in an isolated interpreter that sees only the given site directories, in order."""
    code = (
        "import runpy, sys\n"
        f"sys.path[:0] = {[str(site) for site in sites]!r}\n"
        f"runpy.run_path({str(CHECK)!r}, run_name='__main__')\n"
    )
    return subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True)


@pytest.fixture
def sites(tmp_path):
    """A venv that sees system site-packages, laid out like the 26.12 Framework image."""
    venv, system = tmp_path / "venv", tmp_path / "system"
    install(system, "flash-attn", "2.8.3", {"flash_attn/__init__.py": FA2_INIT})
    install(system, "quack-kernels", "0.6.4", {"quack/__init__.py": ""})
    install(venv, "flash-attn-4", "4.0.0b27", {"flash_attn/cute/__init__.py": ""})
    install(venv, "quack-kernels", "0.6.5", {"quack/__init__.py": ""})
    return venv, system


def test_base_image_copy_shadowing_the_locked_version_fails(sites):
    venv, system = sites
    install(system, "flash-attn-4", "4.0.0b24", {"flash_attn/cute/__init__.py": ""})

    result = run_check(venv, system)

    assert result.returncode == 1
    assert "flash_attn.cute loads" in result.stderr
    assert f"{(system / 'flash_attn/cute/__init__.py').resolve()} from flash-attn-4 4.0.0b24" in result.stderr
    assert "flash-attn-4 metadata reports 4.0.0b27" in result.stderr


def test_venv_copy_loads_once_the_base_image_copy_is_removed(sites):
    venv, system = sites

    result = run_check(venv, system)

    assert result.returncode == 0, result.stderr


def test_matching_copies_in_both_site_directories_pass(sites):
    venv, system = sites
    install(system, "flash-attn-4", "4.0.0b27", {"flash_attn/cute/__init__.py": ""})

    assert run_check(venv, system).returncode == 0


def test_venv_copy_without_flash_attn_2_passes(tmp_path):
    venv = tmp_path / "venv"
    install(venv, "flash-attn-4", "4.0.0b33", {"flash_attn/cute/__init__.py": ""})
    install(venv, "quack-kernels", "0.6.5", {"quack/__init__.py": ""})

    assert run_check(venv).returncode == 0


def test_installed_but_unimportable_flash_attn_4_fails(sites):
    venv, system = sites
    # A flash-attn 2 package that does not extend __path__ hides the venv's flash_attn/cute.
    (system / "flash_attn/__init__.py").write_text("")

    result = run_check(venv, system)

    assert result.returncode == 1
    assert "flash-attn-4 4.0.0b27 is installed, but flash_attn.cute is not importable" in result.stderr


def test_parent_package_import_error_is_reported(sites):
    venv, system = sites
    (system / "flash_attn/__init__.py").write_text(
        "raise ImportError('libcuda.so.1: cannot open shared object file')\n"
    )

    result = run_check(venv, system)

    assert result.returncode == 1
    assert "flash-attn-4 4.0.0b27 is installed, but importing flash_attn.cute failed: libcuda.so.1" in result.stderr


def test_quack_loaded_from_a_copy_without_metadata_fails(sites, tmp_path):
    venv, system = sites
    stray = tmp_path / "stray"
    (stray / "quack").mkdir(parents=True)
    (stray / "quack/__init__.py").write_text("")

    result = run_check(stray, venv, system)

    assert result.returncode == 1
    assert "from no quack-kernels copy, but quack-kernels metadata reports 0.6.5" in result.stderr


def test_absent_distributions_are_not_checked(tmp_path):
    assert run_check(tmp_path).returncode == 0


def test_docker_images_drop_the_base_flash_attn_4_and_run_the_check():
    ci = (ROOT / "docker/Dockerfile.ci").read_text()
    final = (ROOT / "docker/Dockerfile.fw_final").read_text()
    venv_has_fa4 = 'uv pip show --python "${UV_PROJECT_ENVIRONMENT}/bin/python" flash-attn-4'
    # Target the system interpreter: the first pip on PATH would belong to the venv if a sync installed one.
    removal = "/usr/bin/python3 -m pip uninstall -y flash-attn-4"
    check = "python /opt/check_flash_attn_4.py"
    mount = "--mount=type=bind,source=docker/common/check_flash_attn_4.py,target=/opt/check_flash_attn_4.py"

    # Remove the system copy only after the final sync has installed the locked one into the venv.
    assert ci.index("install_mamba.sh /opt/Megatron-Bridge/uv.lock") < ci.index(venv_has_fa4) < ci.index(removal)
    assert ci.rindex("bash /opt/uv_retry.sh uv sync") < ci.index(removal)
    # Check after every installation layer of each image.
    for dockerfile, last_install in ((ci, "bash scripts/install_diffusion_deps.sh"), (final, "pip install ")):
        assert mount in dockerfile
        assert dockerfile.rindex(check) > dockerfile.rindex(last_install)
    assert ci.rindex(check) > ci.index("/opt/mok-wheels/*.whl")
