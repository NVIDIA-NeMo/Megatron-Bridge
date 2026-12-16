# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Exercise the generated test command across the container's shell boundary."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml


pytestmark = pytest.mark.unit
ACTION = Path(__file__).resolve().parents[3] / ".github/actions/test-template/action.yml"


def substitute(text: str, expressions: dict[str, str]) -> str:
    """Replace each workflow expression with its test value."""
    return re.sub(r"\$\{\{\s*(.*?)\s*\}\}", lambda match: expressions[match[1]], text)


def step_env(step: dict, expressions: dict[str, str]) -> dict[str, str]:
    """Evaluate a step's env block the way the runner passes it to the shell."""
    return {key: substitute(value, expressions) for key, value in step.get("env", {}).items()}


@pytest.mark.parametrize("runner", ["nemo-ci-gcp-gpu-x2", "nemo-ci-aws-gpu-x2", "nemo-ci-azure-gpu-x2"])
@pytest.mark.parametrize("test_exit_code", [0, 7])
@pytest.mark.parametrize("is_unit_test", [False, True])
@pytest.mark.parametrize("script", ["L0_probe", "L0_$(touch proof)", 'L0_";touch proof;#'])
def test_container_startup_cannot_override_gcp_test_environment(
    tmp_path: Path, runner: str, test_exit_code: int, is_unit_test: bool, script: str
) -> None:
    action = yaml.safe_load(ACTION.read_text())
    create_step = next(step for step in action["runs"]["steps"] if step.get("id") == "create")
    script_dir = "unit_tests" if is_unit_test else "functional_tests/launch_scripts/gb200/active"
    if is_unit_test and script == "L0_probe":
        script = "Launch_Unit_Tests"
    expressions = {
        "inputs.is_unit_test": str(is_unit_test).lower(),
        "github.run_id": "123",
        "contains(inputs.runner, 'gcp')": str("gcp" in runner).lower(),
        "inputs.timeout": "1",
        "inputs.is_unit_test == 'true' && 'unit_tests' || format('functional_tests/launch_scripts/{0}', inputs.script_dir)": (
            script_dir
        ),
        "inputs.script": script,
        "inputs.runner": runner,
        "inputs.container-image": "test-image",
    }
    create = substitute(create_step["run"], expressions)

    startup = tmp_path / "container-startup.sh"
    # PyTorch 26.08 ARM sets BASH_ENV=/etc/bash.bashrc, which sources
    # /etc/shinit_v2 and re-selects GCP plugins in each child shell.
    startup.write_text(
        "export NCCL_ENV_PLUGIN=gcp NCCL_NET_PLUGIN=gcp NCCL_PROFILER_PLUGIN=gcp\nexport STARTUP_WAS_RUN=yes\n"
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text('#!/bin/sh\n# Drop exec, -t, and container name.\nshift 3\nexec "$@"\n')
    docker.chmod(0o755)
    launch = tmp_path / "tests" / script_dir / f"{script}.sh"
    launch.parent.mkdir(parents=True)
    # Probe the actual environment in a child process of the launch script.
    launch.write_text(
        "python3 - <<'PROBE'\n"
        "import json, os\n"
        "from pathlib import Path\n"
        "names = ('NCCL_ENV_PLUGIN', 'NCCL_NET_PLUGIN', 'NCCL_PROFILER_PLUGIN', 'NCCL_NET', 'STARTUP_WAS_RUN', "
        "'NVTE_FLASH_ATTN_V2', 'NVTE_FLASH_ATTN_V3', 'NVTE_FLASH_ATTN_V4')\n"
        "Path('observed.json').write_text(json.dumps({key: os.environ.get(key) for key in names}))\n"
        "PROBE\n"
        f"exit {test_exit_code}\n"
    )
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "BASH_ENV": str(startup),
        "GITHUB_OUTPUT": str(tmp_path / "github-output"),
        "NCCL_NET": "inherited-network",
        "SCRIPT": script,
        "NVTE_FLASH_ATTN_V2": "0",
        "NVTE_FLASH_ATTN_V3": "1",
        "NVTE_FLASH_ATTN_V4": "1",
    }
    create_env = {**env, **step_env(create_step, expressions)}
    subprocess.run(["bash", "-c", create], cwd=tmp_path, env=create_env, check=True, capture_output=True, text=True)
    step = next(step for step in action["runs"]["steps"] if step.get("id") == "run-main-script")
    assert step["env"]["SCRIPT"] == "${{ inputs.script }}"
    run = substitute(step["run"], expressions)
    run_env = {**env, **step_env(step, expressions)}
    result = subprocess.run(["bash", "-eu", "-c", run], cwd=tmp_path, env=run_env, capture_output=True, text=True)
    assert result.returncode == test_exit_code, result.stderr
    assert not (tmp_path / "proof").exists()
    observed = json.loads((tmp_path / "observed.json").read_text())
    plugin = "none" if "gcp" in runner else "gcp"
    assert observed == {
        "NCCL_ENV_PLUGIN": plugin,
        "NCCL_NET_PLUGIN": plugin,
        "NCCL_PROFILER_PLUGIN": plugin,
        "NCCL_NET": "Socket" if "gcp" in runner else "inherited-network",
        "STARTUP_WAS_RUN": "yes",
        "NVTE_FLASH_ATTN_V2": "1",
        "NVTE_FLASH_ATTN_V3": "0",
        "NVTE_FLASH_ATTN_V4": "0",
    }


@pytest.mark.parametrize("script", ["L0_$(touch proof)", "L0_`touch proof`", 'L0_";touch proof;#', "../probe"])
@pytest.mark.parametrize("exit_code", [0, 7])
def test_result_logging_keeps_script_names_literal(tmp_path: Path, script: str, exit_code: int) -> None:
    action = yaml.safe_load(ACTION.read_text())
    step = next(step for step in action["runs"]["steps"] if step.get("id") == "check")
    assert step["env"]["SCRIPT"] == "${{ inputs.script }}"
    expressions = {
        "inputs.script": script,
        "steps.run-main-script.outputs.exit_code": str(exit_code),
        "steps.create.outputs.coverage-prefix": "e2e",
        "inputs.is-optional": "false",
        "github.run_id": "123",
    }
    run = substitute(step["run"], expressions)
    for command in ("docker", "uuidgen"):
        stub = tmp_path / command
        stub.write_text("#!/bin/sh\nexit 0\n")
        stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", **step_env(step, expressions)}
    env["GITHUB_OUTPUT"] = str(tmp_path / "output")
    result = subprocess.run(["bash", "-e", "-c", run], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == (0 if exit_code == 0 else 1), result.stderr
    assert not (tmp_path / "proof").exists()


@pytest.mark.parametrize("hardware", ["h100", "gb200"])
@pytest.mark.parametrize("directory", ["active", "flaky"])
@pytest.mark.parametrize("script", ["L0_probe", "L0_$(touch proof)", 'L0_"injected'])
def test_matrix_preserves_literal_script_names(tmp_path: Path, hardware: str, directory: str, script: str) -> None:
    workflow = yaml.safe_load((ACTION.parents[2] / "workflows/cicd-main.yml").read_text())
    job = "generate-test-matrix" if hardware == "h100" else "generate-gb200-test-matrix"
    run = next(step["run"] for step in workflow["jobs"][job]["steps"] if step.get("id") == "scan")
    root = tmp_path / "tests/functional_tests/launch_scripts" / hardware
    for category in ("active", "flaky"):
        (root / category).mkdir(parents=True)
    gpu_count = "4" if hardware == "h100" else "x4"
    headers = f"# CI_TIMEOUT=45\n# GPU_COUNT={gpu_count}\n"
    for tier in ("L0", "L1", "L2"):
        (root / "active" / f"{tier}_placeholder.sh").write_text(headers)
    (root / directory / f"{script}.sh").write_text(headers)
    output = tmp_path / "output"
    env = {**os.environ, "GITHUB_OUTPUT": str(output), "RUNNER_PREFIX": "nemo-ci-aws-gpu-x2"}
    result = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", run], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "proof").exists()
    matrices = dict(line.split("=", 1) for line in output.read_text().splitlines())
    prefix = "matrix_" if hardware == "h100" else "matrix_gb200_"
    entries = json.loads(matrices[prefix + ("l0" if directory == "active" else "flaky")])["include"]
    entry = next(entry for entry in entries if entry["script"] == script)
    assert entry["timeout"] == 45
    runner_prefix = "nemo-ci-aws-gpu-x" if hardware == "h100" else "nemo-ci-gcp-gpu-x"
    assert entry["runner"] == runner_prefix + "4"


@pytest.mark.parametrize("mount_fs", [True, False])
def test_mounted_cache_uses_container_local_config_locks(tmp_path: Path, mount_fs: bool) -> None:
    action = yaml.safe_load(ACTION.read_text())
    start_step = next(step for step in action["runs"]["steps"] if step.get("name") == "Start container")
    expressions = {
        "inputs.is_unit_test == 'false'": str(mount_fs).lower(),
        "inputs.test-data-path": "/shared/test-data",
        "github.run_id": "123",
        "inputs.runner": "nemo-ci-gcp-gpu-x2",
        "inputs.shard-id": "",
        "inputs.num-shards": "",
        "inputs.container-image": "test-image",
        "inputs.timeout": "1",
    }
    start = substitute(start_step["run"], expressions)
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\n[ "$1" != run ] || printf "%s\\n" "$@" > docker-args\n')
    docker.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", **step_env(start_step, expressions)}
    subprocess.run(["bash", "-c", start], cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    args = (tmp_path / "docker-args").read_text().splitlines()
    container_env = dict(args[i + 1].split("=", 1) for i, arg in enumerate(args) if arg == "--env")
    if mount_fs:
        assert container_env["HF_HOME"] == "/home/TestData/HF_HOME"
        assert container_env["HF_HUB_OFFLINE"] == "1"
        assert container_env["MEGATRON_CONFIG_LOCK_DIR"] == "/home/ubuntu/.cache/huggingface"
        assert args[args.index("--volume") + 1] == "/shared/test-data:/home/TestData"
    else:
        assert "MEGATRON_CONFIG_LOCK_DIR" not in container_env
        assert "HF_HUB_OFFLINE" not in container_env
        assert "--volume" not in args


@pytest.mark.parametrize("value", ["plain-value", "x $(touch proof)", "x`touch proof`", 'x";touch proof;#', ""])
def test_container_start_keeps_inputs_literal(tmp_path: Path, value: str) -> None:
    action = yaml.safe_load(ACTION.read_text())
    start_step = next(step for step in action["runs"]["steps"] if step.get("name") == "Start container")
    expressions = {
        "inputs.is_unit_test == 'false'": "true",
        "inputs.test-data-path": f"/shared/{value}",
        "github.run_id": "123",
        "inputs.runner": f"runner-{value}",
        "inputs.shard-id": value,
        "inputs.num-shards": value,
        "inputs.container-image": f"image-{value}",
        "inputs.timeout": "1",
    }
    start = substitute(start_step["run"], expressions)
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\n[ "$1" != run ] || printf "%s\\n" "$@" > docker-args\n')
    docker.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", **step_env(start_step, expressions)}
    subprocess.run(["bash", "-c", start], cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    assert not (tmp_path / "proof").exists()
    args = (tmp_path / "docker-args").read_text().splitlines()
    container_env = dict(args[i + 1].split("=", 1) for i, arg in enumerate(args) if arg == "--env")
    assert container_env["GHA_RUNNER"] == f"runner-{value}"
    assert container_env["SHARD_ID"] == value
    assert container_env["NUM_SHARDS"] == value
    assert args[args.index("--volume") + 1] == f"/shared/{value}:/home/TestData"
    assert args[-4:] == [f"image-{value}", "bash", "-c", "sleep 120"]


@pytest.mark.parametrize("step_key", [("name", "Start container"), ("id", "create")])
@pytest.mark.parametrize("timeout", ["a[$(touch proof)]+30", "30 + a[`touch proof`]", "1.5", ""])
def test_timeout_arithmetic_rejects_non_integers(tmp_path: Path, step_key: tuple[str, str], timeout: str) -> None:
    action = yaml.safe_load(ACTION.read_text())
    key, value = step_key
    step = next(step for step in action["runs"]["steps"] if step.get(key) == value)
    expressions = {
        "inputs.is_unit_test == 'false'": "true",
        "inputs.is_unit_test": "false",
        "inputs.test-data-path": "/shared/test-data",
        "github.run_id": "123",
        "contains(inputs.runner, 'gcp')": "false",
        "inputs.runner": "nemo-ci-aws-gpu-x2",
        "inputs.shard-id": "",
        "inputs.num-shards": "",
        "inputs.container-image": "test-image",
        "inputs.timeout": timeout,
    }
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\ntouch docker-called\n")
    docker.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", **step_env(step, expressions)}
    env["GITHUB_OUTPUT"] = str(tmp_path / "output")
    result = subprocess.run(
        ["bash", "-e", "-c", substitute(step["run"], expressions)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "timeout must be an integer" in result.stdout
    assert not (tmp_path / "proof").exists()
    assert not (tmp_path / "docker-called").exists()
    assert not (tmp_path / "job.sh").exists()
