#!/usr/bin/env bash
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

set -euxo pipefail

# The backport applies to this standalone MoK revision.
MOK_REVISION=ee7bdaba515fd3d557105d71809ec74cd523d5a1
WHEEL_DIR=$(realpath -m "${1:?Usage: install_mok_workspace.sh <wheel directory>}")
PYTHON="${UV_PROJECT_ENVIRONMENT:?Set UV_PROJECT_ENVIRONMENT to the training environment}/bin/python"

# ALL includes both GPU architectures supported by the pinned source.
export MOK_ARCH="${MOK_ARCH:-ALL}"
case "${MOK_ARCH}" in
    ALL) MOK_CUBINS=(sm_100a sm_103a) ;;
    SM100) MOK_CUBINS=(sm_100a) ;;
    SM103) MOK_CUBINS=(sm_103a) ;;
    *)
        echo "Unsupported MOK_ARCH '${MOK_ARCH}'; expected ALL, SM100 or SM103" >&2
        exit 1
        ;;
esac

WORK_DIR=$(mktemp -d)
WHEEL_STAGE=$(mktemp -d)
trap 'rm -rf "${WORK_DIR}" "${WHEEL_STAGE}"' EXIT

git init "${WORK_DIR}"
git -C "${WORK_DIR}" remote add origin https://github.com/QiZhangNV/mixture-of-kittens.git
git -C "${WORK_DIR}" fetch --depth 1 origin "${MOK_REVISION}"
git -C "${WORK_DIR}" checkout --detach "${MOK_REVISION}"
patch_file="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/mok-workspace-capacity.patch"
git -C "${WORK_DIR}" apply --check "${patch_file}"
git -C "${WORK_DIR}" apply "${patch_file}"
bash "${WORK_DIR}/scripts/prepare_thunderkittens.sh"

export NVCC="${CUDA_HOME:-/usr/local/cuda}/bin/nvcc"
export MOK_NVCC="${NVCC}"
# Docker builds have no GPU driver. Stubs are link inputs, never runtime libraries.
export LIBRARY_PATH="${CUDA_HOME:-/usr/local/cuda}/lib64/stubs${LIBRARY_PATH:+:${LIBRARY_PATH}}"
uv build --python "${PYTHON}" --wheel --no-build-isolation --no-cache --out-dir "${WHEEL_STAGE}" "${WORK_DIR}"
uv pip install --python "${PYTHON}" --no-deps --no-cache --reinstall-package mixture-of-kittens "${WHEEL_STAGE}"/*.whl

# Inspect the installed wheel without loading libcuda on GPU-less image builders.
MOK_EXTENSION=$("${PYTHON}" - "${WORK_DIR}/mok/functional.py" <<'PY'
import filecmp
import sys
from importlib.metadata import distribution
from sysconfig import get_config_var

package = distribution("mixture-of-kittens")
installed = package.locate_file("mok/functional.py")
if not filecmp.cmp(sys.argv[1], installed, shallow=False):
    raise RuntimeError(f"MoK install does not match the built source: {installed}")
extension = package.locate_file("mok/_C" + get_config_var("EXT_SUFFIX"))
assert extension.is_file(), f"MoK native extension missing: {extension}"
print(extension)
PY
)
"${CUDA_HOME:-/usr/local/cuda}/bin/cuobjdump" --list-elf "${MOK_EXTENSION}" > "${WORK_DIR}/cubins.txt"
cat "${WORK_DIR}/cubins.txt"
for MOK_CUBIN in "${MOK_CUBINS[@]}"; do
    grep -Fq ".${MOK_CUBIN}.cubin" "${WORK_DIR}/cubins.txt"
done
mkdir -p "${WHEEL_DIR}"
cp "${WHEEL_STAGE}/"*.whl "${WHEEL_DIR}/"
