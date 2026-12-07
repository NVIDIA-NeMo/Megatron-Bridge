# docker

This directory contains Dockerfiles and supporting scripts for building the Megatron-Bridge
container and the NeMo Framework (NeMo-FW) image stack.

| Image | Dockerfile | Purpose |
|---|---|---|
| megatron-bridge | `Dockerfile.ci` | Megatron-Bridge development and CI container |
| fw-base | `Dockerfile.fw_base` | CUDA / TRT-LLM / vLLM / DeepEP base layer |
| fw-final | `Dockerfile.fw_final` | NeMo and NeMo-Run on top of megatron-bridge |

The full NeMo-FW stack is built in order: **fw-base → megatron-bridge → fw-final**.

---

## Megatron-Bridge container

`Dockerfile.ci` builds the Megatron-Bridge development and CI container. It installs the
package and all dependencies using [uv](https://github.com/astral-sh/uv).
Run from the repository root:

Prepare the submodule before building from a local checkout:

```bash
bash scripts/prepare_mcore.sh
```

```bash
docker build \
  -f docker/Dockerfile.ci \
  --target megatron_bridge \
  -t megatron-bridge:latest \
  .
```

The image installs [Mixture of Kittens](https://github.com/QiZhangNV/mixture-of-kittens)
on both `linux/amd64` and `linux/arm64`. Each platform's native wheel includes
GB200/B200 (`sm_100a`), GB300/B300 (`sm_103a`), and Rubin (`sm_107a`) kernels by default. This does not
enable MoK kernels on other GPUs or select MoK as a training backend.

The `mok-wheel` stage builds against the same base image's Python, PyTorch, and CUDA
as the final image, independently of the other Bridge dependencies. BuildKit caches
it by platform, base image, source revision, GPU targets, and installer; registry
caches must export intermediate stages with `mode=max` (as Bridge CI already does).
The build checks that the wheel contains every requested GPU target without requiring
a GPU. The base toolkit must support every requested target. The default base follows
the regular `fw-base` image selected in `Dockerfile.ci`; the installer's compiler check
fails early if that toolkit cannot build every requested target. The pinned MoK source
owns architecture selection and its ThunderKittens compatibility patches, applied by
`scripts/prepare_thunderkittens.sh`.

Build only the MoK wheel stage on either native builder, for example:

```bash
docker buildx build \
  --platform linux/arm64 \
  -f docker/Dockerfile.ci \
  --target mok-wheel \
  -t megatron-bridge-mok-wheel:arm64 \
  --load \
  .
```

Use `--platform linux/amd64` on an AMD64 builder. Full image builds use the existing
`megatron_bridge` target and install the wheel after dependency syncing. MoK is a
Docker-only dependency, outside `pyproject.toml` and `uv.lock`.

| Argument | Description |
|---|---|
| `BASE_IMAGE` | Base container |
| `CUBLAS_VERSION` | CUDA 13 cuBLAS archive version; defaults to `13.8.1.7` for x86_64 and Arm SBSA |
| `MCORE_TRIGGERED_TESTING` | When `true`, skips the uv lockfile check to allow testing against a different Megatron-LM version than the one pinned in the lockfile |
| `INSTALL_DIFFUSION_DEPS` | When `true`, runs `scripts/install_diffusion_deps.sh` to add WAN codecs to a CI image; defaults to `false` so CVE-carrying codecs stay out of shipped Framework images |
| `UV_CACHE_PRUNE_ARGS` | Extra arguments forwarded to `uv cache prune` after install |
| `PRESERVE_BASE_RUNTIME` | Preserve a validated base runtime through dependency installation; defaults to `False`. See [base runtime preservation](#preserving-a-validated-base-runtime). |

Use the diffusion dependency opt-in only for CI images that run the diffusion test suite:

```bash
docker build \
  -f docker/Dockerfile.ci \
  --target megatron_bridge \
  --build-arg INSTALL_DIFFUSION_DEPS=true \
  -t megatron-bridge-diffusion-tests:latest \
  .
```

The packages installed by `scripts/install_diffusion_deps.sh` are intentionally excluded from the
normal dependency solve in `pyproject.toml`. The installer consumes `scripts/diffusion-deps.lock`,
which pins package versions and accepted artifact hashes; its header records the regeneration
command. Do not enable this argument for the NeMo Framework image stack or other release images.

### Preserving a validated base runtime

For a base image with a validated, source-built Transformer Engine/PyTorch pairing
(such as a Rubin development image), pass `--build-arg PRESERVE_BASE_RUNTIME=True`
to `Dockerfile.ci`. The default is `False`, preserving the normal installation path.

When enabled, Bridge and FW-final dependency syncs skip installing Transformer
Engine and cuDNN frontend, and Bridge skips its public CUTLASS DSL and cuBLAS replacements.
FW-final inherits the setting from the Bridge image; it does not need a second
build argument. The build records the selected Torch, TE, cuDNN frontend, and
CUTLASS distribution versions and installation locations in
`/opt/base-runtime-packages.json`, then fails if later checks detect replacement
or shadowing. Optional TE/CUTLASS companion distributions are checked when present.

Use an immutable base image and retain the manifest with the build provenance.
This option does not repair an incompatible base, update native libraries, or
prove binary compatibility or GPU correctness. It intentionally uses base-supplied
versions instead of the lockfile's versions for these packages. Other build
layers and downstream images must not reinstall them; in particular, disable
any later internal cuDNN frontend/CUTLASS reinstallation. A later manual `uv sync`
does not automatically inherit the Docker commands' skip flags.

Validate the resulting image with import checks and training smoke tests. Both
normal and immutable-baseline MCore dependency-sync paths honor this option.
Older Bridge images without the opt-in environment variable remain supported
by `Dockerfile.fw_final`; the metadata guard is then a no-op.

### Mamba build workaround

Both dependency-install paths skip installing `mamba-ssm` during `uv sync`, while still
installing its dependencies. After the last sync, `common/install_mamba.sh` downloads the
Mamba 2.3.1 sdist specified in the resolved `uv.lock`, verifies its SHA-256 hash, applies
`patches/mamba.patch`, and installs it without resolving dependencies again.

The patch removes hardcoded C++17 flags from both CUDA-extension compiler argument lists,
allowing PyTorch to select its required C++ standard. The installer forces a source build
so Mamba cannot substitute an unpatched release wheel. It rejects a different locked version
or source, so the `ssm` extra in `pyproject.toml` pins `mamba-ssm` to the same version to keep a
fresh `uv lock` buildable. Move the pin, the installer, and the patch together when upgrading
Mamba, and remove the workaround once the selected release supports the container's PyTorch
headers without patching. A plain `uv sync` run later does not apply this Docker-only
workaround.

### FlashAttention-4 copies

`flash-attn-4` installs only the `flash_attn/cute` subpackage. The base image's flash-attn 2
owns `flash_attn` in system site-packages and lists its own directory first in
`flash_attn.__path__`, so a base-image `flash-attn-4` there would load instead of the locked copy
that `uv sync` installs into `/opt/venv`. Transformer Engine and Megatron Core decide whether to
use FlashAttention-4 from the venv copy's version, and `quack` resolves to the venv's
`quack-kernels`, so the older code would run against a newer `quack-kernels` and fail when its
kernels compile. After the last sync, the image therefore removes the base image's
`flash-attn-4` from system site-packages when the venv provides one. `/usr/bin/python3` then has
no FlashAttention-4. One file that flash-attn 2 installed under `flash_attn/cute`
(`hopper_helpers.py`) stays, so `flash_attn.cute` still imports there, as a namespace package
without the FlashAttention-4 modules. The removal does not affect vLLM, which imports its own
vendored copy, `vllm.vllm_flash_attn.cute`.

`common/check_flash_attn_4.py` runs at the end of the Megatron-Bridge and fw-final builds and
fails them if the `flash_attn.cute` or `quack` code Python imports differs from the version its
metadata reports. An fw-final build on a Megatron-Bridge image that predates the removal therefore
fails until that image is rebuilt, and a later `pip install` of `flash-attn-4` into system
site-packages reintroduces the shadowing.

---

## NeMo Framework image stack

### Step 1 — fw-base (`Dockerfile.fw_base`)

Builds the CUDA / TRT-LLM / vLLM / DeepEP base layer.
**Must be run from the repository root** — the build context must include `docker/common/` and `docker/patches/`.

Two modes are controlled by `FW_DEP_BUILDER` and `FW_BASE_FINAL`:

**With TRT-LLM (default):**

```bash
docker buildx build \
  -f docker/Dockerfile.fw_base \
  --target nemo_fw_base_final \
  --build-arg FW_DEP_BUILDER=trtllm_builder \
  --build-arg FW_BASE_FINAL=trtllm_install \
  --build-arg NEMO_FW_BASE_IMAGE=nvcr.io/nvidia/pytorch:26.02-py3 \
  --build-arg TRT_LLM_COMMIT=v1.3.0rc4 \
  --build-arg VLLM_VERSION=v0.14.1 \
  -t fw-base:latest \
  .
```

**Without TRT-LLM (faster, for development):**

```bash
docker buildx build \
  -f docker/Dockerfile.fw_base \
  --target nemo_fw_base_final \
  --build-arg FW_DEP_BUILDER=base \
  --build-arg FW_BASE_FINAL=fw_toolkit_builder \
  --build-arg NEMO_FW_BASE_IMAGE=nvcr.io/nvidia/pytorch:26.02-py3 \
  -t fw-base:latest \
  .
```

The image sets `NCCL_CUMEM_HOST_ENABLE=1`. With NCCL 2.32.5 and 2.32.6, `ncclCommAbort()` can
otherwise block forever while other ranks on the node are still running, so a failing rank hangs
instead of exiting. The megatron-bridge and fw-final images inherit the setting. Set it to `-1` at
run time to restore NCCL's own detection, or to `0` to disable the cuMem host path.

### Step 2 — megatron-bridge (`Dockerfile.ci`)

Built with the fw-base image as `BASE_IMAGE` (see [Megatron-Bridge container](#megatron-bridge-container)):

```bash
docker build \
  -f docker/Dockerfile.ci \
  --target megatron_bridge \
  --build-arg BASE_IMAGE=fw-base:latest \
  -t megatron-bridge:latest \
  .
```

### Step 3 — fw-final (`Dockerfile.fw_final`)

Installs NeMo and NeMo-Run on top of the megatron-bridge image.

```bash
docker build \
  -f docker/Dockerfile.fw_final \
  --target nemo_fw_final \
  --build-arg NEMO_FW_FINAL_BASE_IMAGE=megatron-bridge:latest \
  --build-arg NEMO_COMMIT=<commit-sha> \
  --build-arg NEMO_RUN_COMMIT=<commit-sha> \
  -t fw-final:latest \
  .
```

---

## Build arguments reference

### `Dockerfile.fw_base`

| Argument | Description |
|---|---|
| `NEMO_FW_BASE_IMAGE` | Base PyTorch container |
| `FW_DEP_BUILDER` | Stage used as the `fw_dep_builder` base. `trtllm_builder` to include TRT-LLM, `base` to skip it |
| `FW_BASE_FINAL` | Output stage. `trtllm_install` (with TRT-LLM) or `fw_toolkit_builder` (without) |
| `UV_VERSION` | uv version to install |
| `VLLM_VERSION` | vLLM git tag to build |
| `VLLM_WHEEL_SRC` | Stage supplying the vLLM wheel. `vllm_wheel_build` (default) builds it from source; `vllm_wheel_none` skips both the build and the install |
| `TRT_LLM_COMMIT` | TensorRT-LLM git commit or tag |
| `TRT_LLM_VERSION` | TensorRT-LLM version string embedded as an image environment variable |
| `TRT_VER` | TensorRT version for the TRT-LLM install scripts |
| `CUDA_VER` | CUDA version for the TRT-LLM install scripts |
| `CUDNN_VER` | cuDNN version for the TRT-LLM install scripts |
| `NCCL_VER` | NCCL version for the TRT-LLM install scripts |
| `CUBLAS_VER` | cuBLAS version for the TRT-LLM install scripts |
| `NVRTC_VER` | NVRTC version for the TRT-LLM install scripts |
| `REINSTALL_NSYS` | Set to `True` to reinstall Nsight Systems from the NVIDIA apt repo |
| `NSYS_VERSION` | Nsight Systems CLI version (default: `2026.5.1.161-265138896106v0`) |
| `REINSTALL_CUDNN` | Set to `True` to reinstall cuDNN from the NVIDIA apt repo |
| `CUDNN_VERSION` | cuDNN apt version (e.g. `9.18.1.3-1`) |
| `REINSTALL_NCCL` | Set to `True` to reinstall NCCL from the NVIDIA apt repo |
| `NCCL_VERSION` | NCCL apt version (e.g. `2.28.9-1+cuda13.0`) |
| `REINSTALL_CUBLAS` | Set to `True` to reinstall cuBLAS and cuBLASLt from the NVIDIA apt repo |
| `CUBLAS_VERSION` | cuBLAS apt version (e.g. `13.2.1.1-1`) |

### `Dockerfile.ci`

| Argument | Description |
|---|---|
| `BASE_IMAGE` | Base container; set to the fw-base image when building the full stack |
| `CUBLAS_VERSION` | CUDA 13 cuBLAS archive version; defaults to `13.8.1.7`. Installs cuBLAS/cuBLASLt and headers into the existing CUDA toolkit before native dependencies are built; skipped with `PRESERVE_BASE_RUNTIME=True` |
| `APPLY_PYTORCH_LIBRARY_FINALIZER_PATCH` | Set to `True` to apply the torch.library finalizer patch; `False` for base images it does not apply against (e.g. Rubin) |
| `INSTALL_DEEPEP` | Set to `True` to build and install DeepEP and nvshmem |
| `DEEPEP_COMMIT` | DeepEP git commit SHA |
| `MOK_COMMIT` | Full Mixture of Kittens source commit SHA; defaults to `81563b80e0c291161eae9d21fdecb47eab896082` |
| `MOK_ARCH` | GPU targets in each CPU platform's MoK wheel: `ALL` (default, Blackwell and Rubin), `SM100` (GB200/B200), `SM103` (GB300/B300), or `SM107` (Rubin) |
| `REINSTALL_NVSHMEM` | Set to `True` to reinstall nvshmem (`nvidia-nvshmem-cu13`) over the base image version; only applied when `INSTALL_DEEPEP=True` |
| `MCORE_TRIGGERED_TESTING` | Skip uv lockfile check for cross-version Megatron-LM testing |
| `INSTALL_DIFFUSION_DEPS` | Install the test-only WAN diffusion dependencies; defaults to `false` for Framework/release images |
| `UV_CACHE_PRUNE_ARGS` | Extra arguments for `uv cache prune` |
| `PRESERVE_BASE_RUNTIME` | Keep validated base TE/cuDNN frontend/CUTLASS/cuBLAS packages and verify package metadata; defaults to `False` |

### `Dockerfile.fw_final`

| Argument | Description |
|---|---|
| `NEMO_FW_FINAL_BASE_IMAGE` | Base image; must be a megatron-bridge image |
| `NEMO_COMMIT` | NeMo git commit SHA |
| `NEMO_RUN_COMMIT` | NeMo Run git commit SHA |

---

## Supporting files

FW-final uninstalls PyNvVideoCodec from the system interpreter.

FW-final removes only Ray's optional `jars/ray_dist.jar` archive and clears the uv
cache. Other files in `jars/` remain. Python Ray workloads remain supported; Java
workers and Python-to-Java cross-language calls are unsupported in this image.
A later Ray reinstall restores the archive and requires rerunning the removal.

| File | Description |
|---|---|
| `common/fw_pyproject.toml` | uv project config for the NeMo-FW virtual environment (copied into the fw-final container as `pyproject.toml`) |
| `common/install_cublas.sh` | Reinstall cuBLAS and cuBLASLt from the public NVIDIA CUDA apt repo |
| `common/install_nccl.sh` | Reinstall NCCL from the public NVIDIA CUDA apt repo |
| `common/install_cudnn.sh` | Reinstall cuDNN from the public NVIDIA CUDA apt repo |
| `common/install_mok.sh` | Build and verify the pinned Mixture of Kittens wheel |
| `common/install_nsys.sh` | Reinstall Nsight Systems from the public NVIDIA CUDA apt repo |
| `common/install_mamba.sh` | Build the locked Mamba sdist with the local C++ standard patch |
| `common/preserve_base_runtime.py` | Record and check selected base package metadata for opt-in runtime preservation |
| `common/check_flash_attn_4.py` | Fail the build when the `flash_attn.cute` or `quack` code Python imports differs from its installed metadata version |
| `patches/deepep.patch` | Patch applied to DeepEP during CI image build |
| `patches/mamba.patch` | Let Mamba's CUDA extension inherit PyTorch's C++ standard |
| `patches/vllm.patch` | Patch applied to vLLM after install in fw-base |
