# Setup: Hailo Dataflow Compiler for external models (Hailo-10H)

This guide describes how we set up the **Hailo Dataflow Compiler (DFC)** to compile **custom models that are not part of the Hailo Model Zoo** for the Hailo-10H on the Raspberry Pi. It covers every step, including the errors we ran into along the way and how we fixed them.

---

## Table of Contents

- [1. Overview: what does what?](#1-overview-what-does-what)
- [2. Decisions and rationale](#2-decisions-and-rationale)
  - [Why Docker?](#why-docker)
  - [Why not the Hailo AI Software Suite?](#why-not-the-hailo-ai-software-suite)
  - [Why does the wheel have to be downloaded manually?](#why-does-the-wheel-have-to-be-downloaded-manually)
- [3. Our setup (versions)](#3-our-setup-versions)
  - [Host system](#host-system)
  - [Inside the container](#inside-the-container)
  - [Target system](#target-system)
  - [GPU requirements according to the DFC 5.1.0 User Guide](#gpu-requirements-according-to-the-dfc-510-user-guide)
- [4. Official documentation and downloads](#4-official-documentation-and-downloads)
  - [Relevant forum threads (GPU detection)](#relevant-forum-threads-gpu-detection)
- [5. Step-by-step guide](#5-step-by-step-guide)
  - [Step 0: Check the GPU](#step-0-check-the-gpu)
  - [Step 1: Install Docker](#step-1-install-docker)
  - [Step 2: Install the NVIDIA Container Toolkit](#step-2-install-the-nvidia-container-toolkit)
  - [Step 3: Download the DFC wheel](#step-3-download-the-dfc-wheel)
  - [Step 4: Create the project folder](#step-4-create-the-project-folder)
  - [Step 5: Create the Dockerfile](#step-5-create-the-dockerfile)
  - [Step 6: Build the image](#step-6-build-the-image)
  - [Step 7: Start the container](#step-7-start-the-container)
  - [Step 8: Verify the installation (inside the container)](#step-8-verify-the-installation-inside-the-container)
- [6. Final Dockerfile](#6-final-dockerfile)
- [7. Problems and solutions](#7-problems-and-solutions)
  - [7.1 `pacman -S nvidia-container-toolkit` → "failed to download"](#71-pacman--s-nvidia-container-toolkit--failed-to-download)
  - [7.2 Image build: `Could not find "cmake" executable!` for the `onnxsim` package](#72-image-build-could-not-find-cmake-executable-for-the-onnxsim-package)
  - [7.3 `hailo -h` → `ModuleNotFoundError: No module named 'pkg_resources'`](#73-hailo--h--modulenotfounderror-no-module-named-pkg_resources)
  - [7.4 `hailo -h` → `ModuleNotFoundError: No module named 'typeguard'`](#74-hailo--h--modulenotfounderror-no-module-named-typeguard)
  - [7.5 Image build: cuDNN `unmet dependencies` / `held broken packages`](#75-image-build-cudnn-unmet-dependencies--held-broken-packages)
  - [7.6 After a failed build, the container runs with the old image](#76-after-a-failed-build-the-container-runs-with-the-old-image)
  - [7.7 DFC does not find the GPU: "No GPU chosen and no suitable GPU found, falling back to CPU."](#77-dfc-does-not-find-the-gpu-no-gpu-chosen-and-no-suitable-gpu-found-falling-back-to-cpu)
  - [7.8 Early misunderstandings (for context)](#78-early-misunderstandings-for-context)
- [8. Differences depending on the host system](#8-differences-depending-on-the-host-system)
- [9. Everyday use](#9-everyday-use)
- [10. Next steps: compiling a model](#10-next-steps-compiling-a-model)

---

## 1. Overview: what does what?

| Component | Purpose | Where does it run? |
|---|---|---|
| **Dataflow Compiler (DFC)** | Converts a trained model (ONNX/TFLite) into a `.hef` file for the Hailo chip: **Parse → Optimize (quantization) → Compile** | x86_64 PC (in our case inside a Docker container) |
| **HailoRT** | Runtime that executes `.hef` files on the chip | Raspberry Pi with Hailo-10H |
| **Hailo Model Zoo** | Pre-trained models with ready-made `.hef` files | – (download) |
| **Hailo AI Software Suite** | Bundle of DFC, HailoRT, Model Zoo and example apps in matching versions (for the Hailo-10H since Suite 2025-07) | x86_64 PC |

**Workflow:**

```
Custom model (ONNX/TFLite)
        │
        ▼   [PC, Docker container with DFC]
  hailo parser   → .har
  hailo optimize → .har (quantized, using calibration data)
  hailo compiler → .hef
        │
        ▼   [Raspberry Pi with Hailo-10H]
  HailoRT runs the .hef
```

> **Important:** Models from the Hailo Model Zoo do **not** need the DFC, since ready-made `.hef` files are available there. We only need the DFC because we want to use **our own models**.

---

## 2. Decisions and rationale

### Why Docker?

- Hailo officially supports only **Ubuntu** (the DFC User Guide describes Ubuntu + venv + `pip install` of the wheel).
- Our machine runs **Garuda Linux** (Arch-based), which is not officially supported.
- Garuda ships a newer Python version, and some dependencies have different package names on Arch.
- **Solution:** A Docker container running Ubuntu 24.04 with Python 3.12, because the downloaded wheel is built for Python 3.12 (`py312`). Inside the container we follow the installation steps of the DFC User Guide (venv and `pip install` of the wheel). The container has its own Python, so the host Python is irrelevant.
- **Ubuntu and Python version:** The DFC User Guide 5.1.0 contradicts itself. Its changelog for v5.1.0 says "Added support for Ubuntu 24.04, and Python 3.12" and drops Ubuntu 20.04 and Python 3.8 (chapter 2, p. 9). Its *System Requirements* still list Ubuntu 20.04 or 22.04 and Python 3.8 to 3.10 (chapter 3.1, p. 23). We follow the changelog, which matches the wheel. The [Model Zoo 5.1.0 requirements](https://github.com/hailo-ai/hailo_model_zoo/blob/v5.1.0/docs/GETTING_STARTED.rst) also list Ubuntu 22.04/24.04 and Python 3.10 to 3.12.

> Note: The instructions for building our own Docker image do **not** come from Hailo. Hailo provides an official Docker image as part of the *AI Software Suite* (Suite 2025-10 contains DFC 5.1.0 for the Hailo-10H). We do not use it, see [Why not the Hailo AI Software Suite?](#why-not-the-hailo-ai-software-suite). Our Dockerfile implements the installation instructions from the DFC User Guide inside a container.

### Why not the Hailo AI Software Suite?

The Hailo AI Software Suite bundles DFC, HailoRT, Model Zoo, Model Zoo GenAI and TAPPAS in matching versions. Suite 2025-10 contains DFC 5.1.0 for the Hailo-10H (Suite User Guide 2025-10, section 4.1, table 2, p. 15). We do not use it, for three reasons:

- The Docker and the self-extracting installer variants require an Ubuntu host: 20.04/22.04 in Suite User Guide 2025-10 (sections 3.1.1 and 3.2.1), 22.04/24.04 in release 2026-10. Our host runs Garuda Linux.
- The Docker variant requires the Hailo PCIe driver to be installed on the host as a `.deb` package (chapter 4.1.2).
- For compiling we only need the DFC. HailoRT and TAPPAS run on the Raspberry Pi, not in the build container.

Instead we follow the manual installation path (Suite User Guide 2025-10, section 3.3) and install only the DFC wheel (`.whl`) into an Ubuntu 24.04 image, as described in the DFC User Guide.

### Why does the wheel have to be downloaded manually?

The DFC is **not available on PyPI**. It is only distributed through the Hailo Developer Zone (login required, licensed). `pip` therefore cannot fetch it automatically. The wheel's **dependencies** (TensorFlow, ONNX, onnxsim, etc.), on the other hand, are fetched automatically from PyPI.

> Do **not** commit the `.whl` file to a public Git repository, since it is covered by Hailo's license.

---

## 3. Our setup (versions)

### Host system

| Component | Value |
|---|---|
| OS | Garuda Linux (Arch-based), kernel `6.19.11-zen1-1-zen` |
| CPU | Intel Core i7-4790 @ 3.60 GHz, 8 threads, x86_64 |
| RAM | 31 GB |
| GPU | NVIDIA GeForce GTX 1070 (Pascal, 8 GB VRAM) |
| NVIDIA driver | 580.142 |
| Docker | from the Arch repos (`pacman`) |
| NVIDIA Container Toolkit | from the Arch repos (`pacman`) |

### Inside the container

| Component | Version |
|---|---|
| Base image | `nvidia/cuda:12.5.1-devel-ubuntu24.04` |
| Ubuntu | 24.04 |
| Python | 3.12 (default in Ubuntu 24.04) |
| CUDA | 12.5.1 |
| cuDNN | 9.10.2.21 |
| Hailo DFC | 5.1.0 (`py312` wheel) |

### Target system

| Component | Version |
|---|---|
| Raspberry Pi with Hailo-10H | – |
| HailoRT | 5.1.1 |

> **Match the versions:** The DFC version must match the HailoRT version on the Pi (Hailo-10H → DFC 5.x, Hailo-8/8L → DFC 3.x). DFC 5.1.0 and HailoRT 5.1.1 belong to the same 5.1 line. The exact compatibility is listed in the AI SW Suite User Guide 2025-10, section 4.1, table 2 (see [chapter 2](#2-decisions-and-rationale)). Check the HailoRT version on the Pi with:
> ```bash
> hailortcli --version
> ```

### GPU requirements according to the DFC 5.1.0 User Guide

- NVIDIA Pascal/Turing/Ampere architecture (e.g. Titan X Pascal, GTX 1080 Ti, RTX 2080 Ti, RTX A4000) → **GTX 1070 (Pascal) is supported**
- GPU driver 555+ → **580.142 ✔**
- CUDA 12.5.1
- cuDNN 9.10

> **Pascal warning:** According to [NVIDIA](https://forums.developer.nvidia.com/t/unix-graphics-feature-deprecation-schedule/60588), the **580** driver branch is the last one that supports Pascal cards. During system updates, make sure the driver is **not** upgraded to a newer branch (on Arch, e.g. switch to the `nvidia-580xx-dkms` package from the AUR), otherwise the GTX 1070 will stop working.

---

## 4. Official documentation and downloads

| Resource | Link |
|---|---|
| Hailo Developer Zone (login, free) | https://hailo.ai/developer-zone/ |
| Documentation (DFC User Guide, HailoRT User Guide, etc.) | https://hailo.ai/developer-zone/documentation/ |
| Software downloads (DFC wheel) | https://hailo.ai/developer-zone/software-downloads/ |
| Hailo Model Zoo (GitHub) | https://github.com/hailo-ai/hailo_model_zoo |
| Hailo Community Forum | https://community.hailo.ai/ |
| NVIDIA Container Toolkit – installation guide | https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html |
| NVIDIA CUDA Docker images | https://hub.docker.com/r/nvidia/cuda |

**Relevant parts of the DFC User Guide** (in the Developer Zone under *Documentation* → *Dataflow Compiler*; **select the matching version, in our case 5.1.0**):

- *System Requirements*: supported OS, Python, GPU, CUDA and cuDNN versions (in 5.1.0 the OS and Python lines are outdated, see [Why Docker?](#why-docker))
- *Installation*: Ubuntu + venv + `pip install` of the wheel (this is what our Dockerfile reproduces)
- Chapters on *Parsing*, *Model Optimization* and *Compilation*: for the next steps

**Hailo AI SW Suite User Guide** (Developer Zone → *Documentation* → *AI Software Suite*; release 2025-10, the suite that contains DFC 5.1.0): chapter 3 for the installation variants and section 4.1, table 2 *Release versions compatibility for Accelerators* (p. 15) for the DFC and HailoRT versions that belong together. Release 2026-10 has the same table in section 5.1 and documents later changes.

> The download links for the PDF guides in the Developer Zone are signed and expire. That is why only the path through the Developer Zone is given here, not direct links.
>
> **Make sure to use the guide for the installed version.** We initially looked at the guide for DFC 5.4.0 by mistake, while 5.1.0 is installed. Requirements can differ between versions.

### Relevant forum threads (GPU detection)

- https://community.hailo.ai/t/info-no-gpu-chosen-and-no-suitable-gpu-found-falling-back-to-cpu/16809
- https://community.hailo.ai/t/no-gpu-found-dataflow-compiler-v3-32-0/16989
- https://community.hailo.ai/t/problem-wigh-gpu-on-hailo-warning-reducing-optimization-level-to-0-the-accuracy-won-t-be-optimized-and-compression-won-t-be-used-because-there-s-no-available-gpu/18264

---

## 5. Step-by-step guide

The commands are for **Garuda/Arch**. For Ubuntu as the host, see [chapter 8](#8-differences-depending-on-the-host-system). Everything **inside the container** is identical on any host.

### Step 0: Check the GPU

```bash
lspci | grep -iE 'vga|3d'   # Which graphics card?
nvidia-smi                  # Is the NVIDIA driver running? Which version?
```

Expected: An NVIDIA card is listed, and `nvidia-smi` shows a driver version ≥ 555.

### Step 1: Install Docker

```bash
sudo pacman -S docker
sudo systemctl enable --now docker
sudo usermod -aG docker $USER
```

Then **log out and back in** so that `docker` works without `sudo`. Test:

```bash
docker run --rm hello-world
```

### Step 2: Install the NVIDIA Container Toolkit

This lets Docker pass the GPU through to containers.

```bash
garuda-update                 # or: sudo pacman -Syu  (see problem 7.1)
sudo pacman -S nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Test whether a container can see the GPU:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

Expected: The same table as `nvidia-smi` on the host.

### Step 3: Download the DFC wheel

1. Log in at https://hailo.ai/developer-zone/software-downloads/.
2. Select the product **Hailo-10H**.
3. Download **"Hailo Dataflow Compiler – Python package (whl)"**:
   - Version matching HailoRT on the Pi (in our case **5.1.0** for HailoRT 5.1.1)
   - Architecture **x86_64** (x64 and x86_64 are the same thing)
   - Note the Python version in the file name (in our case **py3.12**). It determines the Ubuntu version of the base image (Ubuntu 24.04 ships Python 3.12).

### Step 4: Create the project folder

```bash
mkdir -p ~/hailo/work && cd ~/hailo
mv ~/Downloads/hailo_dataflow_compiler-5.1.0-*.whl .
```

Structure:

```
~/hailo/
├── Dockerfile
├── hailo_dataflow_compiler-5.1.0-...-linux_x86_64.whl
└── work/          ← mounted into the container at /work
                     (models, calibration data, .har/.hef)
```

### Step 5: Create the Dockerfile

Copy the [`Dockerfile`](Dockerfile) from this folder of the repository to `~/hailo/Dockerfile`. Chapter 6 shows its content and explains each part.

### Step 6: Build the image

```bash
cd ~/hailo
docker build -t hailo-dfc:5.1.0 .
```

- The first build takes a long time (about 10 to 20 minutes) because `onnxsim` is compiled from source for Python 3.12.
- It must end with `Successfully tagged hailo-dfc:5.1.0`. **Only then** start the container. Otherwise you start an old image (see problem 7.6).
- Docker stores each step as a layer. Later changes **further down** in the Dockerfile only rebuild from that point onwards.

**What the build does:**

1. Pull the base image `nvidia/cuda:12.5.1-devel-ubuntu24.04` (Ubuntu + CUDA 12.5.1 + `nvcc`)
2. Install system packages via `apt-get`: Python 3.12, graphviz, build tools, cuDNN 9.10
3. Create a venv at `/opt/hailo`
4. Install the DFC wheel and its dependencies (this compiles `onnxsim`), then delete the wheel
5. Install missing Python packages (`setuptools<81`, `typeguard<3`)
6. Set the environment variable `CUDA_VISIBLE_DEVICES=0` (GPU fix)

### Step 7: Start the container

```bash
docker run -it --rm --gpus all -v ~/hailo/work:/work hailo-dfc:5.1.0
```

| Option | Meaning |
|---|---|
| `-it` | Interactive shell inside the container |
| `--rm` | The container is deleted on exit. The image remains, and so does everything in `~/hailo/work`. |
| `--gpus all` | The container may use the GPU. |
| `-v ~/hailo/work:/work` | The host folder is available inside the container at `/work`. |

> Anything **not** stored in `/work` is gone after exiting (because of `--rm`). Always keep models and results in `/work`.

On startup, the NVIDIA banner shows `CUDA Version 12.5.1`. That confirms the correct image is running.

### Step 8: Verify the installation (inside the container)

```bash
nvcc --version
# expected: Cuda compilation tools, release 12.5, V12.5.82

nvidia-smi
# expected: GTX 1070 is listed

pip show hailo-dataflow-compiler | grep Version
# expected: Version: 5.1.0

hailo -h
# expected: help text listing parser, optimize, compiler, ...
# and NO message "No GPU chosen and no suitable GPU found"

python -c "import hailo_model_optimization, tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
# expected: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

The last check imports `hailo_model_optimization`. On import, the DFC runs a test convolution (Conv2D) that loads cuDNN. If this runs without errors, CUDA and cuDNN are compatible.

Normal output from `hailo -h`, **not errors**:

- `HailoRT Version: Not Installed`: HailoRT runs on the Pi, not on the PC.
- `PCIe: No Hailo PCIe device was found`: The chip is in the Pi, not in the PC.
- `UserWarning: pkg_resources is deprecated`: Just a warning (see problem 7.3).
- TensorFlow messages such as `Unable to register cuDNN/cuFFT/cuBLAS factory`: harmless.

---

## 6. Final Dockerfile

The same content is in the file [`Dockerfile`](Dockerfile) in this folder. Copy that file into `~/hailo/` (step 5) instead of typing it.

```dockerfile
# Ubuntu 24.04 (Python 3.12) with CUDA 12.5.1 incl. nvcc,
# matching the GPU requirements of the DFC 5.1.0 User Guide
FROM nvidia/cuda:12.5.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
        python3 python3-venv python3-dev python3-pip \
        graphviz libgraphviz-dev build-essential \
        cmake ninja-build git \
        libcudnn9-cuda-12=9.10.2.21-1 \
        libcudnn9-headers-cuda-12=9.10.2.21-1 \
        libcudnn9-dev-cuda-12=9.10.2.21-1 \
    && rm -rf /var/lib/apt/lists/*

# venv, because Ubuntu 24.04 does not allow a global pip install (PEP 668)
RUN python3 -m venv /opt/hailo
ENV PATH=/opt/hailo/bin:$PATH

# Install the Hailo DFC (the wheel must be next to the Dockerfile)
COPY hailo_dataflow_compiler-*.whl /tmp/
RUN pip install --upgrade pip \
    && pip install /tmp/hailo_dataflow_compiler-*.whl \
    && rm /tmp/*.whl

# Missing/incompatible dependencies of the DFC wheel
RUN pip install "setuptools<81" "typeguard<3"

# Pin the GPU, because the DFC's automatic GPU selection fails
ENV CUDA_VISIBLE_DEVICES=0

WORKDIR /work
CMD ["bash"]
```

**Explanation per part:**

| Part | Purpose | Source |
|---|---|---|
| `nvidia/cuda:12.5.1-devel-ubuntu24.04` | Ubuntu 24.04 with CUDA 12.5.1. The `devel` variant includes `nvcc`. | DFC User Guide (CUDA 12.5.1) |
| `python3 python3-venv python3-dev python3-pip` | Python 3.12 with venv and headers | DFC User Guide |
| `graphviz libgraphviz-dev` | For model visualization | DFC User Guide |
| `build-essential cmake ninja-build git` | To compile `onnxsim` (no prebuilt wheel for Python 3.12) | Problem 7.2 |
| `libcudnn9-*=9.10.2.21-1` | cuDNN 9.10, including headers with a pinned version | DFC User Guide, problem 7.5 |
| `python3 -m venv /opt/hailo` | Virtual environment | DFC User Guide |
| `pip install …whl` | DFC and its dependencies | DFC User Guide |
| `setuptools<81` | Provides `pkg_resources` | Problem 7.3 |
| `typeguard<3` | Missing DFC dependency | Problem 7.4 |
| `CUDA_VISIBLE_DEVICES=0` | Bypasses the failing GPU selection | Problem 7.7 |

---

## 7. Problems and solutions

### 7.1 `pacman -S nvidia-container-toolkit` → "failed to download"

**Cause:** The local package database or mirrors were outdated.

**Solution:** Update the system first, then install:

```bash
garuda-update          # or: sudo pacman -Syu
sudo pacman -S nvidia-container-toolkit
```

> The commands from the Hailo documentation (`curl … | gpg …`, `apt-get install nvidia-container-toolkit`) are **for Ubuntu/Debian only** and do not work on Arch/Garuda. Only `nvidia-ctk runtime configure --runtime=docker` and `systemctl restart docker` carry over.
>
> During the update, check whether the NVIDIA driver is being upgraded to a branch above 580 (Pascal support, see Chapter 3).

### 7.2 Image build: `Could not find "cmake" executable!` for the `onnxsim` package

```
AssertionError: Could not find "cmake" executable!
ERROR: Failed to build 'onnxsim' when getting requirements to build wheel
```

**Cause:** There is no prebuilt wheel of the DFC dependency `onnxsim` for Python 3.12. `pip` therefore builds it from source, and `cmake` is missing from the image.

**Solution:** Add build tools to the `apt-get` line:

```dockerfile
cmake ninja-build git
```

> The Python version on the host plays **no role** here. The build runs entirely inside the container.

### 7.3 `hailo -h` → `ModuleNotFoundError: No module named 'pkg_resources'`

**Cause:** `pkg_resources` is part of `setuptools`. A Python 3.12 venv no longer includes `setuptools` automatically, and newer setuptools versions (81 and up) remove `pkg_resources`.

**Solution:**

```dockerfile
RUN pip install "setuptools<81"
```

After this, only a harmless `UserWarning: pkg_resources is deprecated` remains.

### 7.4 `hailo -h` → `ModuleNotFoundError: No module named 'typeguard'`

**Cause:** The DFC wheel does not declare this dependency completely.

**Solution:**

```dockerfile
RUN pip install "typeguard<3"
```

(`<3` because the DFC expects the older `@typechecked` behavior. If that causes problems, try `typeguard` without a version constraint.)

**How to find missing packages:** Instead of rebuilding for every package, test inside the running container:

```bash
pip check                 # lists missing/incompatible dependencies
pip install <package>     # install the missing package
hailo -h                  # repeat until it runs
```

Then add all packages you found to the Dockerfile and rebuild. Important: Add new packages in a **separate `RUN` line below** the wheel installation, so that Docker reuses the cache and `onnxsim` does not have to be recompiled.

### 7.5 Image build: cuDNN `unmet dependencies` / `held broken packages`

```
libcudnn9-dev-cuda-12 : Depends: libcudnn9-headers-cuda-12 (= 9.10.2.21-1)
                        but it is not going to be installed
E: Unable to correct problems, you have held broken packages.
```

**Cause:** `libcudnn9-dev-cuda-12` requires the headers in **exactly the same version**. However, apt automatically picks the newest version for the headers.

**Solution:** Specify the headers explicitly with the version as well:

```dockerfile
libcudnn9-cuda-12=9.10.2.21-1 \
libcudnn9-headers-cuda-12=9.10.2.21-1 \
libcudnn9-dev-cuda-12=9.10.2.21-1 \
```

Show available versions (inside the container):

```bash
apt-cache madison libcudnn9-cuda-12
```

### 7.6 After a failed build, the container runs with the old image

**Symptom:** On startup, `CUDA Version 12.6.3` appears instead of 12.5.1, and `nvcc` is missing.

**Cause:** The `docker build` had failed, so the tag `hailo-dfc:5.1.0` still pointed to the old image.

**Solution:** Before starting, check that the build ends with `Successfully tagged hailo-dfc:5.1.0`. The NVIDIA banner on container startup shows the image's CUDA version.

### 7.7 DFC does not find the GPU: "No GPU chosen and no suitable GPU found, falling back to CPU."

**Symptom:** TensorFlow detects the GPU (`GPU:0`), `nvidia-smi` works inside the container, and the GPU meets the requirements. Still, the DFC reports:

```
[info] No GPU chosen and no suitable GPU found, falling back to CPU.
```

**Why this matters:** Without a detected GPU, the DFC sets the optimization level to 0 (DFC User Guide 5.1.0, p. 94: default level 0 for CPU only). Quantization is then not optimized for accuracy, and no compression is used. Compilation still works, but the model becomes less accurate.

**First attempt: adjust CUDA and cuDNN versions.** Our first image used `nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04` (CUDA 12.6, cuDNN 9, no `nvcc`). We switched to exactly **CUDA 12.5.1 and cuDNN 9.10** as required by the User Guide (`-devel` image + cuDNN via apt). Result: the versions matched, but the message persisted.

**Analysis in the DFC code:** The message comes from:

```bash
grep -rln "no suitable GPU" /opt/hailo/lib/python3.12/site-packages
# → hailo_model_optimization/__init__.py
```

The relevant code excerpt:

```python
# GPU selection logic before importing TensorFlow
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    gpu = select_least_used_gpu()
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = "99"
        logger.info("No GPU chosen and no suitable GPU found, falling back to CPU.")
```

- The automatic selection (`select_least_used_gpu` from `acceleras/utils/nvidia_smi_gpu_selector.py`) **only** runs if `CUDA_VISIBLE_DEVICES` is not set.
- If it fails, the DFC sets `CUDA_VISIBLE_DEVICES=99` (a non-existent GPU), and everything runs on the CPU.
- Suspected reason for the failure: The GTX 1070 also drives the desktop (about 1 GB of VRAM in use) and is therefore not considered "free enough". Not verified conclusively, but irrelevant for the fix.

**Solution:** Set `CUDA_VISIBLE_DEVICES` to the GPU ourselves. The automatic selection is then skipped:

```dockerfile
ENV CUDA_VISIBLE_DEVICES=0
```

Test without a rebuild (inside the container):

```bash
CUDA_VISIBLE_DEVICES=0 hailo -h
CUDA_VISIBLE_DEVICES=0 python -c "import hailo_model_optimization, tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
# → [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

> Note: the DFC User Guide 5.1.0 (p. 84) says that in Hailo's Docker the GPU is only used if TensorFlow is imported before the DFC packages. Our check works with `CUDA_VISIBLE_DEVICES=0`; if the GPU is still not found, import `tensorflow` first.

> With multiple GPUs, set the appropriate index (as shown by `nvidia-smi`). Alternatively, set the variable at startup instead of in the image: `docker run -e CUDA_VISIBLE_DEVICES=0 …`

### 7.8 Early misunderstandings (for context)

- **"x64 vs. x86":** The wheel `…linux_x86_64.whl` works on any 64-bit Intel/AMD PC. x64, x86_64 and AMD64 all refer to the same thing. It would not work on ARM (Raspberry Pi, Apple Silicon).
- **Hailo-8 vs. Hailo-10H:** HailoRT 5.x means Hailo-10H, which requires DFC 5.x. Packages for Hailo-8 (DFC 3.x, HailoRT 4.x) do not fit.
- **Host Python:** The host's Python is irrelevant for the container. The container brings its own Python.

---

## 8. Differences depending on the host system

**Everything inside the container is identical**, regardless of the host. The Dockerfile, the build and all commands in Chapter 5 from Step 3 onward work the same way. Only the host setup (Docker + NVIDIA Container Toolkit) differs.

| Step | Garuda / Arch (our setup) | Ubuntu / Debian |
|---|---|---|
| Update the system | `garuda-update` or `sudo pacman -Syu` | `sudo apt update && sudo apt upgrade` |
| Install Docker | `sudo pacman -S docker` | `sudo apt install docker.io` (or Docker CE per the [Docker docs](https://docs.docker.com/engine/install/ubuntu/)) |
| Start Docker | `sudo systemctl enable --now docker` | same |
| Add user to the `docker` group | `sudo usermod -aG docker $USER` | same |
| NVIDIA Container Toolkit | `sudo pacman -S nvidia-container-toolkit` | Add the NVIDIA repo + `sudo apt-get install -y nvidia-container-toolkit` (see below) |
| Configure the Docker runtime | `sudo nvidia-ctk runtime configure --runtime=docker` + `sudo systemctl restart docker` | same |
| NVIDIA driver (Pascal) | Stay on the 580 branch (`nvidia-580xx-dkms`, AUR) | Driver ≥ 555 and no newer than the 580 branch for Pascal, e.g. `nvidia-driver-580` |

**NVIDIA Container Toolkit on Ubuntu** (from the Hailo documentation and the [NVIDIA guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)):

```bash
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
  sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
&& curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

**Directly on Ubuntu without Docker:** On a native Ubuntu 24.04, you can also work without Docker, as described in the User Guide (venv + `pip install` of the wheel). In that case, CUDA 12.5.1 and cuDNN 9.10 must be installed on the host. The fixes from 7.3, 7.4 and 7.7 (setuptools, typeguard, `CUDA_VISIBLE_DEVICES`) apply there as well.

**Without an NVIDIA GPU:** Skip the Container Toolkit part and start the container without `--gpus all`. The DFC then works on the CPU, but optimization only runs at level 0 (see 7.7; DFC User Guide 5.1.0, p. 94).

**Windows/WSL2:** According to the [Hailo forum](https://community.hailo.ai/t/get-error-when-install-ai-software-suite-on-wsl2/17165/4), the DFC does not support the GPU under WSL2. The DFC User Guide 5.1.0 says the same (p. 23: WSL2 "does not currently support GPU").

---

## 9. Everyday use

```bash
# Start the container
docker run -it --rm --gpus all -v ~/hailo/work:/work hailo-dfc:5.1.0

# Work inside the container (files in /work = ~/hailo/work on the host)
hailo -h

# Leave the container
exit
```

**Switching to a new DFC version:**

1. Put the new wheel in `~/hailo/` and remove the old one.
2. Check the *System Requirements* in the User Guide of the new version (CUDA/cuDNN/Python) and adjust the base image or the cuDNN version in the Dockerfile accordingly.
3. Build with a new tag, e.g. `docker build -t hailo-dfc:5.x.y .`
4. Check that the new DFC version matches the HailoRT version on the Pi.

**Managing images:**

```bash
docker images                    # list existing images
docker image rm hailo-dfc:old    # delete an old image
docker system prune              # clean up unused layers/containers
```

---

## 10. Next steps: compiling a model

The environment is ready. For a custom model, the workflow looks like this (details in the DFC User Guide):

1. **Export:** Export PyTorch models to ONNX first (`torch.onnx.export`).
2. **Parse:** `hailo parser onnx <model>.onnx …` → `.har`
3. **Optimize:** `hailo optimize <model>.har --calib-set-path <calibration-data> …`
   - Requires **calibration data**: typically a few hundred representative input images
4. **Compile:** `hailo compiler <model>_optimized.har …` → `.hef`
5. Copy the `.hef` to the Raspberry Pi and run it with HailoRT 5.1.1.

The exact options for the Hailo-10H (for example `--hw-arch hailo10h`, start and end nodes when parsing) are documented per model:

- Object detection: [NanoDet](../object-detection/build_hef_fromExternalModel/README.md) (compiled and running on the Pi)
- Speech-to-text: [QuartzNet 15x5 German](../speech-to-text/build_hef_fromExternalModel/README.md) (compiles only in parts)
- Conversational AI: [DistilGPT2](../conversational-ai/build_hef_fromExternalModel/README.md) (parser fails)

**Tested with:** host Garuda Linux (kernel `6.19.11-zen1-1-zen`, NVIDIA driver 580.142, GeForce GTX 1070), Docker image `hailo-dfc:5.1.0` built on 22.10.2026 from the [`Dockerfile`](Dockerfile) in this folder (Ubuntu 24.04, Python 3.12, CUDA 12.5.1, cuDNN 9.10.2, DFC 5.1.0), last used 26.11.2026 for QuartzNet.
