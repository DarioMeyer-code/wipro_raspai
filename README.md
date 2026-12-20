# Edge AI on Raspberry Pi 5 with AI HAT+ 2 – Technical Guide

Technical guide of the WIPRO project *Edge AI auf Raspberry Pi 5 mit AI HAT+ 2: Evaluation, Modellintegration und Praxisleitfaden* (HSLU, autumn semester 2026).
Project team: Dario Meyer, Fabio Roos · Supervisor and client: Silvan Wegmann.

## AI assistance and license

We wrote the code in this repository with AI assistance (Claude) and tested it on the setup described in the *Tested with* lines. The texts are our own work; we used AI to revise their wording.

The code and documentation are licensed under the [MIT License](LICENSE). Files taken from other projects keep their original license (stated in the file header of the source files and listed here):

- `speech-to-text/code/stt_file.py` and `object-detection/code/postprocessing.py`: parts from [hailo-apps](https://github.com/hailo-ai/hailo-apps), MIT License
- `speech-to-text/build_hef/quartznet_cpu.py`: mel filterbank adapted from [librosa](https://github.com/librosa/librosa), ISC License
- `object-detection/code/pose_utils.py`: copied from [picamera2-examples](https://github.com/raspberrypi/picamera2-examples), BSD 2-Clause License
- `object-detection/code/models/nanodet.hef`: compiled and quantized by us from NanoDet-Plus-m-1.5x ([opencv/object_detection_nanodet](https://huggingface.co/opencv/object_detection_nanodet)). The model weights are licensed under the Apache License 2.0.

> **Scope of this guide:** it explains *how to do it why we did what we did and what came out of it*.

This README covers everything general: platform, setup, remote access, monitoring and cross-cutting troubleshooting. Each capability has its own folder with its own README, which follows the same structure every time.

---

## Table of Contents

- [Repository structure](#repository-structure)
- [1. Platform: hardware, software and versions](#1-platform-hardware-software-and-versions)
  - [1.1 Hardware components](#11-hardware-components)
  - [1.2 Software stack on the Raspberry Pi](#12-software-stack-on-the-raspberry-pi)
  - [1.3 Development host for model compilation](#13-development-host-for-model-compilation)
  - [1.4 Official documentation](#14-official-documentation)
- [2. Setup](#2-setup)
  - [2.1 Hardware assembly](#21-hardware-assembly)
  - [2.2 Operating system](#22-operating-system)
  - [2.3 Hailo software installation](#23-hailo-software-installation)
  - [2.4 Verification](#24-verification)
  - [2.5 Remote access](#25-remote-access)
  - [2.6 Monitoring dashboard (Netdata)](#26-monitoring-dashboard-netdata)
  - [2.7 Persistent system log (deviation from the default)](#27-persistent-system-log-deviation-from-the-default)
- [3. Working method per capability](#3-working-method-per-capability)
- [4. Recommendations and limitations](#4-recommendations-and-limitations)
  - [4.1 Model overview](#41-model-overview)
  - [4.2 Known limitations](#42-known-limitations)
- [5. Troubleshooting](#5-troubleshooting)
- [Appendix](#appendix)

---

## Repository structure

| Part | Use case | Status | Folder |
|---|---|---|---|
| Architecture overview | How the machines, the software stack, the model sources and the data flow of each capability fit together | Diagrams and tables, state 04.12.2026 | [architecture/](architecture/README.md) |
| Initial setup | Raspberry Pi 5 with AI HAT+ 2 ready for all capabilities: OS, Hailo software, remote access, monitoring | Running and verified (`hailortcli fw-control identify`, 04.12.2026) | [Chapter 2](#2-setup), scripts in [setup/](setup/) |
| Setup for DFC | Docker environment on an x86 PC with GPU to compile external models to `.hef` with the Dataflow Compiler 5.1.0 | Image `hailo-dfc:5.1.0` built and used for NanoDet (object detection), QuartzNet (speech-to-text) and DistilGPT2 (conversational AI) | [setup/dfc/](setup/dfc/README.md) |
| Conversational AI | Offline text chat with a local LLM via REST API or browser UI | All five catalog models run via the REST API and are measured; Open WebUI needs one setting change; external model DistilGPT2 fails at parsing (DFC 5.1.0) | [conversational-ai/](conversational-ai/README.md) |
| Speech-to-Text | Offline transcription of speech from a USB microphone | Official model Whisper-Base running (English and German, command line and web UI); external model QuartzNet does not compile completely (138 of 171 convolutions), not pursued further | [speech-to-text/](speech-to-text/README.md) |
| Object detection | Live object detection on Camera Module 3 video, viewed in the browser | Official models running, benchmark done; external model NanoDet-Plus-m-1.5x compiled and running | [object-detection/](object-detection/README.md) |

---

## 1. Platform: hardware, software and versions

This chapter is the reference setup that all procedures in this repository were tested with. It lists the hardware, the software stack on the Raspberry Pi and the host we use to compile external models. Update the tables when a component changes.

Check the current state on the Pi with [`setup/check_platform.sh`](setup/check_platform.sh). It prints kernel, Hailo, camera, audio, temperature and disk, so you can countercheck the versions below.

### 1.1 Hardware components

| Component | Model / identifier | Role | Last verified |
|---|---|---|---|
| Single-board computer | Raspberry Pi 5, host name `wiproraspai` (user `wiprouser`) | Host computer: OS, CPU pre/post-processing, web servers | 11.10.2026 |
| AI accelerator | Raspberry Pi AI HAT+ 2 with Hailo-10H, PCIe `0001:01:00.0` | Neural network accelerator. Has direct access to its own DRAM, which lets it run larger models such as LLMs and VLMs (DFC User Guide 5.1.0, section 1.4.2) | 11.10.2026 |
| Cooling | Raspberry Pi Active Cooler | Keeps the SoC below throttling temperature under load | – |
| Camera | Raspberry Pi Camera Module 3 (IMX708) | Video input for object detection (autofocus) | 11.10.2026 |
| Microphone / speaker | Jabra SPEAK 510 (USB) | Audio input/output for speech-to-text; detected without a driver | 11.10.2026 |

> The AI HAT+ 2 uses the **Hailo-10H**. Models compiled for the Hailo-8/8L (AI HAT+, AI Kit) do not run on it. HailoRT 5.x supports only the Hailo-10 and Hailo-15 families; the Hailo-8 stays on HailoRT 4.x (HailoRT User Guide 5.1.0, changelog v5.0.0, p. 8).

### 1.2 Software stack on the Raspberry Pi

Layer overview, from bottom (OS) to top (applications):

```
 Applications      hailo-ollama · Open WebUI (Docker) · rpicam-apps · Picamera2 scripts
 ─────────────────────────────────────────────────────────────────────────────
 Model format      HEF (Hailo Executable Format), compiled per chip (…_h10.hef)
 Runtime           HailoRT 5.1.1 (+ TAPPAS Core 5.1.0, Python bindings)
 Driver/firmware   hailo1x_pci kernel module (DKMS) · firmware 5.1.1
 OS                Raspberry Pi OS (Debian 13 trixie), kernel 6.18.65+rpt-rpi-2712
```

Versions per layer:

| Layer | Component | Version | Last verified |
|---|---|---|---|
| OS | Raspberry Pi OS | based on Debian 13 (trixie) | 11.10.2026 |
| OS | Kernel | `6.18.65+rpt-rpi-2712` (until 06.12.2026: `6.18.50+rpt-rpi-2712`) | 06.12.2026 |
| Driver / firmware / runtime | `hailo-h10-all` (HailoRT, PCIe driver `hailo1x_pci`, firmware) | 5.1.1 | 12.10.2026 |
| Runtime | `hailo-tappas-core` | 5.1.0 | 12.10.2026 |
| Models | `hailo-models` (pre-compiled vision HEFs) | 1.0.0-2 | 12.10.2026 |
| Models | `hailo-gen-ai-model-zoo` (LLM/VLM/Whisper HEFs, incl. `hailo-ollama`) | 5.1.1 | 11.10.2026 |
| Applications | `rpicam-apps` incl. `rpicam-apps-hailo-postprocess` | 1.13.0-1 | 13.10.2026 |
| Applications | `python3-picamera2` | 0.3.37 | 13.10.2026 |
| Applications | Open WebUI (Docker, `main` image) | v0.11.4 | September 2026 |
| Python | Python / OpenCV / NumPy (system packages) | 3.13.5 / 4.10.0 / 2.2.4 | 13.10.2026 |
| Python | FastAPI / uvicorn (object detection browser stream) | 0.143.0 / 0.54.0 | 13.–30.10.2026 |

**Version decision:** we stay on Hailo 5.1.1 and do not run `apt full-upgrade`. The reasons are in [2.3 Hailo software installation](#23-hailo-software-installation).

### 1.3 Development host for model compilation

External models are compiled to `.hef` on an x86 PC with the Hailo Dataflow Compiler (DFC), not on the Pi. Full details and the Dockerfile are in [setup/dfc](setup/dfc/README.md#3-our-setup-versions).

| Component | Version / model |
|---|---|
| Host OS | Garuda Linux (Arch-based), kernel `6.19.11-zen1-1-zen` |
| CPU / RAM | Intel Core i7-4790 (x86_64) / 31 GB |
| GPU / driver | NVIDIA GeForce GTX 1070 (Pascal, 8 GB) / 580.142 |
| Container image | `hailo-dfc:5.1.0`, based on `nvidia/cuda:12.5.1-devel-ubuntu24.04` |
| Inside the container | Ubuntu 24.04, Python 3.12, CUDA 12.5.1, cuDNN 9.10.2.21 |
| Hailo Dataflow Compiler | 5.1.0 (`py312` wheel), matches HailoRT 5.1.1 on the Pi |

### 1.4 Official documentation

| Source | What it covers |
|---|---|
| [Raspberry Pi: AI software](https://www.raspberrypi.com/documentation/computers/ai.html) | Hailo packages, vision demos, LLMs. The main reference for this guide |
| [Raspberry Pi: AI HAT+ / AI HAT+ 2](https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html) | Hardware, mounting |
| [Raspberry Pi: Camera](https://www.raspberrypi.com/documentation/accessories/camera.html) and [Camera software](https://www.raspberrypi.com/documentation/computers/camera_software.html) | Camera Module 3, rpicam-apps |
| [Raspberry Pi: Remote access](https://www.raspberrypi.com/documentation/computers/remote-access.html) | SSH, VNC, Raspberry Pi Connect |
| Tailscale: install on [Linux](https://tailscale.com/docs/install/linux), [macOS](https://tailscale.com/docs/install/mac), [Windows](https://tailscale.com/docs/install/windows) | Installing the client and joining a tailnet |
| [Netdata Agent deployment](https://learn.netdata.cloud/docs/netdata-agent) | Standalone Netdata Agent with and without Netdata Cloud |
| [hailo-apps](https://github.com/hailo-ai/hailo-apps) | Official Hailo applications (detection, pose, Whisper, …) |
| [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) / [Hailo Model Zoo GenAI](https://github.com/hailo-ai/hailo_model_zoo_genai) | Pre-compiled vision models / LLM, VLM and Whisper models |
| [Hailo Developer Zone: documentation](https://hailo.ai/developer-zone/documentation/) (sign-in required, select the version) | User guides of the Dataflow Compiler 5.1.0, HailoRT 5.1.0, TAPPAS 5.1.0, Model Zoo v5.1.0 and AI SW Suite. The other READMEs cite them by section and page. The page opens on the latest releases. This guide uses DFC 5.1.0, HailoRT 5.1.0, TAPPAS 5.1.0, Model Zoo v5.1.0 and AI SW Suite 2025-10; open them from the archive of each document. Page numbers refer to these versions |

The full source list is in [References](#references).

---

## 2. Setup

### 2.1 Hardware assembly

Follow the [AI HAT+ documentation](https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html): Active Cooler first, then the AI HAT+ 2 with the GPIO stacking header and the PCIe ribbon cable, then the camera ribbon cable.

The Camera Module 3 is optional and only needed for [object detection](object-detection/README.md) with a live image. Connect it with the Pi switched off, as described in [Camera software → Install a Raspberry Pi camera](https://www.raspberrypi.com/documentation/computers/camera_software.html#install-a-raspberry-pi-camera). The Raspberry Pi 5 has the smaller 22-pin camera connector ([Camera hardware](https://www.raspberrypi.com/documentation/accessories/camera.html)), so use a cable that fits it.

### 2.2 Operating system

Install Raspberry Pi OS (64-bit, with desktop, based on Debian 13 trixie) on the microSD card with Raspberry Pi Imager. The official documentation describes each step:

1. [Install Imager](https://www.raspberrypi.com/documentation/computers/imager.html#install-imager) on the client computer.
2. [Write an image](https://www.raspberrypi.com/documentation/computers/imager.html#write-an-image): select Raspberry Pi 5, Raspberry Pi OS (64-bit) and the microSD card.
3. [Customize the operating system](https://www.raspberrypi.com/documentation/computers/imager.html#os-customisation) and set:
   - host name `wiproraspai` and user `wiprouser`. The commands and URLs in this guide use these two names; no script depends on them. If you choose other names, replace them in the commands
   - Wi-Fi, time zone and keyboard layout of your location
   - SSH enabled, with password authentication (key-based login follows in [2.5](#25-remote-access))
   - Raspberry Pi Connect off. This guide uses Tailscale for remote access; the reason is in [2.5](#25-remote-access)
4. Start the Pi as described in [Headless setup](https://www.raspberrypi.com/documentation/computers/getting-started.html#headless-setup) and connect from the client in the same network with `ssh wiprouser@wiproraspai.local`. Tailscale follows in [2.5](#25-remote-access).

Then update the system once, before installing the Hailo software, as described in [AI software → Update Raspberry Pi OS](https://www.raspberrypi.com/documentation/computers/ai.html#update):

```bash
sudo apt update
sudo apt full-upgrade -y
sudo rpi-eeprom-update -a
sudo reboot
```

On a new installation no Hailo driver is installed yet, so the full upgrade cannot break it. The caution below and the section "Updating only the kernel" apply to a Pi that already runs the Hailo software.

> **Caution with `sudo apt full-upgrade`.** Hailo itself stays on 5.1.1, but a full upgrade also installs new kernels. The Hailo PCIe driver is an external DKMS module that must be rebuilt for every new kernel (HailoRT User Guide 5.1.0, chapter 9, p. 109), which only works if matching kernel headers exist and the 5.1.1 driver still compiles against that kernel. If either fails, `/dev/hailo0` is missing and no capability runs. Missing headers are exactly what broke our first installation ([T-S-01](#t-s-01-hailo-driver-installation-fails-because-of-missing-kernel-headers)).

**Updating only the kernel (tested 06.12.2026).** We updated from 6.18.50 to 6.18.65 to get the fix for the kernel vulnerability CVE-2026-98432 (fixed from 6.18.56 on). We installed only the kernel and header packages, not the other upgradable packages; `hailo-h10-all` stayed at 5.1.1:

```bash
sudo apt update
apt policy linux-image-rpi-2712 linux-headers-rpi-2712 hailo-h10-all | cat   # kernel and headers: same candidate version
apt-get -s install linux-image-rpi-2712 linux-headers-rpi-2712 | grep -E '^(Inst|Remv)'   # only linux-* packages, no Remv
sudo cp /boot/firmware/kernel_2712.img /boot/firmware/kernel_2712_6.18.50.img   # fallback copy of the old kernel
sudo cp /boot/firmware/initramfs_2712 /boot/firmware/initramfs_2712_6.18.50
sudo apt install linux-image-rpi-2712 linux-headers-rpi-2712
dkms status   # before rebooting: hailo1x_pci/5.1.1, 6.18.65+rpt-rpi-2712, aarch64: installed
sudo reboot
```

If `dkms status` does not list the new kernel, do not reboot. Fallback (not tested): add `kernel=kernel_2712_6.18.50.img` and `initramfs initramfs_2712_6.18.50 followkernel` to `/boot/firmware/config.txt`; the old modules stay in `/lib/modules/` as long as you do not run `apt autoremove`. The apt repository no longer offers 6.18.50, so going back through apt is not possible. After the reboot we checked the driver as in [2.4](#24-verification) and ran one test per capability with the same results as before.

Optional: pin kernel and Hailo packages with `sudo apt-mark hold <package>`.

### 2.3 Hailo software installation

Follow [AI software → Dependencies](https://www.raspberrypi.com/documentation/computers/ai.html#dependencies). Deviation for the AI HAT+ 2: install **`hailo-h10-all`**, not `hailo-all`; the latter is meant for Hailo-8/8L.

```bash
sudo apt install dkms              # builds the Hailo PCIe driver for each kernel
sudo apt install hailo-h10-all     # full steps: see the official page linked above
sudo reboot
```

If the driver package fails to configure (`iF h10-hailort-pcie-driver`, DKMS error `/lib/modules/<kernel>/build: No such file or directory`), see [T-S-01](#t-s-01-hailo-driver-installation-fails-because-of-missing-kernel-headers).

**Version decision: stay on Hailo 5.1.1.** The [Hailo Model Zoo](https://github.com/hailo-ai/hailo_model_zoo) on GitHub already targets Dataflow Compiler / HailoRT 5.4.0, but the Raspberry Pi apt repository only ships 5.1.1 for the AI HAT+ 2, and driver, firmware and runtime versions must match. Hailo itself refers Raspberry Pi users to these packages: "On the Raspberry Pi, use their apt server" ([hailo-apps installation guide](https://github.com/hailo-ai/hailo-apps/blob/main/doc/user_guide/installation.md)). Do not install a newer HailoRT manually from the Hailo Developer Zone: you would have to remove `hailo-h10-all`, and the community reports concrete problems on the Pi (5.3.0 driver needs a kernel patch, Gen-AI Model Zoo 5.3.0 package has wrong dependencies).

Check what the repository offers (read-only, installs nothing):

```bash
sudo apt update
apt policy hailo-h10-all h10-hailort-pcie-driver | cat
# hailo-h10-all:            Installed: 5.1.1  Candidate: 5.1.1  Version table: 5.1.1 only
# h10-hailort-pcie-driver:  Installed: 5.1.1  Candidate: 5.1.1  Version table: 5.1.1 only
```

`hailo-h10-all` bundles `h10-hailort-pcie-driver` (kernel module + firmware), `h10-hailort`, `python3-h10-hailort`, `hailo-tappas-core`, `python3-hailo-tappas` and `rpicam-apps-hailo-postprocess` (`apt-cache depends hailo-h10-all`).

Consequences:

- Additional `.hef` models must be compiled with a Dataflow Compiler version that matches HailoRT 5.1.x (we use DFC 5.1.0). Hailo releases DFC and HailoRT as pairs with the same version number; Suite 2025-10 pairs DFC 5.1.0 with HailoRT 5.1.0 (Hailo AI SW Suite User Guide 2025-10, section 4.1, table 2, p. 15, Developer Zone). HEFs from newer compilers usually do not run on an older HailoRT:
  - HailoRT returns `HAILO_HEF_NOT_SUPPORTED` with the note "Make sure the DFC version is compatible" (HailoRT User Guide 5.1.0, p. 166, Developer Zone).
  - For GenAI models, the DFC version "must match the HailoRT runtime version" (DFC User Guide 5.1.0, p. 155, Developer Zone).
  - A Hailo-10H example from the forum: HailoRT 5.1.0 reports `HAILO_HEF_FILE_CORRUPTED` for a Model Zoo 5.1.1 HEF; the answer is to use the 5.1.0 HEF ([Hailo Community](https://community.hailo.ai/t/hailo-10h-failed-to-configure-network-groups-7-and-hef-file-corrupted-91-errors-when-testing-tiny-yolov4-hef/18171)).
- `hailo-apps` supports HailoRT 5.1.1 for the Hailo-10H (supported: 5.1.1, 5.2.0 and 5.3.0 with the matching TAPPAS Core).
- External LLMs are not pursued, because the only known compile path requires 5.3.0 (see [conversational-ai/build_hef](conversational-ai/build_hef/README.md#why-we-stop-here)).

**Tested with:** Raspberry Pi OS trixie, kernel 6.18.50+rpt-rpi-2712, `hailo-h10-all` 5.1.1, `apt policy` checked 29.10.2026. Kernel update to 6.18.65+rpt-rpi-2712 on 06.12.2026, `hailo-h10-all` still 5.1.1.

### 2.4 Verification

```bash
hailortcli fw-control identify
```

Expected (excerpt):

```
Executing on device: 0001:01:00.0
Firmware Version: 5.1.1 (release,app)
Device Architecture: HAILO10H
```

If this fails, check the layers bottom-up:

```bash
lspci | grep -i hailo          # Hailo Technologies Ltd. Hailo-10H AI Processor [1e60:45c4]
dkms status                    # hailo1x_pci/5.1.1, <kernel>, aarch64: installed
lsmod | grep -i hailo          # hailo1x_pci
ls -l /dev/hailo*              # /dev/hailo0
dmesg | grep -i hailo          # ... Firmware loaded in 3684 ms, ... Added board 1e60-45c4, /dev/hailo0
hailortcli scan                # [-] Device: 0001:01:00.0
```

Same checks as in the HailoRT User Guide 5.1.0, section 3.6 (pp. 26–27); expected `lspci` output: p. 20.

Harmless message: `Cannot create log file hailort.log` means the current directory is not writable. Run the command from your home directory, or set `HAILORT_LOGGER_PATH` (HailoRT User Guide 5.1.0, section 6.3, p. 95; `NONE` disables the log file). If the warning also appears in your home directory, an older `hailort.log` owned by root is the likely cause (created by a command run with `sudo`; on our Pi from 17.09.2026). Remove it with `sudo rm ~/hailort.log`.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, 11.10.2026. Retested with kernel 6.18.65+rpt-rpi-2712, 06.12.2026.

### 2.5 Remote access

All procedures in this guide are carried out from a client computer over SSH. Tailscale provides the network path, and SSH provides the terminal.

| Method | Purpose | Use in this guide |
|---|---|---|
| Tailscale | Encrypted private network (WireGuard mesh VPN) between Pi and clients | Required |
| SSH | Terminal access; all commands are run this way | Required |
| VS Code Remote-SSH | Read and edit scripts on the Pi from the laptop | Recommended |
| VNC (WayVNC server, TigerVNC Viewer) | Graphical desktop of the Pi | Optional, for a graphical desktop |

> **Recommendation:** use SSH over Tailscale. Tailscale provides a VPN to the Pi and makes every service on the Pi reachable from any network. For example Open WebUI on port 8080, hailo-ollama on port 8000 and Netdata on port 19999.

#### Tailscale

Install Tailscale on the Pi ([Linux](https://tailscale.com/docs/install/linux)) and on the clients ([macOS](https://tailscale.com/docs/install/mac), [Windows](https://tailscale.com/docs/install/windows)). Sign all devices in to the same tailnet. If a team member uses their own Tailscale account, share the Pi with them instead ([Share your machines with other users](https://tailscale.com/docs/features/sharing)). Only the Pi is shared, not the rest of your tailnet, and you need to be an owner or admin of the tailnet to share it. We gave the second team member access this way. Addition from the official instructions:

- **Host name:** with MagicDNS the Pi is reachable as `wiproraspai`. This name is used instead of an IP address throughout this guide.

We do not use [Raspberry Pi Connect](https://www.raspberrypi.com/documentation/services/connect.html). Its documentation describes access through screen sharing and a remote shell only. The web services on the Pi (Netdata on port 19999, hailo-ollama on port 8000, Open WebUI on port 8080, the speech-to-text web UI on port 8020) need a network connection to these ports, which Tailscale provides.

#### SSH

SSH is already enabled if you followed [2.2](#22-operating-system). Otherwise enable it as described in the [official documentation](https://www.raspberrypi.com/documentation/computers/remote-access.html) ("Access a remote terminal with SSH").

Run the following commands **on your local computer (the client), not on the Pi**. The SSH key belongs to the computer you log in from, so repeat this once on every client. Connect with the Tailscale name instead of the local IP address:

```bash
ssh-keygen -t ed25519                  # only if the client has no SSH key yet
ssh-copy-id wiprouser@wiproraspai      # copies the client's public key to the Pi (asks for the password once)
ssh wiprouser@wiproraspai              # logs in without a password from now on
```

#### VS Code Remote-SSH

Use this to easely read and edit code within VS Code. If you prefere the Shell feel free to stick to the SSH-Terminal.

[VS Code Remote-SSH Installation](https://code.visualstudio.com/docs/remote/ssh)

#### VNC with TigerVNC (optional)

Skip this if you work in the terminal only. You need VNC to see the commands in the capability READMEs that open a window on the Pi desktop (`DISPLAY=:0 …`). Follow the [official documentation](https://www.raspberrypi.com/documentation/computers/remote-access.html#vnc) ("Screen share with VNC"); the Pi uses the preinstalled WayVNC server:

1. Enable the VNC server on the Pi: `sudo raspi-config` → Interface Options → VNC → Yes ([Enable the VNC server](https://www.raspberrypi.com/documentation/computers/remote-access.html#enable-the-vnc-server)).
2. Install TigerVNC Viewer on the client from the [TigerVNC releases](https://github.com/TigerVNC/tigervnc/releases) (linked from [tigervnc.org](https://tigervnc.org/)).
3. In TigerVNC, enter `wiproraspai` as the VNC server, confirm the certificate warning, and log in with the user and password set in [2.2](#22-operating-system) (here `wiprouser`).

Keep the default Wayland desktop with WayVNC and do not switch to X11 in `raspi-config`: under X11 with RealVNC Server, the camera previews of rpicam-apps and Picamera2 stutter and freeze (tested 12.12.2026).

> In the local network, the camera previews run smoothly over VNC. From outside the local network (Tailscale relay, mobile hotspot), VNC delivered only about one frame per second; the browser stream from [object-detection](object-detection/README.md) was also delayed, but delivered about two to three times as many frames (11.12.2026).

**Tested with:** Raspberry Pi OS trixie, Tailscale 1.104.1, TigerVNC Viewer 1.16.2. Retested on a new installation with Wayland, WayVNC 0.10.2 and Tailscale 1.106.4, 11.–12.12.2026.

#### Without internet

After the setup, all three capabilities run on the Pi without an internet connection; only installing packages and downloading models need internet. Without internet, connect to the Pi by its address in the local network (`hostname -I` on the Pi) instead of the Tailscale name. Tested on the new installation, December 2026.

### 2.6 Monitoring dashboard (Netdata)

We run the Netdata Agent standalone without Netdata Cloud ([Single agents without Cloud](https://learn.netdata.cloud/docs/netdata-agent#single-agents-without-cloud)). Install it **on the Pi** as described in [Install Netdata on Linux](https://learn.netdata.cloud/docs/netdata-agent/installation/linux), **without a claim token**. The dashboard is then opened from the client in the browser (see the table below).

| Topic | Details |
|---|---|
| Access | `http://wiproraspai:19999` over Tailscale. When asked to sign in, continue anonymously |
| Custom dashboard | Import [`setup/netdata_dashboard.json`](setup/netdata_dashboard.json) through the dashboard import in the Netdata web UI. It shows temperature, RAM and CPU on one page and uses only metrics Netdata collects by default. Without Netdata Cloud, the dashboard is saved in the browser of the client (IndexedDB `netdata-cache`), not on the Pi ([Netdata Community](https://community.netdata.cloud/t/custom-dashboard-without-account-login/5293)). It therefore survives a reinstallation of the Pi (seen 11.12.2026), but has to be imported again in every other browser |
| Production extension | The same agent can later be connected to Netdata Cloud without reinstalling ([Connect Agent to Cloud](https://learn.netdata.cloud/docs/netdata-cloud/connect-agent)). This adds access without VPN, multiple devices and alerts. The free plan allows 5 nodes |

#### Metrics for the capability measurements

| Metric | Source in Netdata | Status |
|---|---|---|
| CPU (total and per core), memory, disk and network I/O, per-application usage | Collected out of the box | Available |
| SoC temperature | `sensors` collector, chart `sensors.temperature_cpu_thermal-virtual-0_temp1_input` (kernel sensor `cpu-thermal`, the same as `/sys/class/thermal/thermal_zone0`) | Available. The chart `…rp1_adc…` in the same group is the RP1 I/O chip, not the SoC |
| Fan speed of the Active Cooler | `sensors.fan_pwmfan-isa-0000_fan1_input` | Available |
| Accelerator load (Hailo-10H) | Netdata has no Hailo collector | Not measured directly. Each capability measures the speed in the application instead: time per frame and frames per second for object detection, tokens per second for Conversational AI, real-time factor for speech-to-text (chapter 3 of each capability README). We did not use `hailortcli monitor`. It needs the application started with `HAILO_MONITOR=1` (HailoRT User Guide 5.1.0, p. 105), and according to Hailo it supports the Hailo-10H only from HailoRT 5.3.0 on (AI SW Suite User Guide 2026-10, p. 9). In our test on HailoRT 5.1.1 it showed no data: while `benchmark_video.py` ran with `HAILO_MONITOR=1`, `hailortcli monitor` printed only empty tables and "Monitor did not retrieve any files" (05.12.2026). **Assumption:** either the missing Hailo-10H support before 5.3.0 is the reason, or our program (Picamera2 `Hailo` class) does not use the model scheduler whose data the monitor shows (HailoRT User Guide 5.1.0, p. 105); we did not separate the two. |

The measurements read these values per test phase from the Netdata API instead of the web UI, for example the SoC temperature of the last 60 seconds:

```bash
curl -s "http://wiproraspai:19999/api/v1/data?chart=sensors.temperature_cpu_thermal-virtual-0_temp1_input&after=-60&format=json"
```

List all available chart IDs with `curl -s http://wiproraspai:19999/api/v1/charts`.

**Tested with:** Netdata v2.12.0-375-nightly, Raspberry Pi OS trixie, kernel 6.18.50+rpt-rpi-2712, 01.11.2026.

### 2.7 Persistent system log (deviation from the default)

Raspberry Pi OS keeps the systemd journal in RAM only (`/usr/lib/systemd/journald.conf.d/40-rpi-volatile-storage.conf` → `Storage=volatile`), so all messages are lost after a crash. Because the Pi hung twice during camera tests, we store the journal on the SD card, limited to 200 MB.

First get the config file [`setup/journald/50-wipro-persistent.conf`](setup/journald/50-wipro-persistent.conf) onto the Pi. Use one of the two options:

- **Option A (default): copy the file from your local computer.** Run this on the client, in the root folder of the repository cloned there:
  ```bash
  # on the client
  scp setup/journald/50-wipro-persistent.conf wiprouser@wiproraspai:~
  ```
- **Option B: clone the repository on the Pi.** As long as the repository is private, `git clone` asks for a GitHub login.
  ```bash
  # on the Pi
  git clone https://github.com/DarioMeyer-code/wipro_raspai.git ~/wipro_raspai
  ```

Then install the file on the Pi and write the journal to the SD card right away:

```bash
# on the Pi
sudo mkdir -p /etc/systemd/journald.conf.d
sudo mv ~/50-wipro-persistent.conf /etc/systemd/journald.conf.d/
# with option B instead: sudo cp ~/wipro_raspai/setup/journald/50-wipro-persistent.conf /etc/systemd/journald.conf.d/
sudo systemctl restart systemd-journald
sudo journalctl --flush        # moves the entries from RAM to /var/log/journal/ now, not only after the next reboot
```

Config file: [`setup/journald/50-wipro-persistent.conf`](setup/journald/50-wipro-persistent.conf). The higher number overrides the Raspberry Pi file, which stays untouched.

- Verify: `logger "WIPRO test"`, then `journalctl -n 5`. The entry should appear, and `ls /var/log/journal/` should list a folder `<id>`. A second folder `<id>.netdata` belongs to Netdata (2.6) and is not related to this setting.
- Read the kernel log of the previous boot after a crash: `journalctl -b -1 -k`.
- Undo: `sudo rm /etc/systemd/journald.conf.d/50-wipro-persistent.conf && sudo systemctl restart systemd-journald`.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, 12.10.2026. Retested on a new installation with kernel 6.18.65+rpt-rpi-2712 and option A, 11.12.2026: the folder `<id>` appeared only after `journalctl --flush`.

---

## 3. Working method per capability

Every capability is worked through along the same two paths: first the models officially supported on the AI HAT+ 2, then a model that is not supported out of the box and that we compile ourselves. Official material comes first; own code only where needed and justified.

With the setup from [chapter 2](#2-setup) complete, continue with the capability you are interested in. The capabilities do not depend on each other, so you can start with any of them. Run only one at a time on the Hailo-10H ([4.2](#42-known-limitations)).

- [Object detection](object-detection/README.md): detects objects in the image of the Camera Module 3 or in a test video
- [Speech-to-text](speech-to-text/README.md): transcribes speech from audio files
- [Conversational AI](conversational-ai/README.md): answers short questions with a language model on the Pi

Every capability README uses this structure:

| Chapter | Content |
|---|---|
| **0 Description and overview** | Use case, what the capability does, status |
| **1 Officially supported models (AI HAT+ 2)** | |
| 1.1 Research | What Raspberry Pi and Hailo offer for this capability |
| 1.2 Supported models | Table of the available pre-compiled models (`.hef`) |
| 1.3 Setup example with one model | Link to the official tutorial; only deviations from the official documentation are described here |
| **2 Integration of unsupported models** | Lives in its own subfolder `build_hef/` of the capability (with chapters 2.1–2.4 in its README). The capability README only links to it |
| 2.1 Research | Candidate models and whether they can be compiled for the Hailo-10H |
| 2.2 Our chosen model | Which model and why (one sentence) |
| 2.3 Compile to `.hef` | Steps with the Dataflow Compiler; DFC setup see [setup/dfc](setup/dfc/README.md) |
| 2.4 Integration of the compiled `.hef` | Running the own model on the Raspberry Pi |
| **3 Measurements** | |
| 3.1 Method and test setup | What is measured, how, with which script |
| 3.2 Results | Supported vs. own compiled model |
| **4 Troubleshooting for chapters 1 and 2** | Detailed explanation of every problem from chapters 1 and 2. In chapters 1 and 2 only a short description, the fix and a reference to the entry number here |
| **5 Implementation effort, limits and conclusion** | Effort, known limits, verdict |
| **6 References** | Official documentation, repositories, forum threads |

## 4. Recommendations and limitations

### 4.1 Model overview

One row per tested model. Figures stay in the capability README.

| Model | Capability | Source | Status | Details |
|---|---|---|---|---|
| deepseek_r1_distill_qwen:1.5b | Conversational AI | Hailo Gen-AI Model Zoo 5.1.1 | Runs out of the box | [conversational-ai](conversational-ai/README.md) |
| llama3.2:3b, qwen2.5-coder:1.5b, qwen2.5-instruct:1.5b, qwen2:1.5b | Conversational AI | Hailo Gen-AI Model Zoo 5.1.1 | Run via the REST API (30.11.2026) | [conversational-ai](conversational-ai/README.md) |
| DistilGPT2 | Conversational AI | Compiled by us (DFC 5.1.0) | Fails at parsing ([T-CA-03](conversational-ai/README.md#t-ca-03-dfc-parser-crashes-on-distilgpt2)) | [conversational-ai, chapter 2](conversational-ai/build_hef/README.md) |
| yolov8m_h10 | Object detection | `hailo-models` (apt) | Runs | [object-detection](object-detection/README.md) |
| yolov11m_h10 | Object detection | `hailo-models` (apt) | Runs | [object-detection](object-detection/README.md) |
| yolov5m_wo_spp, yolov11n, yolov11m, yolov11x | Object detection | Hailo Model Zoo v5.1.0 (via hailo-apps) | Runs; yolov11x reaches about 15 fps in our browser stream and about 29 fps in hailo-apps | [object-detection](object-detection/README.md) |
| NanoDet-Plus-m-1.5x | Object detection | Compiled by us (DFC 5.1.0) | Runs | [object-detection, chapter 2](object-detection/build_hef/README.md) |
| yolov8s_pose_h10 | Pose estimation | `hailo-models` (apt) | Runs | [object-detection](object-detection/README.md) |
| yolov8m_pose_h10 | Pose estimation | `hailo-models` (apt) | Runs, except in the rpicam demo ([T-OD-03](object-detection/README.md#t-od-03-pose-demo-draws-no-skeletons)) | [object-detection](object-detection/README.md) |
| yolov8m_pose | Pose estimation | Hailo Model Zoo v5.1.0 (via hailo-apps) | Runs | [object-detection](object-detection/README.md) |
| yolov5n_seg_h10 | Instance segmentation | `hailo-models` (apt) | Runs; the rpicam demo needs the Pi desktop | [object-detection](object-detection/README.md) |
| resnet_v1_50_h10 | Image classification | `hailo-models` (apt) | Runs | [object-detection](object-detection/README.md) |
| Whisper-Base | Speech-to-text | Hailo Gen-AI Model Zoo v5.1.0 | Runs (English and German); German output sometimes contains `<\|de\|>` ([T-STT-03](speech-to-text/README.md#t-stt-03-german-output-contains-de-instead-of-words)) | [speech-to-text](speech-to-text/README.md) |
| Whisper base (separate encoder and decoder HEFs) | Speech-to-text | hailo-apps 26.10.0, `speech_recognition` | Runs, English output only | [speech-to-text, 1.2](speech-to-text/README.md#12-supported-models) |
| QuartzNet 15x5 German | Speech-to-text | Compiled by us (DFC 5.1.0) | Does not compile completely (138 of 171 convolutions) | [speech-to-text, chapter 2](speech-to-text/build_hef/README.md) |

### 4.2 Known limitations

- Only pre-compiled `.hef` models run on the Hailo-10H. Compiling your own model requires the Hailo Dataflow Compiler on a separate x86 host, and the compiler version must match HailoRT 5.1.x.
- Ready-to-use LLMs in Gen-AI Model Zoo 5.1.1 have about 1.5–3 B parameters. Later Hailo releases add larger models (for example `qwen3:4b` in AI SW Suite 2026-10, AI SW Suite User Guide 2026-10, p. 6). **Assumption:** they need a newer HailoRT than 5.1.1.
- One process at a time: the camera can only be opened by one process (`Device or resource busy`). While hailo-ollama has a model loaded, object detection cannot open the Hailo-10H (`HAILO_OUT_OF_PHYSICAL_DEVICES`, see [conversational-ai, chapter 5](conversational-ai/README.md#5-implementation-effort-limits-and-conclusion)).
- Thermal behavior under long load was not tested. Our measurements used short loads (video files of 315 to 900 frames, recordings of 8 to 72 s, single LLM requests). In all of them `vcgencmd get_throttled` returned `0x0` and the SoC temperature stayed below 60 °C (details in chapter 3 of each capability README). These values come from the Raspberry Pi SoC, not from the Hailo-10H. The chip temperature of the Hailo-10H can be read with `get_chip_temperature()` (HailoRT User Guide 5.1.0, p. 319). Without a running model it was 46.2 °C and 45.9 °C on the two internal sensors; during the object detection benchmark on test video B (`benchmark_video.py`) 50.9 °C and 50.4 °C, with the SoC of the Pi at 51.0 °C (HailoRT 5.1.1, 05.12.2026). While hailo-ollama generated a reply with `deepseek_r1_distill_qwen:1.5b` (1,024 tokens in about 147 s), the chip temperature rose from 49.9 °C to 51.4 °C (TS0) within 90 s, while the SoC stayed between 47 and 50 °C (HailoRT 5.1.1, 06.12.2026). Reading the temperature works while another process uses the Hailo-10H, including while hailo-ollama has a model loaded. We did not measure it under long load:

```bash
cd ~ && python3 -c "from hailo_platform import Device; d=Device(); t=d.control.get_chip_temperature(); print('TS0:', t.ts0_temperature, 'TS1:', t.ts1_temperature)"
```

## 5. Troubleshooting

Add an entry as soon as a problem is solved. Use the symptom as the title. Entries are numbered consecutively per area:

| Prefix | Area | Where |
|---|---|---|
| `T-S-xx` | Setup and platform | this section |
| `T-OD-xx` | Object detection | [object-detection, chapter 4](object-detection/README.md#4-troubleshooting-for-chapters-1-and-2) |
| `T-STT-xx` | Speech-to-text | [speech-to-text, chapter 4](speech-to-text/README.md#4-troubleshooting-for-chapters-1-and-2) |
| `T-CA-xx` | Conversational AI | [conversational-ai, chapter 4](conversational-ai/README.md#4-troubleshooting-for-chapters-1-and-2) |

Capability-specific problems are documented in chapter 4 of the capability README, general ones here.

| ID | Issue | Where |
|---|---|---|
| T-S-01 | Hailo driver installation fails because of missing kernel headers | [below](#t-s-01-hailo-driver-installation-fails-because-of-missing-kernel-headers) |

**Template**

```markdown
### T-<area>-xx <symptom>
**Symptom:** exact error message or behavior, incl. the triggering command
**Cause:** one or two sentences
**Fix:** numbered commands
**Verification:** command and expected output
**Tested with:** kernel, HailoRT, date
```

### T-S-01 Hailo driver installation fails because of missing kernel headers

**Symptom:** `apt install hailo-h10-all` does not complete. DKMS reports

```
/lib/modules/6.18.52-v8-16k+//build: No such file or directory
```

and `dpkg -l` shows the packages only partly configured:

```
iF h10-hailort-pcie-driver 5.1.1
iU hailo-h10-all           5.1.1
```

**Cause:** the running kernel (`6.18.52-v8-16k+`) had no matching kernel headers, and none were available in the Raspberry Pi repositories, so DKMS could not build the Hailo PCIe driver. The accelerator itself was fine and was visible in `lspci`.

**Fix:** switch to the packaged kernel for which headers exist (`6.18.50+rpt-rpi-2712`), then configure the driver again.

```bash
sudo apt install --reinstall \
  linux-image-6.18.50+rpt-rpi-2712 \
  linux-headers-6.18.50+rpt-rpi-2712
sudo reboot
uname -r                                   # 6.18.50+rpt-rpi-2712
sudo dpkg --configure h10-hailort-pcie-driver
sudo reboot
```

**Verification:**

```bash
dkms status                   # hailo1x_pci/5.1.1, 6.18.50+rpt-rpi-2712, aarch64: installed
lsmod | grep -i hailo         # hailo1x_pci
ls -l /dev/hailo*             # /dev/hailo0
hailortcli fw-control identify  # Device Architecture: HAILO10H, Firmware 5.1.1
```

Note (06.12.2026): the repository no longer offers 6.18.50. To get a kernel with headers today, install the current packages with `sudo apt install linux-image-rpi-2712 linux-headers-rpi-2712` (see [2.2](#22-operating-system)).

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, 04.12.2026. Kernel update to 6.18.65+rpt-rpi-2712 with DKMS rebuild of `hailo1x_pci` 5.1.1: 06.12.2026.

---

## Appendix

### Command reference

| Command | Purpose |
|---|---|
| `hailortcli fw-control identify` | Check that the Hailo-10H is detected, show firmware |
| `hailortcli parse-hef <file.hef>` | Show inputs, outputs and target chips of a model |
| `dkms status` / `lsmod \| grep hailo` | Check driver build and kernel module |
| `vcgencmd measure_temp` / `vcgencmd get_throttled` | SoC temperature / undervoltage and throttling flags |
| `rpicam-hello --list-cameras` | Check that the camera is detected |
| `arecord -l` | List audio capture devices |
| `journalctl -b -1 -k` | Kernel log of the previous boot (after a crash) |
| `apt-cache policy hailo-h10-all` | Installed vs. available Hailo version |

### Scripts and configuration files

| File | Purpose |
|---|---|
| [`setup/check_platform.sh`](setup/check_platform.sh) | Read-only overview of kernel, Hailo, camera, audio, temperature and disk |
| [`setup/netdata_dashboard.json`](setup/netdata_dashboard.json) | Netdata custom dashboard: temperature, RAM, CPU (section 2.6) |
| [`setup/journald/50-wipro-persistent.conf`](setup/journald/50-wipro-persistent.conf) | Persistent system journal (section 2.7) |
| [`conversational-ai/proxy/hailo_ollama_proxy.py`](conversational-ai/proxy/hailo_ollama_proxy.py) | Reverse proxy between Open WebUI and hailo-ollama |
| [`object-detection/code/`](object-detection/code/README.md) | Browser stream, test video recording, benchmark |

### Abbreviations

| Abbreviation | Meaning |
|---|---|
| DFC | Hailo Dataflow Compiler |
| DKMS | Dynamic Kernel Module Support |
| HAT | Hardware Attached on Top |
| HEF | Hailo Executable Format |
| ISP | Image signal processor |
| LLM / VLM | Large language model / vision language model |
| MJPEG | Motion JPEG |
| NMS | Non-maximum suppression |
| NPU | Neural processing unit |
| SoC | System on a chip |

### References

Accessed between 09.10. and 15.10.2026 unless stated otherwise.

**Raspberry Pi**
- Raspberry Pi Ltd.: AI software. https://www.raspberrypi.com/documentation/computers/ai.html
- Raspberry Pi Ltd.: AI HAT+. https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html
- Raspberry Pi Ltd.: Camera. https://www.raspberrypi.com/documentation/accessories/camera.html
- Raspberry Pi Ltd.: Camera software. https://www.raspberrypi.com/documentation/computers/camera_software.html
- Raspberry Pi Ltd.: Remote access. https://www.raspberrypi.com/documentation/computers/remote-access.html
- Raspberry Pi Ltd.: Raspberry Pi Connect. https://www.raspberrypi.com/documentation/services/connect.html
- rpicam-apps (GitHub). https://github.com/raspberrypi/rpicam-apps
- Picamera2 (GitHub). https://github.com/raspberrypi/picamera2 · Manual: https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf
- picamera2-examples (GitHub, BSD-2-Clause). https://github.com/raspberrypi/picamera2-examples

**Hailo**
- Hailo user guides, Hailo Developer Zone (sign-in required): https://hailo.ai/developer-zone/documentation/
  - Dataflow Compiler User Guide, release 5.1.0
  - HailoRT User Guide, release 5.1.0
  - TAPPAS User Guide, release 5.1.0
  - Model Zoo User Guide, release v5.1.0
  - AI SW Suite User Guide, release 2025-10 (the suite with DFC 5.1.0; version table in section 4.1, p. 15)
  - AI SW Suite User Guide, release 2026-10 (changes in later releases, cited where the guide says "later releases")
- hailo-apps. https://github.com/hailo-ai/hailo-apps
- Hailo Model Zoo. https://github.com/hailo-ai/hailo_model_zoo
- Hailo Model Zoo GenAI. https://github.com/hailo-ai/hailo_model_zoo_genai
- Hailo TAPPAS. https://github.com/hailo-ai/tappas
- Hailo Model Explorer. https://hailo.ai/products/hailo-software/model-explorer-vision/
- Hailo Community. https://community.hailo.ai

**Other**
- Tailscale docs. https://tailscale.com/docs
- Netdata Agent docs. https://learn.netdata.cloud/docs/netdata-agent
- Docker Engine on Debian. https://docs.docker.com/engine/install/debian/
- Open WebUI, issue #30339. https://github.com/open-webui/open-webui/issues/30339
- Sam Meech-Ward: *Every Developer Needs a Raspberry Pi* (YouTube). https://www.youtube.com/watch?v=Vp4glSVPT8o
- Ultralytics (origin of the YOLO models). https://github.com/ultralytics/ultralytics
- PyTorch Hub ImageNet classes. https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt
