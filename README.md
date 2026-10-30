# Edge AI on Raspberry Pi 5 with AI HAT+ 2 – Technical Guide

Technical guide of the WIPRO project *Edge AI auf Raspberry Pi 5 mit AI HAT+: Evaluation, Modellintegration und Praxisleitfaden* (HSLU, autumn semester 2026).
Project team: Dario Meyer, Fabio Roos · Supervisor and client: Silvan Wegmann, HSLU IoT Systems and Software Lab.

> **Scope of this guide:** it explains *how to do it and what came out of it*. *Why* we decided the way we did belongs in the project report. If a decision is needed to make a step understandable, one sentence is enough.

This README covers everything general: platform, setup, remote access, monitoring and cross-cutting troubleshooting. Each capability has its own folder with its own README, which follows the same structure every time.

## Repository structure

```
.
├── README.md                  ← this file: platform, setup, remote access, monitoring, troubleshooting
├── setup/                     ← scripts and config files referenced in this README
├── setup_dataflow_compiler_external_models/  ← DFC setup for compiling own models to .hef
├── conversational-ai/         ← capability: local chat LLM (hailo-ollama, Open WebUI)
├── speech-to-text/            ← capability: speech recognition
└── object-detection/          ← capability: object detection on camera video
```

| Capability | Use case | Status | Folder |
|---|---|---|---|
| Conversational AI | Offline text chat with a local LLM via REST API or browser UI | Official model running, measurements partial | [conversational-ai/](conversational-ai/README.md) |
| Speech-to-Text | Offline transcription of speech from a USB microphone | Not started | [speech-to-text/](speech-to-text/README.md) |
| Object detection | Live object detection on Camera Module 3 video, viewed in the browser | Official models running, benchmark done, external model open | [object-detection/](object-detection/README.md) |

### Conventions

- Language: English. Address the reader directly ("Install the package", "Check the output").
- Link to official documentation instead of copying it. Describe only what is missing there or what differs on our setup.
- Every procedure ends with a **Tested with** line (kernel, HailoRT, date).
- Every capability README uses the same chapters, see [4. Working method per capability](#4-working-method-per-capability).
- Code changes are committed together with the README section that describes them.

---

## 1. Tested versions

Reference setup that all procedures in this repository were tested with. Update this table when a component changes.

| Component | Version / model | Last verified |
|---|---|---|
| Single-board computer | Raspberry Pi 5 | 11.10.2026 |
| AI accelerator | Raspberry Pi AI HAT+ 2 (Hailo-10H), PCIe `0001:01:00.0` | 11.10.2026 |
| Operating system | Raspberry Pi OS based on Debian 13 (trixie) | 11.10.2026 |
| Kernel | `6.18.50+rpt-rpi-2712` | 11.10.2026 |
| Hailo packages | `hailo-h10-all` 5.1.1 (HailoRT, PCIe driver, firmware 5.1.1), `hailo-tappas-core` 5.1.0, `hailo-models` 1.0.0-2 | 12.10.2026 |
| Hailo Gen-AI Model Zoo | `hailo-gen-ai-model-zoo` 5.1.1 | 11.10.2026 |
| Camera software | `rpicam-apps` 1.13.0-1 incl. `rpicam-apps-hailo-postprocess`, `python3-picamera2` 0.3.37 | 13.10.2026 |
| Python / OpenCV / NumPy | 3.13.5 / 4.10.0 / 2.2.4 (system packages) | 13.10.2026 |
| Camera | Raspberry Pi Camera Module 3 (IMX708) | 11.10.2026 |
| Microphone / speaker | Jabra SPEAK 510 (USB) | 11.10.2026 |
| Cooling | Raspberry Pi Active Cooler | |
| Host name | `wiproraspai` (user `wiprouser`) | |

Check the current state on the Pi:

```bash
uname -r
hailortcli fw-control identify
dpkg -l | grep -Ei "hailo|rpicam-apps"
```

Or run [`setup/check_platform.sh`](setup/check_platform.sh), which prints all of the above in one go.

## 2. Platform overview

### 2.1 Hardware components

| Component | Role |
|---|---|
| Raspberry Pi 5 | Host computer: OS, CPU pre/post-processing, web servers |
| AI HAT+ 2 with Hailo-10H | Neural network accelerator, connected via PCIe. Has its own on-board RAM and can therefore also run LLMs and VLMs |
| Active Cooler | Keeps the SoC below throttling temperature under load |
| Camera Module 3 | Video input for object detection (autofocus) |
| Jabra SPEAK 510 (USB) | Audio input/output for speech-to-text; detected without a driver |

> **Important:** the AI HAT+ 2 (Hailo-10H) is **not** the same as the older AI HAT+ / AI Kit with Hailo-8 or Hailo-8L. Models compiled for Hailo-8/8L (`.hef`) do **not** run on the Hailo-10H, and guides written for those boards often do not apply. See [T-OD-03](object-detection/README.md#t-od-03-yolox-and-yolov5-personface-demos-run-without-detections) in object detection.

**TODO:** photo or diagram of the assembled system.

### 2.2 Software stack

```
 Applications      hailo-ollama · Open WebUI (Docker) · rpicam-apps · Picamera2 scripts
 ─────────────────────────────────────────────────────────────────────────────
 Model format      HEF (Hailo Executable Format), compiled per chip (…_h10.hef)
 Runtime           HailoRT 5.1.1 (+ TAPPAS Core 5.1.0, Python bindings)
 Driver/firmware   hailo1x_pci kernel module (DKMS) · firmware 5.1.1
 OS                Raspberry Pi OS (Debian 13 trixie), kernel 6.18.50+rpt-rpi-2712
```

### 2.3 Official documentation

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

The full source list is in [References](#references).

---

## 3. Setup

### 3.1 Hardware assembly

Follow the [AI HAT+ documentation](https://www.raspberrypi.com/documentation/accessories/ai-hat-plus.html): Active Cooler first, then the AI HAT+ 2 with the GPIO stacking header and the PCIe ribbon cable, then the camera ribbon cable.

**TODO:** deviations or pitfalls during assembly, if any; photos of the critical steps. Use a 5 A power supply (the Pi reported 5000 mA, `vcgencmd get_throttled` → `throttled=0x0` under load).

### 3.2 Operating system

Flash Raspberry Pi OS (64-bit, with desktop, based on Debian 13 trixie) with Raspberry Pi Imager, then update once as described in the official docs.

> **Do not run `sudo apt full-upgrade` without coordinating with the team.** A kernel update requires the Hailo PCIe driver to be rebuilt via DKMS and needs matching kernel headers. Missing headers are exactly what broke our first installation ([T-S-01](#t-s-01-hailo-driver-installation-fails-because-of-missing-kernel-headers)).

Optional (not applied yet): pin kernel and Hailo packages with `sudo apt-mark hold <package>`.

### 3.3 Hailo software installation

Follow [AI software → Dependencies](https://www.raspberrypi.com/documentation/computers/ai.html#dependencies). Deviation for the AI HAT+ 2: install **`hailo-h10-all`**, not `hailo-all`; the latter is meant for Hailo-8/8L.

```bash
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

- Additional `.hef` models must be compiled with a Dataflow Compiler version that matches HailoRT 5.1.x (we use DFC 5.1.0). HEFs from newer compilers usually do not run on an older HailoRT.
- `hailo-apps` supports HailoRT 5.1.1 for the Hailo-10H (supported: 5.1.1, 5.2.0 and 5.3.0 with the matching TAPPAS Core).
- External LLMs are not pursued, because the only known compile path requires 5.3.0 (see [conversational-ai/build_hef_fromExternalModel](conversational-ai/build_hef_fromExternalModel/README.md#why-we-stop-here)).

**Tested with:** Raspberry Pi OS trixie, kernel 6.18.50+rpt-rpi-2712, `hailo-h10-all` 5.1.1, `apt policy` checked 29.10.2026.

### 3.4 Verification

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
```

Harmless message: `Cannot create log file hailort.log` means the current directory is not writable. Run the command from your home directory, or set `HAILORT_LOGGER_PATH`.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, 11.10.2026.

### 3.5 Remote access

All procedures in this guide are carried out from a client computer over SSH. Tailscale provides the network path, and SSH provides the terminal.

| Method | Purpose | Use in this guide |
|---|---|---|
| Tailscale | Encrypted private network (WireGuard mesh VPN) between Pi and clients | Required |
| SSH | Terminal access; all commands are run this way | Required |
| VS Code Remote-SSH | Read and edit scripts on the Pi from the laptop | Recommended |
| Browser stream (own script) | Live camera video with detections | See [object-detection](object-detection/README.md) |
| VNC (WayVNC server, TigerVNC Viewer) | Graphical desktop of the Pi | Optional, not for live video |
| Raspberry Pi Connect | Browser shell and screen sharing via relay | Not used (screen sharing needs Wayland; free account for one person only) |

> **Recommendation:** use SSH over Tailscale. Tailscale makes every service on the Pi reachable from any network, for example Open WebUI on port 8080, hailo-ollama on port 8000 and Netdata on port 19999.

#### Tailscale

Install Tailscale on the Pi ([Linux](https://tailscale.com/docs/install/linux)) and on the clients ([macOS](https://tailscale.com/docs/install/mac), [Windows](https://tailscale.com/docs/install/windows)). Sign all devices in to the same tailnet. Differences from the official instructions:

- **Key expiry:** disable it for the Pi in the admin console. Otherwise the headless Pi drops out of the tailnet after 180 days.
- **Host name:** with MagicDNS the Pi is reachable as `wiproraspai`. This name is used instead of an IP address throughout this guide.
- **Further users:** invite them to the tailnet, or share only the Pi (machine sharing). The free plan limits the number of users ([pricing](https://tailscale.com/pricing)).

**TODO:** name the account that owns the tailnet, confirm key expiry is disabled, decide how the supervisor gets access.

#### SSH

Enable SSH as described in the [official documentation](https://www.raspberrypi.com/documentation/computers/remote-access.html) ("Access a remote terminal with SSH"). Connect with the Tailscale name instead of the local IP address:

```bash
ssh wiprouser@wiproraspai
ssh-copy-id wiprouser@wiproraspai      # once per client, enables key-based login
```

#### VS Code Remote-SSH

Use this to read and edit code on the Pi without a monitor or VNC.

1. Install the extension **Remote - SSH** (Microsoft).
2. `Cmd+Shift+P` → *Remote-SSH: Connect to Host…* → `wiprouser@wiproraspai`.
3. Choose `~/.ssh/config` as the configuration file and *Linux* as the platform.
4. *File → Open Folder* → for example `/home/wiprouser/Documents/Capabilities/Object_Detection`.

On the first connection, VS Code installs its server in `~/.vscode-server` on the Pi.

#### VNC with TigerVNC (optional)

Skip this if you work in the terminal only. Install TigerVNC Viewer on the client; the Pi uses the preinstalled WayVNC server. Follow the [official documentation](https://www.raspberrypi.com/documentation/computers/remote-access.html) ("Screen share with VNC") and enter `wiproraspai` as the server.

> VNC is not suitable for live camera video: preview windows from rpicam-apps and the Picamera2 examples stutter heavily, and TigerVNC froze once. Use the browser stream from [object-detection](object-detection/README.md) instead.

**TODO:** confirm the image is the desktop variant and check headless VNC without a monitor attached.

**Tested with:** Raspberry Pi OS trixie, Tailscale **TODO** version, TigerVNC Viewer **TODO** version, macOS **TODO**, **TODO** date.

### 3.6 Monitoring dashboard (Netdata)

We run the Netdata Agent standalone without Netdata Cloud ([Single agents without Cloud](https://learn.netdata.cloud/docs/netdata-agent#single-agents-without-cloud)). Install it as described in [Install Netdata on Linux](https://learn.netdata.cloud/docs/netdata-agent/installation/linux), **without a claim token**.

- **Access:** `http://wiproraspai:19999` over Tailscale. When asked to sign in, continue anonymously.
- **Optional restriction to the tailnet:** in `netdata.conf`, section `[web]`, set `allow connections from = localhost 100.*` ([Securing Netdata Agents](https://learn.netdata.cloud/docs/netdata-agent/configuration/securing-agents)).
- **Production extension:** the same agent can later be connected to Netdata Cloud without reinstalling ([Connect Agent to Cloud](https://learn.netdata.cloud/docs/netdata-cloud/connect-agent)). This adds access without VPN, multiple devices and alerts. The free plan allows 5 nodes.

Metrics for the capability measurements:

- CPU (total and per core), memory, disk and network I/O, and per-application usage are collected out of the box.
- **SoC temperature:** **TODO** check whether sensor `cpu_thermal` is shown; otherwise use `vcgencmd measure_temp`.
- **Accelerator load:** Netdata has no Hailo collector. **TODO** define the measurement method, for example HailoRT CLI tools.

**Tested with:** Netdata **TODO** version (`netdata -v`), **TODO** date.

### 3.7 Persistent system log (deviation from the default)

Raspberry Pi OS keeps the systemd journal in RAM only (`/usr/lib/systemd/journald.conf.d/40-rpi-volatile-storage.conf` → `Storage=volatile`), so all messages are lost after a crash. Because the Pi hung twice during camera tests, we store the journal on the SD card, limited to 200 MB:

```bash
sudo mkdir -p /etc/systemd/journald.conf.d
sudo cp setup/journald/50-wipro-persistent.conf /etc/systemd/journald.conf.d/
sudo systemctl restart systemd-journald
```

Config file: [`setup/journald/50-wipro-persistent.conf`](setup/journald/50-wipro-persistent.conf). The higher number overrides the Raspberry Pi file, which stays untouched.

- Verify: `logger "WIPRO test"`, then `journalctl -n 5`. The entry should appear in `/var/log/journal/<id>/`.
- Read the kernel log of the previous boot after a crash: `journalctl -b -1 -k`.
- Undo: `sudo rm /etc/systemd/journald.conf.d/50-wipro-persistent.conf && sudo systemctl restart systemd-journald`.

**Tested with:** kernel 6.18.50+rpt-rpi-2712, 12.10.2026.

---

## 4. Working method per capability

Every capability is worked through along the same two paths: first the models officially supported on the AI HAT+ 2, then a model that is not supported out of the box and that we compile ourselves. Official material comes first; own code only where needed and justified.

Every capability README uses this structure:

| Chapter | Content |
|---|---|
| **0 Description and overview** | Use case, what the capability does, status |
| **1 Officially supported models (AI HAT+ 2)** | |
| 1.1 Research | What Raspberry Pi and Hailo offer for this capability |
| 1.2 Supported models | Table of the available pre-compiled models (`.hef`) |
| 1.3 Setup example with one model | Link to the official tutorial; only deviations from the official documentation are described here |
| **2 Integration of unsupported models** | Lives in its own subfolder `build_hef_fromExternalModel/` of the capability (with chapters 2.1–2.4 in its README). The capability README only links to it |
| 2.1 Research | Candidate models and whether they can be compiled for the Hailo-10H |
| 2.2 Our chosen model | Which model and why (one sentence) |
| 2.3 Compile to `.hef` | Steps with the Dataflow Compiler; DFC setup see [setup_dataflow_compiler_external_models](setup_dataflow_compiler_external_models/README.md) |
| 2.4 Integration of the compiled `.hef` | Running the own model on the Raspberry Pi |
| **3 Measurements** | |
| 3.1 Method and test setup | What is measured, how, with which script |
| 3.2 Results | Supported vs. own compiled model |
| **4 Troubleshooting for chapters 1 and 2** | Detailed explanation of every problem from chapters 1 and 2. In chapters 1 and 2 only a short description, the fix and a reference to the entry number here |
| **5 Implementation effort, limits and conclusion** | Effort, known limits, verdict |
| **6 References** | Official documentation, repositories, forum threads |

## 5. Recommendations and limitations

### 5.1 Model overview

One row per tested model. Figures stay in the capability README.

| Model | Capability | Source | Status | Details |
|---|---|---|---|---|
| deepseek_r1_distill_qwen:1.5b | Conversational AI | Hailo Gen-AI Model Zoo 5.1.1 | Runs out of the box | [conversational-ai](conversational-ai/README.md) |
| llama3.2:3b, qwen2.5-coder:1.5b, qwen2.5-instruct:1.5b, qwen2:1.5b | Conversational AI | Hailo Gen-AI Model Zoo 5.1.1 | In catalogue, **TODO** test | [conversational-ai](conversational-ai/README.md) |
| yolov8m_h10 | Object detection | `hailo-models` (apt) | Runs out of the box | [object-detection](object-detection/README.md) |
| yolov11m_h10 | Object detection | `hailo-models` (apt) | Runs out of the box (no demo uses it) | [object-detection](object-detection/README.md) |
| resnet_v1_50_h10 | Image classification | `hailo-models` (apt) | Runs out of the box | [object-detection](object-detection/README.md) |
| yolov8s_pose_h10 | Pose estimation | `hailo-models` (apt) | Runs via Picamera2 example | [object-detection](object-detection/README.md) |
| yolov8m_pose_h10 | Pose estimation | `hailo-models` (apt) | rpicam demo runs, but shows no skeletons (A8) | [object-detection](object-detection/README.md) |
| yolov5n_seg_h10 | Segmentation | `hailo-models` (apt) | Runs, needs a desktop window (A5) | [object-detection](object-detection/README.md) |

### 5.2 Known limitations

- Only pre-compiled `.hef` models run on the Hailo-10H. Compiling your own model requires the Hailo Dataflow Compiler on a separate x86 host, and the compiler version must match HailoRT 5.1.x.
- Ready-to-use LLMs are limited to about 1–3 B parameters.
- One process at a time: the camera can only be opened by one process (`Device or resource busy`). Loading a model while another inference is running on the same Hailo device caused a hang in our tests.
- **TODO:** accelerator sharing between LLM and vision at the same time, thermal behaviour under long load.

## 6. Troubleshooting

Add an entry as soon as a problem is solved. Use the symptom as the title. Entries are numbered consecutively per area:

| Prefix | Area | Where |
|---|---|---|
| `T-S-xx` | Setup and platform | this section |
| `T-OD-xx` | Object detection | [object-detection, chapter 4](object-detection/README.md#4-troubleshooting-for-chapters-1-and-2) |
| `T-STT-xx` | Speech-to-text | [speech-to-text](speech-to-text/README.md) (none yet) |
| `T-CA-xx` | Conversational AI | [conversational-ai, chapter 4](conversational-ai/README.md#4-troubleshooting-for-chapters-1-and-2) |

Capability-specific problems are documented in chapter 4 of the capability README, general ones here.

| ID | Issue | Where |
|---|---|---|
| T-S-01 | Hailo driver installation fails because of missing kernel headers | [below](#t-s-01-hailo-driver-installation-fails-because-of-missing-kernel-headers) |

**Template**

```markdown
### T-<area>-xx <symptom>
**Symptom:** exact error message or behaviour, incl. the triggering command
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

**Tested with:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, **TODO** date.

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
| [`setup/journald/50-wipro-persistent.conf`](setup/journald/50-wipro-persistent.conf) | Persistent system journal (section 3.7) |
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
- hailo-apps. https://github.com/hailo-ai/hailo-apps
- Hailo Model Zoo. https://github.com/hailo-ai/hailo_model_zoo
- Hailo Model Zoo GenAI. https://github.com/hailo-ai/hailo_model_zoo_genai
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
