# Architecture overview

How the parts of this project fit together: the machines, the software stack on the Raspberry Pi, the data flow of each capability and the path of an external model to a `.hef` file. Setup steps, measurements and troubleshooting are in the READMEs linked from each section.

## Table of Contents

- [1. System context](#1-system-context)
- [2. Software stack on the Raspberry Pi](#2-software-stack-on-the-raspberry-pi)
- [3. Where the models come from](#3-where-the-models-come-from)
- [4. Data flow per capability](#4-data-flow-per-capability)
  - [4.1 Object detection](#41-object-detection)
  - [4.2 Speech-to-text](#42-speech-to-text)
  - [4.3 Conversational AI](#43-conversational-ai)
- [5. Build path for external models](#5-build-path-for-external-models)
- [6. Network and ports](#6-network-and-ports)
- [7. Shared resources and constraints](#7-shared-resources-and-constraints)
- [8. Version pairing](#8-version-pairing)
- [9. References](#9-references)

## 1. System context

Three machines are involved. The Raspberry Pi 5 with the AI HAT+ 2 runs all capabilities. An x86 PC with an NVIDIA GPU compiles external models with the Hailo Dataflow Compiler (DFC). A client computer (laptop) controls the Pi and shows the results in the browser. All connections run over Tailscale.

```mermaid
flowchart LR
    subgraph Client["Client computer (laptop)"]
        SSH["SSH / VS Code Remote-SSH"]
        Browser["Browser"]
    end

    subgraph Pi["Raspberry Pi 5 (wiproraspai)"]
        CPU["Arm CPU: OS, pre- and post-processing, web servers"]
        HAT["AI HAT+ 2: Hailo-10H with own DRAM"]
        Cam["Camera Module 3 (CSI)"]
        Mic["Jabra SPEAK 510 (USB)"]
        Cam --> CPU
        Mic --> CPU
        CPU <-->|"PCIe, HailoRT"| HAT
    end

    subgraph Build["x86 PC with NVIDIA GPU"]
        DFC["Docker image hailo-dfc:5.1.0 (Dataflow Compiler 5.1.0)"]
    end

    SSH -->|"Tailscale"| CPU
    Browser -->|"Tailscale, HTTP"| CPU
    DFC -->|".hef file, scp"| CPU
```

*Figure 1: Machines and connections. The PC is needed only for chapter 2 of each capability (external models).*

| Machine | Role | Details |
|---|---|---|
| Raspberry Pi 5 with AI HAT+ 2 | Runs every capability; the Hailo-10H runs the neural networks, the CPU of the Pi does everything else | [Root README, 1.1](../README.md#11-hardware-components) |
| x86 PC with GPU | Compiles ONNX and TFLite models to `.hef` in a Docker container | [DFC setup](../setup_dataflow_compiler_external_models/README.md) |
| Client computer | SSH terminal, browser for the web interfaces and Netdata | [Root README, 2.5](../README.md#25-remote-access) |

The Hailo-10H has direct access to its own DRAM, which lets it run larger models such as LLMs (DFC User Guide 5.1.0, section 1.4.2). The weights of a loaded model therefore do not have to fit in the RAM of the Pi.

## 2. Software stack on the Raspberry Pi

```mermaid
flowchart TB
    subgraph Apps["Applications"]
        direction LR
        A1["rpicam-apps<br/>(Hailo post-processing stages)"]
        A2["picamera2-examples<br/>and our browser stream"]
        A3["hailo-apps<br/>(GStreamer pipelines, Gen-AI examples)"]
        A4["hailo-ollama<br/>(REST API, port 8000)"]
        A5["Open WebUI<br/>(Docker, port 8080)"]
    end
    subgraph Libs["Libraries"]
        direction LR
        L1["Picamera2<br/>(picamera2.devices.Hailo)"]
        L2["TAPPAS Core 5.1.0<br/>(GStreamer elements, post-processing)"]
        L3["HailoRT 5.1.1: libhailort,<br/>Python API hailo_platform,<br/>GenAI API (LLM, Speech2Text)"]
    end
    subgraph Kernel["Kernel and device"]
        direction LR
        K1["PCIe driver hailo1x_pci<br/>(DKMS module)"]
        K2["Firmware 5.1.1<br/>(loaded by the driver)"]
        K3["Hailo-10H"]
    end
    A1 --> L2
    A2 --> L1
    A3 --> L2
    A3 --> L3
    A4 --> L3
    A5 -->|"HTTP"| A4
    L1 --> L3
    L2 --> L3
    L3 --> K1
    K1 --> K2
    K2 --> K3
```

*Figure 2: Software layers on the Pi. Arrows point from the caller to the component it uses.*

| Layer | Component | Installed by | Version |
|---|---|---|---|
| Kernel and device | `hailo1x_pci`, firmware | `hailo-h10-all` (package `h10-hailort-pcie-driver`) | 5.1.1 |
| Runtime | HailoRT, `hailortcli`, Python package `hailo_platform` | `hailo-h10-all` (`h10-hailort`, `python3-h10-hailort`) | 5.1.1 |
| Runtime | TAPPAS Core | `hailo-h10-all` (`hailo-tappas-core`) | 5.1.0 |
| Applications | rpicam-apps Hailo stages | `hailo-h10-all` (`rpicam-apps-hailo-postprocess`) | 1.13.0-1 |
| Applications | hailo-ollama | `hailo-gen-ai-model-zoo` (`.deb` from Hailo) | 5.1.1 |
| Applications | hailo-apps | `git clone` and `install.sh` | 26.10.0 |
| Applications | Open WebUI | Docker image `ghcr.io/open-webui/open-webui:main` | v0.11.4 |

The PCIe driver is an out-of-tree kernel module. DKMS rebuilds it for every new kernel, which needs the matching kernel headers (HailoRT User Guide 5.1.0, chapter 9). This is why a kernel update can break the stack; see [root README 2.2](../README.md#22-operating-system) and [T-S-01](../README.md#t-s-01-hailo-driver-installation-fails-because-of-missing-kernel-headers).

## 3. Where the models come from

```mermaid
flowchart LR
    M1["hailo-models (apt)<br/>/usr/share/hailo-models/"]
    M2["Hailo Model Zoo v5.1.0<br/>downloaded by hailo-apps<br/>/usr/local/hailo/resources/models/hailo10h/"]
    M3["Hailo Gen-AI Model Zoo 5.1.x<br/>pulled by hailo-ollama or<br/>downloaded by hailo-apps"]
    M4["Compiled by us (DFC 5.1.0)<br/>object-detection/code/models/"]
    OD["Object detection"]
    STT["Speech-to-text"]
    CA["Conversational AI"]
    M1 --> OD
    M2 --> OD
    M2 --> STT
    M3 --> STT
    M3 --> CA
    M4 --> OD
```

*Figure 3: Model sources per capability. The `whisper_h8` HEFs for `speech_recognition` come from the hailo-apps resources (Model Zoo arrow to speech-to-text).*

| Source | Format | Used for | Details |
|---|---|---|---|
| `hailo-models` (Raspberry Pi apt package) | Vision HEFs `*_h10.hef` | Detection, pose, segmentation, classification | [object-detection, 1.2](../object-detection/README.md#12-supported-models) |
| Hailo Model Zoo v5.1.0 | Vision HEFs | YOLOv11 and others via hailo-apps | [object-detection, 1.2](../object-detection/README.md#12-supported-models) |
| Hailo Gen-AI Model Zoo | LLM and Whisper HEFs with tokenizer and settings | hailo-ollama catalog, `Whisper-Base.hef` | [conversational-ai, 1.2](../conversational-ai/README.md#12-supported-models), [speech-to-text, 1.2](../speech-to-text/README.md#12-supported-models) |
| Own compilation | `nanodet.hef` | External model for object detection | [object-detection, chapter 2](../object-detection/build_hef_fromExternalModel/README.md) |

## 4. Data flow per capability

### 4.1 Object detection

```mermaid
flowchart LR
    Cam["Camera Module 3"] --> ISP["ISP of the Pi<br/>main 1280x720<br/>lores 640x640"]
    Vid["Test video (MP4)"] --> Dec["OpenCV decode<br/>and resize"]
    ISP -->|"lores"| Hailo["picamera2.devices.Hailo<br/>to HailoRT"]
    Dec --> Hailo
    Hailo --> NN["Hailo-10H:<br/>network and NMS<br/>(YOLO HEFs)"]
    NN --> Post["CPU post-processing<br/>(pose, segmentation,<br/>NanoDet decoding)"]
    ISP -->|"main"| Draw["OpenCV: draw boxes,<br/>skeletons, masks"]
    Post --> Draw
    Draw --> MJPEG["FastAPI MJPEG stream<br/>(Tailscale IP only)"]
    MJPEG --> Br["Browser"]
```

*Figure 4: Our browser stream. One frame passes through all steps before the next one starts.*

The official paths use the same HEFs: rpicam-apps with JSON files in `/usr/share/rpi-camera-assets/`, `detect.py` and `pose.py` from picamera2-examples, and the GStreamer pipelines of hailo-apps, whose stages run in parallel. Details: [object-detection, 1.3](../object-detection/README.md#13-setup-example-with-one-model) and [3.2](../object-detection/README.md#32-results).

### 4.2 Speech-to-text

```mermaid
flowchart LR
    Mic["Jabra SPEAK 510<br/>plughw:CARD=USB,DEV=0"] -->|"arecord, 16 kHz mono"| Wav["WAV file"]
    Up["Uploaded WAV"] --> Conv["stt_file.py:<br/>16 kHz mono,<br/>float32 in [-1, 1)"]
    Wav --> Conv
    Conv --> S2T["HailoRT Speech2Text<br/>generate_all_segments<br/>(task, language)"]
    S2T --> Dev["Hailo-10H: Whisper-Base<br/>encoder and decoder,<br/>10 s windows"]
    Dev --> Seg["Segments<br/>(start, end, text)"]
    Seg --> Out["Command line<br/>or web UI (port 8020)"]
```

*Figure 5: Whisper-Base through the `Speech2Text` API. HailoRT runs the whole pipeline, including tokenization, on the Hailo device (HailoRT User Guide 5.1.0, section 16.4); the Python side sends audio and receives text.*

`speech_recognition` from hailo-apps takes a different route: it loads separate encoder and decoder HEFs through the `InferModel` API. Details: [speech-to-text, 1.1 and 1.2](../speech-to-text/README.md#11-research).

### 4.3 Conversational AI

```mermaid
flowchart LR
    Br["Browser"] -->|"port 8080"| OWU["Open WebUI<br/>(Docker, host network)"]
    Cli["curl / script"] -->|"port 8000"| HO
    OWU -->|"OLLAMA_BASE_URL<br/>port 8000"| HO["hailo-ollama<br/>(Ollama-compatible REST API)"]
    OWU -.->|"alternative:<br/>port 8001"| Px["hailo_ollama_proxy.py<br/>(strips unsupported fields)"]
    Px -.-> HO
    HO --> RT["HailoRT GenAI<br/>LLM API"]
    RT --> Dev["Hailo-10H:<br/>LLM HEF, KV cache<br/>in device DRAM"]
```

*Figure 6: Chat path. The dashed path is fix B of [T-CA-01](../conversational-ai/README.md#t-ca-01-open-webui-chat-messages-fail-with-a-connection-error); fix A (Builtin Tools disabled) uses the direct path.*

## 5. Build path for external models

```mermaid
flowchart LR
    Src["Float model<br/>ONNX or TFLite"] --> Parse["hailo parser<br/>start and end nodes"]
    Parse --> HAR1[".har (float)"]
    HAR1 --> Opt["hailo optimize<br/>calibration set (.npy),<br/>model script (.alls)"]
    Opt --> HAR2[".har (quantized)"]
    HAR2 --> Comp["hailo compiler<br/>contexts, resources"]
    Comp --> HEF[".hef"]
    HEF -->|"scp"| Pi["Raspberry Pi:<br/>hailortcli parse-hef,<br/>run2, own post-processing"]
```

*Figure 7: DFC flow on the x86 PC (inside `hailo-dfc:5.1.0`). Parsing and compiling run on the CPU; optimization level 2 needs the GPU.*

| Model | Capability | Furthest step reached | Details |
|---|---|---|---|
| NanoDet-Plus-m-1.5x | Object detection | `.hef` runs on the Pi | [object-detection, chapter 2](../object-detection/build_hef_fromExternalModel/README.md) |
| QuartzNet 15x5 German | Speech-to-text | Compiler, 138 of 171 convolutions | [speech-to-text, chapter 2](../speech-to-text/build_hef_fromExternalModel/README.md) |
| DistilGPT2 | Conversational AI | Parser (fails) | [conversational-ai, chapter 2](../conversational-ai/build_hef_fromExternalModel/README.md) |

## 6. Network and ports

All services are reached by the Tailscale host name `wiproraspai`.

| Port | Service | Started by | Note |
|---|---|---|---|
| 22 | SSH | system | All commands of this guide |
| 8000 | hailo-ollama | `hailo-ollama` | Default port of the Gen-AI Model Zoo |
| 8000 | Object detection browser stream | `stream_detection.py` | Same default as hailo-ollama; use `--port` if both run |
| 8001 | `hailo_ollama_proxy.py` | manual | Only for fix B of T-CA-01 |
| 8020 | Speech-to-text web UI | `stt_file.py --serve --port 8020` | |
| 8080 | Open WebUI | Docker | |
| 19999 | Netdata | systemd | Dashboard and API for the measurements |

## 7. Shared resources and constraints

| Resource | Constraint | Consequence | Details |
|---|---|---|---|
| Camera | One process at a time (`Device or resource busy`) | Stop the stream before a benchmark or another camera program | [object-detection, 5](../object-detection/README.md#5-implementation-effort-limits-and-conclusion) |
| Hailo-10H | A loaded LLM in hailo-ollama blocks other processes (`HAILO_OUT_OF_PHYSICAL_DEVICES`) | Run one capability at a time | [conversational-ai, 5](../conversational-ai/README.md#5-implementation-effort-limits-and-conclusion) |
| Port 8000 | hailo-ollama and the browser stream use the same default | Change the port of the stream | [object-detection code README](../object-detection/code/README.md#browser-stream) |
| Kernel | DKMS must rebuild the Hailo driver for every new kernel | No `apt full-upgrade` without a plan | [root README, 2.2](../README.md#22-operating-system) |

## 8. Version pairing

Driver, firmware and HailoRT must have the same version, and a `.hef` must come from a DFC version that matches HailoRT. Hailo releases them in aligned suites; Suite 2025-10 pairs DFC 5.1.0 with HailoRT 5.1.0 (Hailo AI SW Suite User Guide 2025-10, section 4.1, table 2). For Gen-AI models the DFC version must match the HailoRT version used for inference (DFC User Guide 5.1.0, section 6.3).

| Component | Machine | Version in this project |
|---|---|---|
| Dataflow Compiler | x86 PC | 5.1.0 |
| HailoRT, driver, firmware | Raspberry Pi | 5.1.1 |
| TAPPAS Core | Raspberry Pi | 5.1.0 |
| Hailo Model Zoo (vision) | download | v5.1.0 |
| Hailo Gen-AI Model Zoo | Raspberry Pi | 5.1.1 (package), HEFs v5.1.0 for Whisper-Base |

Why we stay on 5.1.1: [root README, 2.3](../README.md#23-hailo-software-installation).

**State of this overview:** kernel 6.18.50+rpt-rpi-2712, HailoRT 5.1.1, DFC 5.1.0, 04.12.2026. Kernel updated to 6.18.65+rpt-rpi-2712 on 06.12.2026 ([root README, 2.2](../README.md#22-operating-system)).

## 9. References

The Hailo user guides are in the [Hailo Developer Zone](https://hailo.ai/developer-zone/documentation/) (sign-in required, select the version).

- Hailo: Dataflow Compiler User Guide, release 5.1.0. Section 1.4.2 (Hailo-10 family, DRAM access), section 6.3 (version of DFC and HailoRT for Gen-AI models).
- Hailo: HailoRT User Guide, release 5.1.0. Chapter 9 (PCIe driver, DKMS), section 16.4 (Speech2Text API).
- Hailo: AI SW Suite User Guide, release 2025-10. Section 1.1 (suite components), section 4.1 (release versions compatibility).
- Hailo: TAPPAS User Guide, release 5.1.0. Section 1.2 (compatibility with HailoRT 5.1.0 for the Hailo-10H).
- Capability READMEs and the root README of this repository, as linked in each section.
