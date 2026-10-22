# Setup: Hailo Dataflow Compiler für externe Modelle (Hailo-10H)

Diese Anleitung beschreibt, wie wir den **Hailo Dataflow Compiler (DFC)** eingerichtet haben, um **eigene Modelle, die nicht im Hailo Model Zoo enthalten sind**, für den Hailo-10H auf dem Raspberry Pi zu kompilieren. Dokumentiert sind alle Schritte, auch die Fehler, die unterwegs aufgetreten sind, und wie wir sie behoben haben.

---

## Inhaltsverzeichnis

1. [Überblick: Was macht was?](#1-überblick-was-macht-was)
2. [Entscheidungen und Begründung](#2-entscheidungen-und-begründung)
3. [Unser Setup (Versionen)](#3-unser-setup-versionen)
4. [Offizielle Dokumentation und Downloads](#4-offizielle-dokumentation-und-downloads)
5. [Schritt-für-Schritt-Anleitung](#5-schritt-für-schritt-anleitung)
6. [Finales Dockerfile](#6-finales-dockerfile)
7. [Probleme und Lösungen](#7-probleme-und-lösungen)
8. [Unterschiede je nach Host-System](#8-unterschiede-je-nach-host-system)
9. [Täglicher Gebrauch](#9-täglicher-gebrauch)
10. [Nächste Schritte: Modell kompilieren](#10-nächste-schritte-modell-kompilieren)

---

## 1. Überblick: Was macht was?

| Komponente | Aufgabe | Wo läuft sie? |
|---|---|---|
| **Dataflow Compiler (DFC)** | Wandelt ein fertiges Modell (ONNX/TFLite) in eine `.hef`-Datei für den Hailo-Chip um: **Parse → Optimize (Quantisierung) → Compile** | x86_64-PC (bei uns im Docker-Container) |
| **HailoRT** | Laufzeitumgebung, die `.hef`-Dateien auf dem Chip ausführt | Raspberry Pi mit Hailo-10H |
| **Hailo Model Zoo** | Vortrainierte Modelle mit bereits fertigen `.hef`-Dateien | – (Download) |
| **Hailo AI Software Suite** | Bündel aus DFC, HailoRT, Model Zoo und Beispiel-Apps in aufeinander abgestimmten Versionen | x86_64-PC |

**Workflow:**

```
Eigenes Modell (ONNX/TFLite)
        │
        ▼   [PC, Docker-Container mit DFC]
  hailo parser   → .har
  hailo optimize → .har (quantisiert, mit Kalibrierungsdaten)
  hailo compiler → .hef
        │
        ▼   [Raspberry Pi mit Hailo-10H]
  HailoRT führt die .hef aus
```

> **Wichtig:** Für Modelle aus dem Hailo Model Zoo braucht man den DFC **nicht**. Dort gibt es fertige `.hef`-Dateien. Den DFC brauchen wir nur, weil wir **eigene Modelle** verwenden wollen.

---

## 2. Entscheidungen und Begründung

### Warum Docker?

- Hailo unterstützt offiziell nur **Ubuntu** (der DFC User Guide beschreibt Ubuntu + venv + `pip install` des Wheels).
- Unser Rechner läuft mit **Garuda Linux** (Arch-basiert). Das wird nicht offiziell unterstützt.
- Garuda bringt eine neuere Python-Version mit, und die Abhängigkeiten heissen unter Arch teilweise anders.
- **Lösung:** Ein Docker-Container mit Ubuntu 24.04. Darin bilden wir **genau das im User Guide beschriebene Ubuntu-Setup** nach. Der Container hat sein eigenes Python, das Host-Python spielt keine Rolle.

> Hinweis: Die Anleitung zum eigenen Docker-Image stammt **nicht** von Hailo. Hailo bietet ein offizielles Docker-Image nur als Teil der *AI Software Suite* an, und die gibt es **nur für Hailo-8**. Unser Dockerfile setzt die Installationsanleitung aus dem DFC User Guide in einem Container um.

### Warum nicht die Hailo AI Software Suite?

- Die Variante **"Hailo AI Software Suite – Docker"** gibt es nur für **Hailo-8** (DFC 3.x / HailoRT 4.x).
- Wir haben einen **Hailo-10H** (HailoRT 5.x) und brauchen deshalb den **DFC 5.x**.
- Die "normale" Suite ist ein Installer für Ubuntu und auf Garuda problematisch.
- **Deshalb:** Nur das **DFC-Wheel** (`.whl`) herunterladen und selbst in ein Ubuntu-Image installieren.

### Warum muss das Wheel manuell heruntergeladen werden?

Der DFC ist **nicht auf PyPI** verfügbar, sondern nur über die Hailo Developer Zone (Login nötig, lizenziert). `pip` kann ihn deshalb nicht automatisch laden. Die **Abhängigkeiten** des Wheels (TensorFlow, ONNX, onnxsim usw.) lädt `pip` dagegen automatisch von PyPI.

> Die `.whl`-Datei **nicht in ein öffentliches Git-Repo** einchecken, weil sie unter der Hailo-Lizenz steht.

---

## 3. Unser Setup (Versionen)

### Host-System

| Komponente | Wert |
|---|---|
| OS | Garuda Linux (Arch-basiert), Kernel `6.19.11-zen1-1-zen` |
| CPU | Intel Core i7-4790 @ 3.60 GHz, 8 Threads, x86_64 |
| RAM | 31 GB |
| GPU | NVIDIA GeForce GTX 1070 (Pascal, 8 GB VRAM) |
| NVIDIA-Treiber | 580.142 |
| Docker | aus den Arch-Repos (`pacman`) |
| NVIDIA Container Toolkit | aus den Arch-Repos (`pacman`) |

### Im Container

| Komponente | Version |
|---|---|
| Basisimage | `nvidia/cuda:12.5.1-devel-ubuntu24.04` |
| Ubuntu | 24.04 |
| Python | 3.12 (Standard in Ubuntu 24.04) |
| CUDA | 12.5.1 |
| cuDNN | 9.10.2.21 |
| Hailo DFC | 5.1.0 (`py312`-Wheel) |

### Zielsystem

| Komponente | Version |
|---|---|
| Raspberry Pi mit Hailo-10H | – |
| HailoRT | 5.1.1 |

> **Versionen abgleichen:** Die DFC-Version muss zur HailoRT-Version auf dem Pi passen (Hailo-10H → DFC 5.x, Hailo-8/8L → DFC 3.x). DFC 5.1.0 und HailoRT 5.1.1 gehören zur selben Linie 5.1. Die genaue Kompatibilität steht in den Release Notes. HailoRT-Version auf dem Pi prüfen mit:
> ```bash
> hailortcli --version
> ```

### GPU-Anforderungen laut DFC 5.1.0 User Guide

- NVIDIA Pascal/Turing/Ampere-Architektur (z. B. Titan X Pascal, GTX 1080 Ti, RTX 2080 Ti, RTX A4000) → **GTX 1070 (Pascal) ist unterstützt**
- GPU-Treiber 555+ → **580.142 ✔**
- CUDA 12.5.1
- cuDNN 9.10

> **Achtung Pascal:** Laut NVIDIA ist die Treiberreihe **580** die letzte, die Pascal-Karten unterstützt. Bei Systemupdates darauf achten, dass der Treiber **nicht** auf eine neuere Reihe aktualisiert wird (unter Arch z. B. auf das Paket `nvidia-580xx-dkms` aus dem AUR wechseln), sonst funktioniert die GTX 1070 danach nicht mehr.

---

## 4. Offizielle Dokumentation und Downloads

| Ressource | Link |
|---|---|
| Hailo Developer Zone (Login, kostenlos) | https://hailo.ai/developer-zone/ |
| Dokumentation (DFC User Guide, HailoRT User Guide usw.) | https://hailo.ai/developer-zone/documentation/ |
| Software-Downloads (DFC-Wheel) | https://hailo.ai/developer-zone/software-downloads/ |
| Hailo Model Zoo (GitHub) | https://github.com/hailo-ai/hailo_model_zoo |
| Hailo Community Forum | https://community.hailo.ai/ |
| NVIDIA Container Toolkit – Installationsanleitung | https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html |
| NVIDIA CUDA Docker-Images | https://hub.docker.com/r/nvidia/cuda |

**Relevante Teile im DFC User Guide** (in der Developer Zone unter *Documentation* → *Dataflow Compiler*, **passende Version wählen, bei uns 5.1.0**):

- *System Requirements*: unterstützte OS-, Python-, GPU-, CUDA- und cuDNN-Versionen
- *Installation*: Ubuntu + venv + `pip install` des Wheels (das bilden wir im Dockerfile nach)
- Kapitel zu *Parsing*, *Model Optimization* und *Compilation*: für die nächsten Schritte

> Die Download-Links zu den PDF-Guides in der Developer Zone sind signiert und laufen ab. Deshalb hier nur der Weg über die Developer Zone und keine Direktlinks.
>
> **Darauf achten, den Guide zur installierten Version zu verwenden.** Wir haben zuerst versehentlich den Guide zu DFC 5.4.0 angeschaut, installiert ist aber 5.1.0. Die Anforderungen können sich zwischen Versionen unterscheiden.

### Relevante Forenbeiträge (GPU-Erkennung)

- https://community.hailo.ai/t/info-no-gpu-chosen-and-no-suitable-gpu-found-falling-back-to-cpu/16809
- https://community.hailo.ai/t/no-gpu-found-dataflow-compiler-v3-32-0/16989
- https://community.hailo.ai/t/problem-wigh-gpu-on-hailo-warning-reducing-optimization-level-to-0-the-accuracy-won-t-be-optimized-and-compression-won-t-be-used-because-there-s-no-available-gpu/18264

---

## 5. Schritt-für-Schritt-Anleitung

Die Befehle sind für **Garuda/Arch**. Für Ubuntu als Host siehe [Kapitel 8](#8-unterschiede-je-nach-host-system). Alles **innerhalb des Containers** ist auf jedem Host identisch.

### Schritt 0: GPU prüfen

```bash
lspci | grep -iE 'vga|3d'   # Welche Grafikkarte?
nvidia-smi                  # Läuft der NVIDIA-Treiber? Welche Version?
```

Erwartet: Eine NVIDIA-Karte wird angezeigt, und `nvidia-smi` zeigt eine Treiberversion ≥ 555.

### Schritt 1: Docker installieren

```bash
sudo pacman -S docker
sudo systemctl enable --now docker
sudo usermod -aG docker $USER
```

Danach **ab- und wieder anmelden**, damit `docker` ohne `sudo` läuft. Test:

```bash
docker run --rm hello-world
```

### Schritt 2: NVIDIA Container Toolkit installieren

Damit kann Docker die GPU an Container durchreichen.

```bash
garuda-update                 # oder: sudo pacman -Syu  (siehe Problem 7.1)
sudo pacman -S nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

Test, ob ein Container die GPU sieht:

```bash
docker run --rm --gpus all ubuntu nvidia-smi
```

Erwartet: Dieselbe Tabelle wie bei `nvidia-smi` auf dem Host.

### Schritt 3: DFC-Wheel herunterladen

1. Unter https://hailo.ai/developer-zone/software-downloads/ anmelden.
2. Produkt **Hailo-10H** wählen.
3. **"Hailo Dataflow Compiler – Python package (whl)"** herunterladen:
   - Version passend zu HailoRT auf dem Pi (bei uns **5.1.0** für HailoRT 5.1.1)
   - Architektur **x86_64** (x64 und x86_64 sind dasselbe)
   - Python-Version im Dateinamen beachten (bei uns **py3.12**). Daran richtet sich die Ubuntu-Version im Basisimage (Ubuntu 24.04 hat Python 3.12).

### Schritt 4: Projektordner anlegen

```bash
mkdir -p ~/hailo/work && cd ~/hailo
mv ~/Downloads/hailo_dataflow_compiler-5.1.0-*.whl .
```

Struktur:

```
~/hailo/
├── Dockerfile
├── hailo_dataflow_compiler-5.1.0-...-linux_x86_64.whl
└── work/          ← wird in den Container unter /work eingebunden
                     (Modelle, Kalibrierungsdaten, .har/.hef)
```

### Schritt 5: Dockerfile anlegen

Datei `~/hailo/Dockerfile` mit dem Inhalt aus [Kapitel 6](#6-finales-dockerfile) erstellen.

### Schritt 6: Image bauen

```bash
cd ~/hailo
docker build -t hailo-dfc:5.1.0 .
```

- Der erste Build dauert lange (ca. 10 bis 20 Minuten), weil `onnxsim` für Python 3.12 aus dem Quellcode kompiliert wird.
- Am Ende muss `Successfully tagged hailo-dfc:5.1.0` erscheinen. **Erst dann** den Container starten. Sonst startet man ein altes Image (siehe Problem 7.6).
- Docker speichert jeden Schritt als Layer. Spätere Änderungen **weiter unten** im Dockerfile bauen nur ab dieser Stelle neu.

**Was der Build macht:**

1. Basisimage `nvidia/cuda:12.5.1-devel-ubuntu24.04` laden (Ubuntu + CUDA 12.5.1 + `nvcc`)
2. Systempakete per `apt-get` installieren: Python 3.12, graphviz, Build-Tools, cuDNN 9.10
3. venv unter `/opt/hailo` anlegen
4. DFC-Wheel samt Abhängigkeiten installieren (dabei wird `onnxsim` kompiliert) und das Wheel danach löschen
5. Fehlende Python-Pakete nachinstallieren (`setuptools<81`, `typeguard<3`)
6. Umgebungsvariable `CUDA_VISIBLE_DEVICES=0` setzen (GPU-Fix)

### Schritt 7: Container starten

```bash
docker run -it --rm --gpus all -v ~/hailo/work:/work hailo-dfc:5.1.0
```

| Option | Bedeutung |
|---|---|
| `-it` | Interaktive Shell im Container |
| `--rm` | Der Container wird beim Beenden gelöscht. Das Image bleibt, ebenso alles in `~/hailo/work`. |
| `--gpus all` | Der Container darf die GPU nutzen. |
| `-v ~/hailo/work:/work` | Der Host-Ordner ist im Container unter `/work` verfügbar. |

> Alles, was **nicht** in `/work` liegt, ist nach dem Beenden weg (wegen `--rm`). Modelle und Ergebnisse deshalb immer in `/work` ablegen.

Beim Start erscheint das NVIDIA-Banner mit `CUDA Version 12.5.1`. Daran erkennt man, dass das richtige Image läuft.

### Schritt 8: Installation prüfen (im Container)

```bash
nvcc --version
# erwartet: Cuda compilation tools, release 12.5, V12.5.82

nvidia-smi
# erwartet: GTX 1070 wird angezeigt

pip show hailo-dataflow-compiler | grep Version
# erwartet: Version: 5.1.0

hailo -h
# erwartet: Hilfe mit parser, optimize, compiler, ...
# und KEINE Meldung "No GPU chosen and no suitable GPU found"

python -c "import hailo_model_optimization, tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
# erwartet: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

Die letzte Prüfung importiert `hailo_model_optimization`. Dabei führt der DFC eine Test-Faltung (Conv2D) aus, die cuDNN lädt. Läuft das ohne Fehler, passen CUDA und cuDNN zusammen.

Normal und **kein Fehler** im Output von `hailo -h`:

- `HailoRT Version: Not Installed`: HailoRT läuft auf dem Pi, nicht auf dem PC.
- `PCIe: No Hailo PCIe device was found`: Der Chip steckt im Pi, nicht im PC.
- `UserWarning: pkg_resources is deprecated`: Nur eine Warnung (siehe Problem 7.3).
- TensorFlow-Meldungen wie `Unable to register cuDNN/cuFFT/cuBLAS factory`: harmlos.

---

## 6. Finales Dockerfile

```dockerfile
# Ubuntu 24.04 (Python 3.12) mit CUDA 12.5.1 inkl. nvcc,
# entspricht den GPU-Anforderungen des DFC 5.1.0 User Guide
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

# venv, weil Ubuntu 24.04 kein globales pip install erlaubt (PEP 668)
RUN python3 -m venv /opt/hailo
ENV PATH=/opt/hailo/bin:$PATH

# Hailo DFC installieren (Wheel muss neben dem Dockerfile liegen)
COPY hailo_dataflow_compiler-*.whl /tmp/
RUN pip install --upgrade pip \
    && pip install /tmp/hailo_dataflow_compiler-*.whl \
    && rm /tmp/*.whl

# Fehlende/inkompatible Abhängigkeiten des DFC-Wheels
RUN pip install "setuptools<81" "typeguard<3"

# GPU fest vorgeben, weil die automatische GPU-Auswahl des DFC fehlschlägt
ENV CUDA_VISIBLE_DEVICES=0

WORKDIR /work
CMD ["bash"]
```

**Erklärung pro Teil:**

| Teil | Zweck | Quelle |
|---|---|---|
| `nvidia/cuda:12.5.1-devel-ubuntu24.04` | Ubuntu 24.04 mit CUDA 12.5.1. Die `devel`-Variante enthält `nvcc`. | DFC User Guide (CUDA 12.5.1) |
| `python3 python3-venv python3-dev python3-pip` | Python 3.12 mit venv und Headern | DFC User Guide |
| `graphviz libgraphviz-dev` | Für die Modell-Visualisierung | DFC User Guide |
| `build-essential cmake ninja-build git` | Zum Kompilieren von `onnxsim` (kein fertiges Wheel für Python 3.12) | Problem 7.2 |
| `libcudnn9-*=9.10.2.21-1` | cuDNN 9.10, inklusive Headers mit fixierter Version | DFC User Guide, Problem 7.5 |
| `python3 -m venv /opt/hailo` | Virtuelles Environment | DFC User Guide |
| `pip install …whl` | DFC samt Abhängigkeiten | DFC User Guide |
| `setuptools<81` | Stellt `pkg_resources` bereit | Problem 7.3 |
| `typeguard<3` | Fehlende Abhängigkeit des DFC | Problem 7.4 |
| `CUDA_VISIBLE_DEVICES=0` | Umgeht die fehlschlagende GPU-Auswahl | Problem 7.7 |

---

## 7. Probleme und Lösungen

### 7.1 `pacman -S nvidia-container-toolkit` → "failed to download"

**Ursache:** Die lokale Paketliste bzw. die Mirrors waren veraltet.

**Lösung:** Zuerst das System aktualisieren, dann installieren:

```bash
garuda-update          # oder: sudo pacman -Syu
sudo pacman -S nvidia-container-toolkit
```

> Die Befehle aus der Hailo-Doku (`curl … | gpg …`, `apt-get install nvidia-container-toolkit`) sind **nur für Ubuntu/Debian** und funktionieren auf Arch/Garuda nicht. Von dort übernommen werden nur `nvidia-ctk runtime configure --runtime=docker` und `systemctl restart docker`.
>
> Beim Update prüfen, ob der NVIDIA-Treiber auf eine Reihe über 580 aktualisiert wird (Pascal-Support, siehe Kapitel 3).

### 7.2 Image-Build: `Could not find "cmake" executable!` beim Paket `onnxsim`

```
AssertionError: Could not find "cmake" executable!
ERROR: Failed to build 'onnxsim' when getting requirements to build wheel
```

**Ursache:** Für die DFC-Abhängigkeit `onnxsim` gibt es kein fertiges Wheel für Python 3.12. `pip` baut sie deshalb aus dem Quellcode, und dafür fehlt `cmake` im Image.

**Lösung:** Build-Tools in die `apt-get`-Zeile aufnehmen:

```dockerfile
cmake ninja-build git
```

> Die Python-Version auf dem Host spielt dabei **keine Rolle**. Der Build läuft vollständig im Container.

### 7.3 `hailo -h` → `ModuleNotFoundError: No module named 'pkg_resources'`

**Ursache:** `pkg_resources` gehört zu `setuptools`. Ein venv unter Python 3.12 enthält `setuptools` nicht mehr automatisch, und neuere setuptools-Versionen (ab 81) entfernen `pkg_resources`.

**Lösung:**

```dockerfile
RUN pip install "setuptools<81"
```

Danach erscheint nur noch eine harmlose `UserWarning: pkg_resources is deprecated`.

### 7.4 `hailo -h` → `ModuleNotFoundError: No module named 'typeguard'`

**Ursache:** Das DFC-Wheel deklariert diese Abhängigkeit nicht vollständig.

**Lösung:**

```dockerfile
RUN pip install "typeguard<3"
```

(`<3`, weil der DFC das ältere `@typechecked`-Verhalten erwartet. Falls es damit Probleme gibt, `typeguard` ohne Versionsbeschränkung versuchen.)

**Vorgehen beim Finden fehlender Pakete:** Statt für jedes Paket neu zu bauen, im laufenden Container testen:

```bash
pip check                 # zeigt fehlende/inkompatible Abhängigkeiten
pip install <paket>       # fehlendes Paket nachinstallieren
hailo -h                  # wiederholen, bis es durchläuft
```

Danach alle gefundenen Pakete ins Dockerfile übernehmen und neu bauen. Wichtig: Neue Pakete in einer **eigenen `RUN`-Zeile unterhalb** der Wheel-Installation ergänzen, damit Docker den Cache nutzt und `onnxsim` nicht neu kompiliert werden muss.

### 7.5 Image-Build: cuDNN `unmet dependencies` / `held broken packages`

```
libcudnn9-dev-cuda-12 : Depends: libcudnn9-headers-cuda-12 (= 9.10.2.21-1)
                        but it is not going to be installed
E: Unable to correct problems, you have held broken packages.
```

**Ursache:** `libcudnn9-dev-cuda-12` verlangt die Headers in **exakt derselben Version**. Apt wählt für die Headers aber automatisch die neueste Version.

**Lösung:** Die Headers ebenfalls explizit mit Version angeben:

```dockerfile
libcudnn9-cuda-12=9.10.2.21-1 \
libcudnn9-headers-cuda-12=9.10.2.21-1 \
libcudnn9-dev-cuda-12=9.10.2.21-1 \
```

Verfügbare Versionen anzeigen (im Container):

```bash
apt-cache madison libcudnn9-cuda-12
```

### 7.6 Nach fehlgeschlagenem Build läuft der Container mit dem alten Image

**Symptom:** Nach dem Start erscheint `CUDA Version 12.6.3` statt 12.5.1, und `nvcc` fehlt.

**Ursache:** Der `docker build` war fehlgeschlagen. Das Tag `hailo-dfc:5.1.0` zeigte deshalb noch auf das alte Image.

**Lösung:** Vor dem Start prüfen, dass der Build mit `Successfully tagged hailo-dfc:5.1.0` endet. Das NVIDIA-Banner beim Containerstart zeigt die CUDA-Version des Images.

### 7.7 DFC findet die GPU nicht: "No GPU chosen and no suitable GPU found, falling back to CPU."

**Symptom:** TensorFlow erkennt die GPU (`GPU:0`), `nvidia-smi` funktioniert im Container, die GPU erfüllt die Anforderungen. Trotzdem meldet der DFC:

```
[info] No GPU chosen and no suitable GPU found, falling back to CPU.
```

**Warum das wichtig ist:** Ohne erkannte GPU setzt der DFC die Optimierungsstufe auf 0. Die Quantisierung wird dann nicht auf Genauigkeit optimiert, und es wird keine Kompression verwendet. Kompilieren funktioniert, aber das Modell wird ungenauer.

**Erster Versuch: CUDA- und cuDNN-Versionen anpassen.** Unser erstes Image nutzte `nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04` (CUDA 12.6, cuDNN 9, kein `nvcc`). Gemäss User Guide auf exakt **CUDA 12.5.1 und cuDNN 9.10** umgestellt (`-devel`-Image + cuDNN per apt). Ergebnis: Die Versionen stimmten, die Meldung blieb aber bestehen.

**Analyse im DFC-Code:** Die Meldung stammt aus:

```bash
grep -rln "no suitable GPU" /opt/hailo/lib/python3.12/site-packages
# → hailo_model_optimization/__init__.py
```

Der relevante Code-Ausschnitt:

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

- Die automatische Auswahl (`select_least_used_gpu` aus `acceleras/utils/nvidia_smi_gpu_selector.py`) läuft **nur**, wenn `CUDA_VISIBLE_DEVICES` nicht gesetzt ist.
- Schlägt sie fehl, setzt der DFC `CUDA_VISIBLE_DEVICES=99` (eine nicht existierende GPU), und alles läuft auf der CPU.
- Vermutete Ursache für das Scheitern: Die GTX 1070 betreibt gleichzeitig den Desktop (ca. 1 GB VRAM belegt) und gilt deshalb nicht als "frei genug". Nicht abschliessend geprüft, für den Fix aber nicht relevant.

**Lösung:** `CUDA_VISIBLE_DEVICES` selbst auf die GPU setzen. Dann wird die automatische Auswahl übersprungen:

```dockerfile
ENV CUDA_VISIBLE_DEVICES=0
```

Test ohne Rebuild (im Container):

```bash
CUDA_VISIBLE_DEVICES=0 hailo -h
CUDA_VISIBLE_DEVICES=0 python -c "import hailo_model_optimization, tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
# → [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

> Wer mehrere GPUs hat, setzt den passenden Index (gemäss `nvidia-smi`). Alternativ kann man die Variable beim Start setzen statt im Image: `docker run -e CUDA_VISIBLE_DEVICES=0 …`

### 7.8 Missverständnisse am Anfang (zur Einordnung)

- **"x64 vs. x86":** Das Wheel `…linux_x86_64.whl` passt auf jeden 64-Bit-Intel/AMD-PC. x64, x86_64 und AMD64 bezeichnen dasselbe. Nicht passend wäre es auf ARM (Raspberry Pi, Apple Silicon).
- **Hailo-8 vs. Hailo-10H:** HailoRT 5.x bedeutet Hailo-10H, dafür braucht es DFC 5.x. Pakete für Hailo-8 (DFC 3.x, die Suite als Docker) passen nicht.
- **Host-Python:** Das Python des Hosts ist für den Container irrelevant. Der Container bringt sein eigenes Python mit.

---

## 8. Unterschiede je nach Host-System

**Innerhalb des Containers ist alles identisch**, unabhängig vom Host. Das Dockerfile, der Build und alle Befehle in Kapitel 5 ab Schritt 3 funktionieren gleich. Nur die Einrichtung des Hosts (Docker + NVIDIA Container Toolkit) unterscheidet sich.

| Schritt | Garuda / Arch (unser Setup) | Ubuntu / Debian |
|---|---|---|
| System aktualisieren | `garuda-update` bzw. `sudo pacman -Syu` | `sudo apt update && sudo apt upgrade` |
| Docker installieren | `sudo pacman -S docker` | `sudo apt install docker.io` (oder Docker CE gemäss [Docker-Doku](https://docs.docker.com/engine/install/ubuntu/)) |
| Docker starten | `sudo systemctl enable --now docker` | gleich |
| Benutzer zur Gruppe `docker` | `sudo usermod -aG docker $USER` | gleich |
| NVIDIA Container Toolkit | `sudo pacman -S nvidia-container-toolkit` | NVIDIA-Repo hinzufügen + `sudo apt-get install -y nvidia-container-toolkit` (siehe unten) |
| Docker-Runtime konfigurieren | `sudo nvidia-ctk runtime configure --runtime=docker` + `sudo systemctl restart docker` | gleich |
| NVIDIA-Treiber (Pascal) | Reihe 580 behalten (`nvidia-580xx-dkms`, AUR) | Treiber ≥ 555 und ≤ 580er-Reihe für Pascal, z. B. `nvidia-driver-580` |

**NVIDIA Container Toolkit auf Ubuntu** (aus der Hailo-Doku bzw. der [NVIDIA-Anleitung](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)):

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

**Ohne Docker direkt auf Ubuntu:** Auf einem echten Ubuntu 24.04 kann man auch ohne Docker arbeiten, so wie im User Guide beschrieben (venv + `pip install` des Wheels). Dann müssen CUDA 12.5.1 und cuDNN 9.10 auf dem Host installiert sein. Die Fixes aus 7.3, 7.4 und 7.7 (setuptools, typeguard, `CUDA_VISIBLE_DEVICES`) gelten dort genauso.

**Ohne NVIDIA-GPU:** Den Teil zum Container Toolkit weglassen und den Container ohne `--gpus all` starten. Der DFC funktioniert dann auf der CPU, die Optimierung läuft aber nur mit Stufe 0 (siehe 7.7).

**Windows/WSL2:** Laut Hailo-Forum wird die GPU unter WSL2 vom DFC nicht unterstützt.

---

## 9. Täglicher Gebrauch

```bash
# Container starten
docker run -it --rm --gpus all -v ~/hailo/work:/work hailo-dfc:5.1.0

# Im Container arbeiten (Dateien in /work = ~/hailo/work auf dem Host)
hailo -h

# Container verlassen
exit
```

**Neue DFC-Version einsetzen:**

1. Neues Wheel in `~/hailo/` legen und das alte entfernen.
2. Im User Guide der neuen Version die *System Requirements* prüfen (CUDA/cuDNN/Python) und das Basisimage bzw. die cuDNN-Version im Dockerfile anpassen.
3. Mit neuem Tag bauen, z. B. `docker build -t hailo-dfc:5.x.y .`
4. Prüfen, ob die neue DFC-Version zur HailoRT-Version auf dem Pi passt.

**Images verwalten:**

```bash
docker images                    # vorhandene Images anzeigen
docker image rm hailo-dfc:alt    # altes Image löschen
docker system prune              # ungenutzte Layer/Container aufräumen
```

---

## 10. Nächste Schritte: Modell kompilieren

Die Umgebung ist bereit. Für ein eigenes Modell sieht der Ablauf so aus (Details im DFC User Guide):

1. **Export:** PyTorch-Modelle zuerst nach ONNX exportieren (`torch.onnx.export`).
2. **Parse:** `hailo parser onnx <modell>.onnx …` → `.har`
3. **Optimize:** `hailo optimize <modell>.har --calib-set-path <kalibrierungsdaten> …`
   - Braucht **Kalibrierungsdaten**: typischerweise einige hundert repräsentative Eingabebilder
4. **Compile:** `hailo compiler <modell>_optimized.har …` → `.hef`
5. Die `.hef` auf den Raspberry Pi kopieren und mit HailoRT 5.1.1 ausführen.

Die genauen Optionen (z. B. `--hw-arch` für Hailo-10H, Start- und End-Nodes beim Parsen) dokumentieren wir hier, sobald wir das erste Modell erfolgreich durchgebracht haben.
