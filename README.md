# CareGuard AI — Elderly Fall Detection System (YOLO-Pose)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics YOLO11-Pose](https://img.shields.io/badge/AI-YOLO11--Pose-00B4D8)](https://docs.ultralytics.com/tasks/pose/)
[![FastAPI](https://img.shields.io/badge/Dashboard-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **ready-to-run, 100% local PC elderly fall detection system** built with **YOLO-Pose (YOLOv8 / YOLO11-Pose)**, kinematic posture & drop-velocity analysis, a modern **Web Dashboard**, a lightweight **CLI OpenCV monitor**, **local PC audio alarms**, and **timestamped incident snapshots & CSV logs**.

> **Zero training required:** Works immediately out of the box using pre-trained COCO-17 pose estimation models (`yolo11n-pose.pt` downloads automatically on first launch). All video processing stays **100% on your local PC** for complete household privacy.

---

## Key Features

- **Out-of-the-Box YOLO-Pose Engine**: Uses Ultralytics `yolo11n-pose.pt` (also supports `yolo11s-pose.pt`, `yolo11m-pose.pt`, and `yolov8n-pose.pt`) with automatic hardware acceleration (`CUDA` GPU, Apple Silicon `MPS`, or `CPU`).
- **Multi-Signal Fall Detection + False-Alarm Filter**:
  - Tracks torso inclination angle (`shoulder → hip` vector relative to vertical).
  - Monitors bounding-box aspect ratio (`width / height`), head-to-hip level, and sudden downward hip velocity.
  - Uses a per-person **temporal confirmation timer** (`NORMAL → POSSIBLE_FALL → FALL_CONFIRMED`) so brief bending, tying shoes, or sitting down does **not** trigger false alarms.
- **Interactive Web Dashboard**:
  - Live annotated video feed from **PC Webcam**, **RTSP IP Camera**, or **Built-in Demo Simulation** (test everything without a camera!).
  - Real-time telemetry (FPS, inference latency, tracked persons, torso angle, confirmation progress).
  - Live sensitivity sliders, incident snapshot gallery with lightbox zoom, CSV log export, and **Video File Upload Analyzer**.
- **Local PC Audio Alarm & Incident Logging**:
  - Cross-platform non-blocking alert siren (macOS `afplay`, Windows `winsound`, Linux `paplay`/`aplay`) plus optional browser sound chime.
  - Automatically captures annotated JPEG snapshots (`data/snapshots/`) and logs every fall to both `data/logs/events.csv` and `data/logs/events.jsonl`.
- **Lightweight Desktop CLI Mode**: Run directly in an OpenCV window or headless terminal without starting the web server.

---

## How It Works

```mermaid
flowchart LR
    A["Video Input\n(Webcam / RTSP / Video File)"] --> B["YOLO-Pose Model\n(17 Body Keypoints)"]
    B --> C["Pose Kinematics\n(Torso Angle, W/H Ratio,\nDrop Velocity)"]
    C --> D["Per-Person State Machine\nNORMAL -> POSSIBLE_FALL -> FALL_CONFIRMED"]
    D --> E["Web Dashboard / OpenCV HUD"]
    D --> F["Local PC Audio Alarm"]
    D --> G["Annotated Snapshot +\nCSV & JSONL Event Log"]
```

---

## System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| **Operating System** | Windows 10/11, macOS 12+, Ubuntu 20.04+ | Any 64-bit Windows, macOS, or Linux PC |
| **Python** | Python 3.10+ | Python 3.10 – 3.12 |
| **CPU / GPU** | Modern 4-core CPU (10–20 FPS with `yolo11n-pose`) | NVIDIA GPU (CUDA) or Apple Silicon M1/M2/M3/M4 (MPS) for 30+ FPS |
| **Camera** | Any USB/built-in webcam or RTSP IP camera | 720p/1080p camera mounted at 1.8m–2.5m wall height |
| **RAM / Disk** | 4 GB RAM · 2 GB free disk | 8 GB RAM · 4 GB free disk |

---

## Installation Guide

### 1. Clone or Download the Repository

```bash
git clone https://github.com/67992023-cmd/elderly-fall-detection-yolo.git
cd elderly-fall-detection-yolo
```

*(Or click **Code → Download ZIP** on GitHub and extract the folder.)*

### 2. Create a Virtual Environment & Install Dependencies

#### Option A: Standard Python `venv` + `pip` (Recommended for most users)

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **NVIDIA GPU users on Windows/Linux:** If `pip` installs the CPU-only build of PyTorch, install the CUDA build from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) so YOLO runs on your GPU automatically.

#### Option B: Fast Setup with `uv`

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### 3. Verify Your Installation & Download YOLO-Pose Weights

```bash
python run.py check
```

This checks your OS, Python, OpenCV, PyTorch device (`CUDA` / `MPS` / `CPU`), generates the local alarm sound, and downloads `yolo11n-pose.pt` (~6 MB) automatically.

---

## Quick Start

### Mode 1: Interactive Web Dashboard (Recommended)

Start the dashboard and open it automatically in your browser:

```bash
python run.py web --open
```

Then open **`http://127.0.0.1:8000`** in any browser on your PC (or `http://<YOUR-PC-IP>:8000` from a phone/tablet on the same local Wi-Fi):

1. Click **Start Webcam (0)** to monitor using your PC webcam immediately.
2. No camera connected? Click **Run Demo Simulation** to watch a full simulated elderly fall cycle (walking → brief bend filtered as false alarm → fall → alarm + snapshot → recovery).
3. Switch to **RTSP Camera** to connect a Wi-Fi/CCTV room camera.
4. Open the **Analyze Video** tab to upload any `.mp4`, `.mov`, or `.avi` clip and download the annotated fall-detection video.

### Mode 2: Desktop OpenCV Window (CLI)

Monitor a webcam directly without the web UI:

```bash
python run.py monitor --source 0
```

Monitor an RTSP IP camera and save an annotated recording:

```bash
python run.py monitor \
  --source "rtsp://admin:password@192.168.1.50:554/stream1" \
  --confirm-seconds 1.5 \
  --save-output data/outputs/room_recording.mp4
```

Press **`q`** or **`Esc`** in the video window to stop.

### Mode 3: Offline Video File Analysis (CLI)

Analyze a recorded video file and print a JSON report of all detected fall timestamps:

```bash
python run.py analyze path/to/test_video.mp4 --output data/outputs/result.mp4
```

---

## RTSP / IP Camera URL Examples

Most Wi-Fi and CCTV indoor cameras provide an RTSP stream you can paste directly into the **RTSP Camera** box:

| Brand | Example RTSP URL |
|---|---|
| **TP-Link Tapo** | `rtsp://username:password@192.168.1.50:554/stream1` |
| **Hikvision** | `rtsp://admin:password@192.168.1.50:554/Streaming/Channels/101` |
| **Reolink** | `rtsp://admin:password@192.168.1.50:554/h264Preview_01_main` |
| **Dahua / Amcrest** | `rtsp://admin:password@192.168.1.50:554/cam/realmonitor?channel=1&subtype=0` |

---

## Configuration & Tuning

You can adjust all settings **live inside the Web Dashboard → Settings tab**, via CLI flags, or by copying `.env.example` to `.env`:

```bash
cp .env.example .env
```

| Setting | Default | Description |
|---|---|---|
| `FALL_MODEL` | `yolo11n-pose.pt` | Model size: `yolo11n-pose.pt` (fastest), `yolo11s-pose.pt` (balanced), `yolo11m-pose.pt` (highest accuracy), `yolov8n-pose.pt`. |
| `FALL_DEVICE` | `auto` | `auto` picks `cuda` → `mps` → `cpu`. |
| `FALL_TORSO_ANGLE_DEG` | `52.0` | Torso tilt from vertical (0° = standing, 90° = lying flat). Raise to `60°` if reclining chairs trigger warnings. |
| `FALL_ASPECT_RATIO` | `1.15` | Bounding-box `width / height` threshold for horizontal posture. |
| `FALL_CONFIRM_SECONDS` | `1.5` | Seconds a person must stay down before `FALL_CONFIRMED` triggers. Increase to `2.5`–`3.0` for fewer false alarms. |
| `FALL_COOLDOWN_SECONDS` | `10.0` | Minimum seconds between repeated alerts for the same person. |
| `FALL_CONFIDENCE` | `0.35` | Minimum YOLO person detection confidence. |
| `FALL_AUDIO_ALARM` | `true` | Play local PC alarm siren when a fall is confirmed. |
| `FALL_SAVE_SNAPSHOTS` | `true` | Save annotated JPEG snapshots into `data/snapshots/`. |

---

## Project Structure

```text
elderly-fall-detection-yolo/
├── run.py                          # Main CLI entry point
├── requirements.txt                # Python dependencies
├── pyproject.toml                  # Project metadata & pytest config
├── .env.example                    # Environment configuration template
├── src/
│   ├── cli.py                      # CLI commands: web, monitor, analyze, check
│   ├── fall_detector/
│   │   ├── config.py               # DetectorConfig & device auto-selection
│   │   ├── pose_math.py            # COCO-17 torso angle, aspect ratio & fall scoring
│   │   ├── state_machine.py        # Multi-person temporal state machine & cooldown
│   │   ├── alerts.py               # Cross-platform PC AudioAlarm + CSV/JSONL/Snapshot EventManager
│   │   └── engine.py               # YOLO-Pose inference, OpenCV HUD overlay & video analyzer
│   └── web/
│       ├── app.py                  # FastAPI REST API & MJPEG streaming server
│       ├── camera_manager.py       # Background camera/RTSP/demo stream worker
│       └── static/                 # Offline-ready Web Dashboard UI (HTML/CSS/JS)
├── tests/                          # Automated unit & FastAPI integration tests
├── docs/
│   ├── USER_GUIDE.md               # Complete Caregiver & Deployment Manual
│   └── TECHNICAL_ARCHITECTURE.md   # Deep dive into keypoints, kinematics & REST API
└── data/                           # Runtime snapshots, CSV/JSONL logs, uploads & outputs
```

---

## Documentation

- **[Full User & Caregiver Guide (`docs/USER_GUIDE.md`)](docs/USER_GUIDE.md)** — Room camera placement tips, sensitivity tuning for bedrooms/living rooms, exporting incident logs, and viewing from a phone on local Wi-Fi.
- **[Technical Architecture & API Reference (`docs/TECHNICAL_ARCHITECTURE.md`)](docs/TECHNICAL_ARCHITECTURE.md)** — COCO-17 keypoint geometry, state machine transition rules, and full REST API documentation.
- **[Contributing Guide (`CONTRIBUTING.md`)](CONTRIBUTING.md)** — Running tests and submitting improvements.

---

## Running Tests

```bash
pytest -v
```

---

## Troubleshooting

- **macOS webcam won't open**: Go to **System Settings → Privacy & Security → Camera** and allow your Terminal / IDE app to access the camera.
- **Low FPS on CPU-only PC**: Keep the model on `yolo11n-pose.pt` and reduce camera resolution to 720p.
- **Too many false alarms when sitting on a couch or bed**: Increase **Confirmation Delay** to `2.5s`–`3.0s` and raise **Torso Angle Threshold** to `58°`–`65°`.
- **No sound on Linux**: Install `pulseaudio-utils` (`paplay`) or `alsa-utils` (`aplay`), and make sure your speakers are unmuted.

---

## Privacy & Safety Disclaimer

- **100% Local & Private**: No video frames, snapshots, or telemetry are sent to external servers. Everything runs locally on your PC.
- **Assistive Tool Only**: This open-source software is designed as an assistive monitoring aid and research/educational project. It is **not a certified medical device** and should not be relied upon as the sole emergency response system for high-risk individuals.

---

## License

Released under the [MIT License](LICENSE).
