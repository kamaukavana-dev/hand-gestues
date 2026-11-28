# Real-Time Hand Gesture Recognition & Telemetry Pipeline

A production-grade, low-latency hand gesture recognition pipeline, calibration suite, and telemetry harness built on OpenCV and MediaPipe Tasks Vision.

Designed with **hexagonal architecture (Ports & Adapters)**, strict thread isolation, non-blocking asynchronous camera I/O, deterministic rate-limiting, and operator-paced ground-truth calibration.

---

## Table of Contents

- [Architectural Overview](#architectural-overview)
- [System Architecture (UML Component Diagram)](#system-architecture-uml-component-diagram)
- [Class Hierarchy & Port-Adapter Design](#class-hierarchy--port-adapter-design)
- [State Machine: Operator-Paced Calibration (Tally2)](#state-machine-operator-paced-calibration-tally2)
- [Data Flow & Concurrency Pipeline](#data-flow--concurrency-pipeline)
- [Subsystem Breakdown](#subsystem-breakdown)
  - [1. Camera Ingestion Subsystem (`capture.py`)](#1-camera-ingestion-subsystem-capturepy)
  - [2. Hardware Probing & Concurrency Telemetry (`cam_*.py`)](#2-hardware-probing--concurrency-telemetry-cam_py)
  - [3. Supply-Chain Security & Age-Gated Dependency Resolver](#3-supply-chain-security--age-gated-dependency-resolver)
  - [4. Model Verification & Cost Benchmarking (`model_check.py`)](#4-model-verification--cost-benchmarking-model_checkpy)
  - [5. Core Gesture Logic & Rate-Limiting (`gesture_logic.py`)](#5-core-gesture-logic--rate-limiting-gesture_logicpy)
  - [6. Visual Overlay & Display Mirroring (`preview_*.py`)](#6-visual-overlay--display-mirroring-preview_py)
  - [7. Ground-Truth Calibration Engines (`tally_*.py` & `tally2_*.py`)](#7-ground-truth-calibration-engines-tally_py--tally2_py)
- [Installation & Environment Setup](#installation--environment-setup)
- [CLI Reference Guide](#cli-reference-guide)
- [Quality Assurance & Test Suite](#quality-assurance--test-suite)

---

## Architectural Overview

The system strictly enforces a **Ports and Adapters (Clean Architecture)** separation of concerns:
- **Core Domain Logic**: `gesture_logic.py`, `preview_logic.py`, `tally_logic.py`, and `tally2_logic.py` are **100% pure Python** modules. They have zero dependencies on `cv2`, `mediapipe`, or hardware drivers, allowing exhaustive, millisecond-fast unit and mutation testing.
- **Hardware / External Adapters**: `CameraStream` in `capture.py`, MediaPipe Tasks Vision wrapper in `preview_live.py`, `tally_live.py`, and `tally2_live.py`.
- **Fault-Tolerant Concurrency**: Single-producer/single-consumer double-buffered capture thread with watchdog-monitored stall detection, automatic reconnect backoff, and process-wide OpenCV thread clamping (`cv2.setNumThreads(1)`).

---

## System Architecture (UML Component Diagram)

```mermaid
flowchart TD
    subgraph Hardware ["Hardware Layer"]
        CAM["Camera Device (/dev/video*)"]
    end

    subgraph Ingestion ["Ingestion Subsystem (capture.py)"]
        CAP["cv2.VideoCapture"]
        CS["CameraStream (Watchdog & Lifecycle)"]
        WORKER["CameraStreamReader Thread"]
        LATEST["Double Buffer (frame, monotonic_ts)"]
        CAM --> CAP
        CAP --> WORKER
        WORKER --> LATEST
        CS -. monitors .-> WORKER
    end

    subgraph DomainLogic ["Pure Python Domain Logic"]
        GL["gesture_logic.py\n- MonotonicMs\n- RateLimiter\n- classify()"]
        PL["preview_logic.py\n- to_pixel()\n- clipped()\n- HAND_CONNECTIONS"]
        TL["tally_logic.py / tally2_logic.py\n- build_schedule()\n- summarize()\n- debounce_sim()\n- hand_visibility_summary()"]
    end

    subgraph Inference ["Vision Pipeline (MediaPipe Tasks)"]
        MP["mp.tasks.vision.GestureRecognizer\n(gesture_recognizer.task)"]
    end

    subgraph Applications ["Execution Applications"]
        PREV["preview_live.py\n(Live HUD & Skeleton Overlay)"]
        TALLY["tally_live.py\n(Autonomous Ground-Truth Tally)"]
        TALLY2["tally2_live.py\n(Operator-Paced Tally with Window HUD)"]
    end

    subgraph Output ["Diagnostics & Telemetry"]
        CSV[("Telemetry CSV Logs\n(with 63 Landmark Coordinates)")]
        DISP["cv2.imshow Window"]
    end

    LATEST --> PREV
    LATEST --> TALLY
    LATEST --> TALLY2

    PREV --> GL
    PREV --> PL
    PREV --> MP
    PREV --> DISP

    TALLY --> GL
    TALLY --> TL
    TALLY --> MP
    TALLY --> CSV

    TALLY2 --> GL
    TALLY2 --> PL
    TALLY2 --> TL
    TALLY2 --> MP
    TALLY2 --> CSV
    TALLY2 --> DISP
```

---

## Class Hierarchy & Port-Adapter Design

```mermaid
classDiagram
    class CameraStream {
        +int cv_threads
        +int width
        +int height
        +float stall_timeout_s
        +int max_reopens
        +callable cap_factory
        -Thread _thread
        -Condition _condition
        -tuple _latest
        -deque _timestamps
        +start() CameraStream
        +stop() None
        +get_latest() tuple[ndarray, float]
        +stats() dict
        +fatal_error() str
        +__enter__() CameraStream
        +__exit__(exc_type, exc_val, tb) bool
    }

    class RateLimiter {
        +float max_fps
        +callable clock
        -float _interval
        -float _next_allowed
        +allow() bool
        +actual_fps() float
    }

    class MonotonicMs {
        -int _last_ms
        +next(float t_seconds) int
    }

    class WindowStats {
        +int window_size
        -deque _latencies
        -Counter _states
        +add(float latency_ms, str state) None
        +p50() float
        +p90() float
        +p95() float
        +fractions() dict
    }

    class PreviewLogic {
        <<module>>
        +tuple HAND_CONNECTIONS
        +to_pixel(x, y, w, h, mirror) tuple[int, int]
        +clipped(landmarks, margin) bool
        +hud_lines(state, label, score, infer_ms, det_fps, cam_fps, is_clipped) list[str]
    }

    class TallyLogic {
        <<module>>
        +tuple DEFAULT_TARGETS
        +dict PHASE_DURATIONS
        +build_schedule(targets, trials, seed) list[ScheduledTrial]
        +normalize_row(row) tuple
        +score_trials(rows) list[TrialResult]
        +summarize(rows, thresholds) dict
        +debounce_sim(rows, hold_ms, thr) dict
        +debounce_sim_multi(rows, thr, hold_ms_list) list[dict]
    }

    class Tally2Logic {
        <<module>>
        +dict CAPTIONS
        +dict PHASE_DURATIONS_TALLY2
        +hand_visibility_summary(rows) dict
    }

    CameraStream ..> RateLimiter : paced by
    MonotonicMs ..> CameraStream : converts timestamps
```

---

## State Machine: Operator-Paced Calibration (Tally2)

To eliminate hand visibility dropouts and premature transitions observed in autonomous pacing, `tally2_live.py` executes an interactive, operator-controlled state machine:

```mermaid
stateDiagram-v2
    [*] --> GET_READY

    state GET_READY {
        [*] --> AwaitingOperator
        AwaitingOperator --> AwaitingOperator : Live Skeleton + Pose Caption Displayed
    }

    GET_READY --> SETTLE : SPACE pressed (Start Trial)
    GET_READY --> SKIPPED : 's' pressed (Discard Trial)
    GET_READY --> EXIT : 'q' or ESC pressed (Abort & Summarize)

    state SETTLE {
        [*] --> StabilizingHand : Duration 0.6s
    }

    SETTLE --> HOLD : 0.6s elapsed
    SETTLE --> SKIPPED : 's' pressed
    SETTLE --> EXIT : 'q' or ESC pressed

    state HOLD {
        [*] --> ScoredInference : Duration 2.5s\n(Rows logged & evaluated)
    }

    HOLD --> RELAX : 2.5s elapsed
    HOLD --> SKIPPED : 's' pressed
    HOLD --> EXIT : 'q' or ESC pressed

    state RELAX {
        [*] --> RestInterval : Duration 0.8s
    }

    RELAX --> GET_READY : Next Trial in Schedule
    SKIPPED --> GET_READY : Advance Schedule (No score recorded)
    RELAX --> EXIT : Final Trial Finished

    state EXIT {
        [*] --> SummaryReporting : Print Recall, Confusion Matrix, Hand Visibility, Cost Telemetry
    }

    EXIT --> [*]
```

---

## Data Flow & Concurrency Pipeline

```mermaid
sequenceDiagram
    autonumber
    participant HW as Hardware Camera
    participant CS as CameraStream (Background Thread)
    participant APP as tally2_live / preview_live
    participant MP as GestureRecognizer (MediaPipe)
    participant UI as Display & HUD (cv2.imshow)

    HW->>CS: Raw BGR Frame Buffer
    Note over CS: Double-buffered latest frame update\nRecords monotonic timestamp

    loop Ingest & Inference Loop
        APP->>CS: stream.get_latest()
        CS-->>APP: (frame_bgr, frame_ts)
        
        alt Same frame or RateLimiter rejects
            APP->>APP: Sleep 5ms / Skip inference
        else RateLimiter allows
            APP->>APP: Convert BGR to RGB
            APP->>APP: MonotonicMs.next(frame_ts) -> ts_ms
            APP->>MP: recognize_for_video(mp_image, ts_ms)
            MP-->>APP: GestureRecognizerResult
            APP->>APP: classify(result) -> (state, label, score)
            APP->>APP: display = frame_bgr.copy() (Immutable Ingest)
            APP->>APP: Draw Guide Rect, Skeleton, NO HAND alert & HUD
            APP->>UI: show_fn(display)
            UI-->>APP: Key Code (SPACE, 's', 'q')
        end
    end
```

---

## Subsystem Breakdown

### 1. Camera Ingestion Subsystem (`capture.py`)
- **Stall Detection**: Monitors reader activity. If no new frames arrive within `stall_timeout_s` (default 3.0s), triggers automatic hardware teardown and re-initialization.
- **Fail-Safe Resource Release**: Implements Python's context manager protocol (`__enter__` / `__exit__`). Guarantees camera release and reader thread termination on all exit paths, including unhandled exceptions and `KeyboardInterrupt`.
- **Zero Ingestion Contention**: Uses `threading.Condition` and lock-guarded double-buffering. Consumers polling `get_latest()` never block the hardware frame capture worker.

### 2. Hardware Probing & Concurrency Telemetry (`cam_*.py`)
- `cam_check.py`: Validates camera access and queries driver backend properties (`CAP_PROP_FPS`, `CAP_PROP_FOURCC`).
- `cam_probe.py`: Automated grid probe across resolutions (640x480, 1280x720, 1920x1080) and pixel formats (YUYV, MJPG).
- `cam_cpu_probe.py`: Compares single-thread (`cv2.setNumThreads(1)`) vs multi-thread performance across frame grab, retrieve, and decode operations.
- `cam_bench.py`: Benchmarks pipeline jitter and latency over multi-minute continuous capture runs.
- `cam_reopen_probe.py`: Validates stability across repeated open/close cycles under Linux V4L2.

### 3. Supply-Chain Security & Age-Gated Dependency Resolver
- `age_gate_resolve.py`: Custom PyPI package metadata resolver enforcing an **Age Gate (>= 14 days old)** to mitigate software supply-chain compromises.
- `make_reqs_mp.py`: Generates `requirements-mp.txt` with cryptographic SHA-256 hash pinning for all direct and transitive dependencies.
- **Virtual Environment Isolation**:
  - `.venv`: Production camera and OpenCV baseline (`numpy==2.5.4`, `opencv-python==5.0.0.93`, `psutil==7.2.2`).
  - `.venv-mp`: Isolated vision inference environment hosting `mediapipe==1.2.2` and its age-gated dependencies.

### 4. Model Verification & Cost Benchmarking (`model_check.py`)
- **Model Bundle**: `models/gesture_recognizer.task` (float16 quantization, 8,373,440 bytes).
- **Integrity**: SHA-256 verified against `MODEL_INFO.txt`:
  ```
  97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482
  ```
- **Performance Characteristics**:
  - Inference Latency: ~66 ms mean (p95 ~76 ms) on synthetic 640x480 RGB CPU inference (~100% of one core).
  - Memory Overhead: ~78 MB RSS increase upon GestureRecognizer initialization.

### 5. Core Gesture Logic & Rate-Limiting (`gesture_logic.py`)
- `classify(result)`: Deterministically maps recognizer output to three primary states:
  - `NO_HAND`: No landmarks or gestures detected.
  - `NONE`: Hand detected and tracked, but gesture is classified as `"None"`.
  - `GESTURE`: Valid recognition (e.g. `Open_Palm`, `Closed_Fist`, `Thumb_Up`, `Victory`, `Pointing_Up`).
- `RateLimiter`: Sliding-window clock limiter preventing pipeline drift and starvation.
- `MonotonicMs`: Guards against non-increasing timestamps, ensuring strictly monotonic millisecond sequences for MediaPipe's `VIDEO` running mode.

### 6. Visual Overlay & Display Mirroring (`preview_*.py`)
- **Zero Frame Mutation Guarantee**: Camera frames are treated as immutable read-only buffers; display frames are created via explicit `.copy()`.
- **Display Mirroring**: Flips pixels horizontally for intuitive operator feedback (`--mirror`), while mapping landmark coordinates via `to_pixel(mirror=True)` without mutating underlying normalized landmark values.
- **Skeletal & Margin Clipping Guard**:
  - `HAND_CONNECTIONS`: Standard 21-landmark topology.
  - `clipped(landmarks, margin=0.05)`: Triggers red alert warnings when landmarks approach within 5% of the frame boundary.

### 7. Ground-Truth Calibration Engines (`tally_*.py` & `tally2_*.py`)
- `build_schedule(targets, trials, seed)`: Generates balanced, pseudorandomized trial schedules across standard targets:
  - `Open_Palm`, `Closed_Fist`, `Thumb_Up`, `Victory`, `Pointing_Up`, `REST`.
- `summarize(rows)`: Computes mean recall, trial pass rates across confidence thresholds (0.0 to 0.9), and full confusion matrices during the `HOLD` phase.
- `debounce_sim(rows, hold_ms, thr)`: Simulates temporal debounce windows (250ms, 400ms, 600ms, 800ms) to evaluate filter parameters that eliminate flickering and spurious false positives.
- `tally2_live.py`: Operator-paced test harness with live pose instructions, manual start (`SPACE`), trial skipping (`s`), and hand visibility telemetry (`hand_visibility_summary`).
- **Telemetry CSV Logs**: Output files record 72 columns per row:
  ```
  ts_ms, trial, target, phase, state, label, score, handedness, infer_ms, x0, y0, z0 ... x20, y20, z20
  ```

---

## Installation & Environment Setup

### 1. Prerequisites
- Linux OS (Ubuntu 22.04 / 24.04 LTS tested)
- Python 3.12+
- V4L2-compatible USB or integrated camera

### 2. Dependency Environments

The codebase utilizes dedicated virtual environments to guarantee dependency separation:

```bash
# Clone the repository
git clone https://github.com/kamaukavana-dev/hand-gestues.git ~/hand-gestures
cd ~/hand-gestures

# Initialize MediaPipe runtime environment (.venv-mp)
python3 -m venv .venv-mp
.venv-mp/bin/pip install --upgrade pip
.venv-mp/bin/pip install -r requirements-mp.txt

# Verify environment integrity
.venv-mp/bin/pip check
```

---

## CLI Reference Guide

All live tools execute under `.venv-mp/bin/python`:

### 1. Live Visual Preview Overlay (`preview_live.py`)
```bash
.venv-mp/bin/python preview_live.py [OPTIONS]

Options:
  --max-fps FLOAT      Maximum recognition rate in FPS (default: 15.0)
  --seconds FLOAT      Auto-exit duration in seconds (default: 120.0)
  --mirror             Mirror display horizontally (default: True)
  --no-mirror          Disable display mirror
```

### 2. Operator-Paced Ground-Truth Calibration (`tally2_live.py`)
```bash
.venv-mp/bin/python tally2_live.py [OPTIONS]

Options:
  --trials INT         Number of trials per gesture target (default: 6)
  --max-fps FLOAT      Maximum recognition inferences per second (default: 15.0)
  --seed INT           Random seed for deterministic trial shuffle (optional)
  --targets STR        Comma-separated target list (default: 6 standard targets)
  --out PATH           Path to CSV log file (default: logs/tally2.csv)
  --landmarks          Record 63 normalized landmark coordinates (default: on)
  --no-landmarks       Disable landmark coordinate logging
  --mirror             Mirror display horizontally (default: True)
  --no-mirror          Disable horizontal mirror
```
**Controls during calibration**:
- `SPACE`: Start the active trial (advances from indefinite `GET_READY` to timed `SETTLE`).
- `s`: Skip current trial (discards trial from scored dataset).
- `q` or `Esc`: Gracefully terminate session and display summary evaluation tables.

### 3. Offline Model Verification (`model_check.py`)
```bash
.venv-mp/bin/python model_check.py
```
Validates model asset presence, SHA-256 integrity, constructibility in `IMAGE` and `VIDEO` modes, and runs 20 timed synthetic inference passes to print p50/p95 latency and RSS consumption.

---

## Quality Assurance & Test Suite

The project enforces rigorous automated testing covering pure domain logic, OpenCV thread isolation, AST contracts, and headless simulated pipelines using test doubles (`FakeCapture`, `FakeRecognizer`, `ControllableClock`).

Execute the complete 86-test suite:
```bash
.venv-mp/bin/python -m unittest -v \
  test_capture.py \
  test_gesture_logic.py \
  test_preview_logic.py \
  test_preview_run.py \
  test_tally_logic.py \
  test_tally2.py
```

### Test Coverage Highlights
| Test Module | Tests | Focus Area |
|:---|:---:|:---|
| `test_capture.py` | 6 | Thread lifecycle, watchdog timeout recovery, reopen limits, single-thread OpenCV enforcement |
| `test_gesture_logic.py` | 10 | Classification mapping, sliding-window latency percentiles, strict monotonic millisecond guards |
| `test_preview_logic.py` | 38 | Coordinate transformation, pixel clamping, skeleton connectivity, boundary clipping detection |
| `test_preview_run.py` | 12 | Headless preview loop, resource cleanup on all paths, AST contract verification |
| `test_tally_logic.py` | 8 | Schedule balance, recall scoring, multi-window debounce simulation, confusion matrix |
| `test_tally2.py` | 12 | Operator-paced state transitions, trial skip logic, CSV formatting, AST contract checks |
| **Total** | **86** | **100% Passing** |
