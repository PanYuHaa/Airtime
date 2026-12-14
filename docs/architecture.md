# Airtime System Architecture

Airtime reconstructs frame-accurate 3D human skeletons for freestyle skiing from monocular videos via a deterministic, modular, multi-stage pipeline with process-level dependency isolation.

---

## 1. End-to-End Pipeline

```mermaid
flowchart TD
    V["Input Video (MP4 / MOV / HDR / VFR)"] --> M0["M0: m0_prep.py\n30fps CFR / 1080p / Rotation / Shot Split\n+ time_contract.py (PTS & Slowmo)"]
    M0 --> M1["M1: m1_track.py\nYOLOX Detection + m1_lock.py Scoring\n+ Cross-Process SAM2 (m1_run_sam2.py)"]
    M1 --> M2["M2: m2_pose2d.py\nRTMPose-x (Halpe26) + Rotation Retry"]
    M1 --> M3["M3: m3_gemx.py\nSegment Slicing & Cross-Process Dispatch"]
    M3 -->|subprocess| M3R["m3_run_gemx.py (Torch + CUDA Env)\nGEM-X 3D Reconstruction (SOMA 77)"]
    M3R --> M3E["m3_export.py -> gem/*.npz"]
    M2 --> M3F["M3F: m3f_fuse.py\nRigid Alignment + 2D/3D Two-Model Fusion\n+ Bone-Length Rollback + Quality Gate"]
    M3E --> M3F
    M3F --> SKEL["Primary Artifact:\nskeleton/<vid>.json"]
    M3F --> M7["M7: m7_takeoff.py (CPU)\nMulti-Event Takeoff Detect + Hip-to-Ground Walk-Line\n+ 3D/2D Knee Angle & Power Curve (analysis/*.json + PNG)"]
    M3E --> M7
    M7 --> M8["M8: m8_overlay.py\nColor-Managed HDR (HLG/PQ) & SDR Overlay\n+ Snow/Prop Walk-Line + PiP Curve HUD"]
    M3F --> M8
    SKEL --> EVAL["airtime.eval\nCoverage / Jitter / Regression / Visual Sheets"]
```

---

## 2. Process & Environment Isolation

Airtime intentionally separates lightweight 2D/post-processing workloads from heavy PyTorch + CUDA 3D/segmentation workloads:

| Runtime Environment | Modules | Key Dependencies |
|---|---|---|
| **Main Environment** (`.venv`) | `run.py`, `cfg.py`, `eval.py`, `segments.py`, `stage.py`, `time_contract.py`, `takeoff_analysis.py`, `takeoff_viz.py`, `m0_prep.py`, `m1_track.py`, `m2_pose2d.py`, `m3_gemx.py`, `m3f_fuse.py`, `m7_takeoff.py`, `m8_overlay.py` | Python `3.10+`, `numpy`, `opencv-python`, `onnxruntime` (or `[gpu]`), `rtmlib`, `ffmpeg` |
| **Torch/CUDA Subprocess** (`AIRTIME_GEMX_PYTHON` / `AIRTIME_SAM2_PYTHON`) | `m1_run_sam2.py`, `m3_run_gemx.py`, `m3_export.py` | Python `3.12`, CUDA `12.8`, `torch>=2.10`, `GEM-X`, `SAM2.1` |

This design prevents ABI and CUDA/PyTorch version conflicts while allowing `airtime` to run on lightweight environments (see [ADR-001](adr/001-cross-process-torch-isolation.md)).

---

## 3. Core Subsystems

### 3.1 Configuration & Path Resolution (`src/airtime/cfg.py`)
- Zero hardcoded absolute paths in code.
- Resolution order: Environment variables (`AIRTIME_*`) → repository defaults (`configs/`, `models/`, `data/`, `runs/`).
- All algorithmic thresholds are centralized in `configs/pipeline.json`; visual tokens live in `configs/style.json`; SOMA 77 joint definitions live in `configs/joint_names.json`.

### 3.2 Time Contract (`src/airtime/time_contract.py`)
- Extracts frame-level PTS and detects variable frame rate (VFR) before 30 fps CFR normalization.
- Maps every normalized frame `k` back to `(source_frame_idx, source_pts_s)`.
- Strictly separates `playback_time_s` from `real_time_s`; `real_time_s` is populated only when `slowmo_factor` is explicitly confirmed, preventing invalid physical calculations on slow-motion footage.

### 3.3 Activity-Driven Target Locking (`src/airtime/m1_lock.py`)
- Ranks candidate tracks primarily on skiing motion features (speed, vertical acceleration/airtime, trajectory span) rather than static screen duration.
- Applies geometric quality penalties for clipped frame edges, invalid aspect ratios, short tracks, and abrupt box-size jumps.
- Supports optional `target_hint` overrides without any hardcoded video-ID branches.

### 3.4 Deterministic Execution (`src/airtime/det_deterministic.py`)
- Patches `onnxruntime.InferenceSession` to enforce `cudnn_conv_algo_search=HEURISTIC` on `CUDAExecutionProvider` (see [ADR-002](adr/002-deterministic-onnxruntime.md)).
- Ensures cross-process bit-identical boxes and 2D keypoints across repeated runs.

### 3.5 Evaluation & Regression Guard (`src/airtime/eval.py`)
- Computes per-video and aggregate coverage, 2nd-order acceleration jitter (`p50`/`p95` normalized by `box_h`), fusion ratio, bone-rollback count, bad projection count, and stage runtimes.
- Generates Markdown/JSON before-vs-after regression reports and side-by-side visual comparison contact sheets.

### 3.6 Takeoff Walk-Line & Knee Power Analysis (`src/airtime/takeoff_analysis.py`, `takeoff_viz.py`, `pipeline/m7_takeoff.py`)
- Runs purely on CPU (`numpy` + `opencv-python`) after `M3F` and can be re-executed on existing run directories without re-running `M0`–`M3`.
- Automatically detects consecutive takeoff/landing events (`events[]`) by fusing GEM-X foot `contact` Schmitt-trigger air runs with background-compensated vertical kinematics and airborne non-overlap gating.
- Computes hip-center-to-ground snow/prop walk-lines anchored via boot-band two-cluster translation RANSAC, athlete-momentum travel direction priors, scene-cut isolation, and bounded Kalman-RTS smoothing.
- Computes 3D/2D interior knee angles (left, right, mean + snowboard staggered Ollie compatibility), takeoff adequacy grading (`full_pop` / `partial_pop` / `no_pop` / `absorb`), extension duration $t_{10\text{--}90}$, angular velocity $\dot{\theta}(t)$, and slow-mo-invariant power profiles (`explosive` / `progressive` / `sustained`) honoring `time_contract.py`.
