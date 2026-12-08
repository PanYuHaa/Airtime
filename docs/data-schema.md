# Data Schema & Artifact Contracts

This document specifies the directory layout and JSON/NPZ contracts produced by an Airtime run (`runs/<run_name>/`).

---

## 1. Run Directory Layout

```text
runs/<run_name>/
├── clips/<vid>.mp4             # M0 normalized 1080p 30fps CFR clip (bt709 tagged)
├── meta/<vid>.json             # M0 metadata, cache signatures, time_contract summary, target_suspect
├── frames/<vid>.json           # M0 full per-frame time contract (airtime.time_contract.v1)
├── tracking/<vid>.json         # M1 per-frame bounding boxes, source, and status (updated by M3F gate)
├── segments/<vid>.json         # M1 contiguous skeleton segments, inference windows, and sam2_status
├── pose2d/<vid>.npz            # M2 Halpe26 2D keypoints [T, 26, 2] & scores [T, 26]
├── work/<vid>/                 # M3 cropped clips, .pt predictions, and per-block cache sidecars (<tag>.json)
├── gem/<vid>/                  # M3 GEM-X per-block 3D outputs (seg*.npz, seg*_meta.json)
├── skeleton/<vid>.json         # ★ M3F final fused skeleton (primary output)
├── render/<vid>/overlay.mp4    # M8 visual overlay (plus overlay_sdr.mp4 for 10-bit HLG/PQ HDR sources)
└── *_stats.json / index.json   # Stage metrics and `_failed` failure records consumed by airtime-eval
```

---

## 2. Primary Artifact: `skeleton/<vid>.json`

```json
{
  "video": "my_ski",
  "fps": 30.0,
  "frames": 180,
  "time_contract": { "schema": "airtime.time_contract.v1", "real_time_confirmed": false },
  "target_suspect": { "flag": false, "mean_conf": 0.68, "detect_pct": 85.0, "reasons": [] },
  "camera_trusted": true,
  "window_overlap_frames": 20,
  "joint_names": ["Hips", "Spine1", "Spine2", "..."],
  "frames_data": [
    {
      "i": 0,
      "t": 0.0,
      "source_i": 0,
      "source_t": 0.0,
      "status": "skeleton",
      "quality": "ok",
      "joints": {
        "Hips": [812.3, 645.1],
        "HeadEnd": [815.0, 520.4]
      },
      "sources": { "Hips": "fused", "HeadEnd": "gem" }
    },
    {
      "i": 1,
      "t": 0.033,
      "status": "track_only",
      "downgrade_reason": "bad_projection",
      "joints": null,
      "sources": null
    }
  ],
  "stats": {
    "skeleton_frames": 179,
    "fused_ratio_fusable": 53.1,
    "bone_rollback": 12,
    "n_proj_bone_long": 0,
    "proj_bone_long_frames": [],
    "quality_gate": {
      "enabled": true,
      "max_bone_ratio": 0.6,
      "downgraded_frames": [1],
      "n_downgraded": 1,
      "short_run_demoted_frames": [],
      "n_short_run_demoted": 0
    }
  }
}
```

### Frame `status`, `quality`, and `downgrade_reason`

| Field | Value | Meaning |
|---|---|---|
| `status` | `skeleton` | Valid fused skeleton available for this frame |
| `status` | `track_only` | Athlete tracked, but skeleton suppressed (too small, SAM2 drift, quality gate, or short fragment) |
| `status` | `none` | Target not detected/tracked in this frame |
| `quality` | `ok` / `proj_bone_long` | Present on `skeleton` frames; `proj_bone_long` marks frames whose raw 3D projection had an abnormally long bone |
| `downgrade_reason` | `bad_projection` / `short_run_after_gate` | Present on quality-gated or short-run-demoted `track_only` frames |

---

## 3. Metadata & Time Contract (`meta/<vid>.json` & `frames/<vid>.json`)

- **Full per-frame time contract** (`airtime.time_contract.v1`) is stored in **`frames/<vid>.json`**:
  - `summary`: `schema`, `source_frames`, `source_time_base`, `source_nominal_fps`, `source_avg_fps`, `is_vfr`, `clip_frames`, `clip_fps`, `slowmo_factor`, `real_time_confirmed`, `effective_capture_fps`, `max_source_align_err_ms`.
  - `frames[]`: per-clip-frame record containing `i`, `playback_time_s`, `source_frame_idx`, `source_pts`, `source_pts_s`, and `real_time_s` (`null` when unconfirmed).
- **`meta/<vid>.json`** stores the `time_contract` **summary** alongside `source_path`, `source_sig`, `transcode_sig`, resolution/orientation/HDR probe metadata, and M2's `target_suspect` self-check result.

---

## 4. Segments, SAM2 Status & Stage Stats

- **`segments/<vid>.json`**: stores `segments`, `inference_windows`, `target_lock`, and `stats` (including `sam2_status: {status, reason, filled}` and `sam2_lost_runs: [{start, end, drift_ratio}]`).
- **`work/<vid>/<tag>.json`**: M3 per-block cache sidecar storing `sig`, `start`, `end`, `camera_mode`, `camera_trusted`, and `camera_note`.
- **`*_stats.json`**: per-stage summary keyed by video ID; when any video fails, `_failed: [{video, reason}]` is recorded and the stage exits with code `1`.

---

## 5. 2D Keypoints: `pose2d/<vid>.npz`

| Array | Shape | Dtype | Description |
|---|---|---|---|
| `kpts` | `(T, 26, 2)` | `float32` | Halpe26 `(x, y)` pixel coordinates; `NaN` on frames outside skeleton segments |
| `scores` | `(T, 26)` | `float32` | Per-joint confidence scores `[0, 1]` |

---

## 6. Configuration Contracts (`configs/`)

- `configs/pipeline.json`: Single source of truth for all pipeline thresholds (`m0_preprocess`, `m1_track`, `m2_pose2d`, `m3_gemx`, `m3f_fusion`, `m8_render`). Strictly validated (rejecting unknown keys) by `scripts/validate_configs.py`.
- `configs/style.json`: Visual rendering tokens (`skeleton` and `hud` sections, `#RRGGBB` colors, alphas, and stroke widths).
- `configs/joint_names.json`: Ordered 77-element SOMA joint list.
- `configs/videos.example.json`: Template video manifest (`id`, `file`, `camera`, `target_hint`).
