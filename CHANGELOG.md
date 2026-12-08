# Changelog

All notable changes to **Airtime** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.1] - 2026-12-08

Full-repository consistency release aligning configuration, code, artifacts, rendering, tests, and documentation (issues #6–#11, PRs #12–#17).

### Added
- **Regression & Schema Guardrails** (#6 / PR #12):
  - `H04`: `airtime-eval --frame-diff` for frame-by-frame tracking/skeleton status diffs, segment comparison, max/p95 coordinate diffs, and metadata-change tracking, with dual-key compatibility for `n_proj_bone_long` / `n_bad_projection`.
  - `H03`: Recursive schema validation in `scripts/validate_configs.py` rejecting unknown keys in `configs/pipeline.json` and `configs/style.json`.
  - `H01` / `H05`: `ffprobe` skip guard in `tests/test_time_contract.py` and expanded regression unit test suite.
- **Single Source of Truth for Configs & Paths** (#7 / PR #13):
  - `A01`–`A20`, `C05`–`C06`, `G03`, `H02`: Added `cfg.require()`, `ConfigError`, cached config loading, `cfg.default_out()`, shared `src/airtime/segments.py`, strict `airtime-check --strict` checks (`GEMX_PYTHON`, `SAM2_CKPT`, `GEMX_WEIGHTS`, `GEMX_SOMA`), and 100% config-key consumption tests.
  - Removed hardcoded personal paths, dead code (`usable_detections()`, unused `fps`), legacy Product ② config remnants (`m4_ski`, `m5_cog`, `m6_rotation`, `accent`, `scene3d`, `chart`, `meta.sport`), and silent SAM2 fallback to older/smaller checkpoints.
  - Applied decisions **D3-a** (`camera_policy.on_failure = "fallback_static_untrusted"`) and **D4-a** (`2 * pad_frames` overlap, removed unused `window_overlap_sec`).
- **Explicit Failures, Stats & Input-Signed Caches** (#8 / PR #14):
  - `C01`–`C04`: Added `src/airtime/stage.py` with exit-code propagation and `_failed` persistence across all 6 stages, deterministic single-video manifest generation in `run.py`, `--device` propagation to M1/M2/M3, and persisted `sam2_status` in `segments/<vid>.json`.
  - `B01` / `B07` (**D2-a**): Fixed `sam2_lost_runs` propagation and 3-tuple serialization; implemented `target_suspect` self-check in M2 and persisted to `meta/<vid>.json` and `skeleton/<vid>.json`.
  - `B02` / `B03` / `D01` / `D02`: Added `source_sig` / `transcode_sig` clip cache validation in M0, per-block `block_sig` + `work/<vid>/<tag>.json` sidecars in M3 preserving `camera_trusted` on cache reuse, chunked-window cache detection, and stale block cleanup.
- **M3F Fusion Consistency** (#9 / PR #15):
  - `B04` / `B05` / `B06` (**D5-a**): Reordered optional `final_smooth` before `quality_gate`, demoted `< min_segment_frames` fragments (`downgrade_reason="short_run_after_gate"`) consistently across `tracking`/`segments`/`skeleton`, and renamed retained-frame bone-length quality/stats to `proj_bone_long` / `n_proj_bone_long` / `proj_bone_long_frames`.
- **Config-Driven M8 Style & HDR/SDR Rendering** (#10 / PR #16):
  - `E01`–`E04` (**D1-a**): Rebuilt `m8_overlay.py` fully driven by `configs/style.json` and `configs/pipeline.json`, reading FPS from `skeleton/<vid>.json`, writing explicit `bt709` tags for SDR outputs, and restoring streaming 16-bit HLG/PQ HDR rendering (`libx265 yuv420p10le hvc1`) + `hable (npl=203)` SDR share output with `ffprobe` frame-count verification.
- **Docs, Context Cleanup & Cross-Platform Dependencies** (#11 / PR #17):
  - `F01`–`F10`, `G01`–`G02`, `I01`–`I02` (**D6-a**): Split `onnxruntime` (CPU base) and `[gpu]` (`onnxruntime-gpu`) extras in `pyproject.toml`, documented the 3-step GPU install and tiered Python/CUDA/torch baselines, rewrote `README.md` and `docs/data-schema.md` to reflect current behavior cleanly, and purged remaining internal context and stale script references.
- **Prior Unreleased Additions Included in 1.0.1**:
  - GitHub Actions CI, engineering docs & ADRs, `airtime.eval`, `airtime.time_contract`, cross-process SAM 2.1 runner (`m1_run_sam2.py`), and Dockerfile container support.

---

## [1.0.0] - 2026-11-24

### Added
- Complete end-to-end 6-stage monocular freestyle ski 3D skeleton reconstruction pipeline (`M0` → `M1` → `M2` → `M3` → `M3F` → `M8`).
- Activity-driven target locking (`m1_lock.py`) with edge/aspect/jump penalties to avoid locking onto bystanders or shadows.
- Deterministic ONNX Runtime CUDA execution patch (`det_deterministic.py`) using `cudnn_conv_algo_search=HEURISTIC`.
- Cross-process GEM-X 3D inference (`m3_gemx.py` + `m3_run_gemx.py`) isolating heavy PyTorch/CUDA dependencies from the lightweight main pipeline.
- Two-model 2D/3D fusion (`m3f_fuse.py`) with rigid alignment, bone-length rollback protection, and `head -> HeadEnd` anatomical mapping.
- Apache-2.0 open-source license and centralized configuration (`configs/pipeline.json`).
