#!/usr/bin/env python3
"""Validate Airtime JSON configuration files for structural and semantic integrity.

Runs with only the Python standard library so it can execute in minimal CI jobs
and pre-commit checks without GPU or OpenCV dependencies.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "configs"
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")

_NUM = (int, float)


def _is_doc_key(key: str) -> bool:
    return key.startswith("_") or key.endswith("_说明")


def _check_schema(
    doc: Any,
    schema: dict[str, Any],
    *,
    prefix: str,
    errors: list[str],
    optional_keys: set[str] | None = None,
) -> None:
    """Recursively verify required keys, value types, and reject unknown keys."""
    if not isinstance(doc, dict):
        errors.append(f"{prefix} must be a JSON object")
        return

    optional = optional_keys or set()
    allowed = set(schema.keys())

    for key in doc:
        if _is_doc_key(key):
            continue
        if key not in allowed:
            errors.append(f"{prefix}.{key}: unknown key")

    for key, spec in schema.items():
        path = f"{prefix}.{key}"
        if key not in doc:
            if key not in optional:
                errors.append(f"{path}: missing required key")
            continue
        val = doc[key]
        if isinstance(spec, dict):
            _check_schema(val, spec, prefix=path, errors=errors)
        elif spec is bool:
            if not isinstance(val, bool):
                errors.append(f"{path}: expected bool, got {type(val).__name__}")
        elif spec == _NUM:
            if isinstance(val, bool) or not isinstance(val, _NUM):
                errors.append(f"{path}: expected number, got {type(val).__name__}")
        elif isinstance(spec, tuple):
            if isinstance(val, bool) or not isinstance(val, spec):
                errors.append(f"{path}: unexpected type {type(val).__name__}")
        else:
            if not isinstance(val, spec):
                errors.append(f"{path}: expected {spec.__name__}, got {type(val).__name__}")


_HDR_MAIN_SCHEMA: dict[str, Any] = {
    "codec": str,
    "pix_fmt": str,
    "tag": str,
    "crf": _NUM,
    "preset": str,
    "tag_primaries": str,
    "tag_trc": str,
    "tag_colorspace": str,
    "tag_range": str,
}

_HDR_SHARE_SCHEMA: dict[str, Any] = {
    "codec": str,
    "pix_fmt": str,
    "crf": _NUM,
    "maxrate": str,
    "bufsize": str,
    "tonemap": str,
    "npl": _NUM,
    "tag_primaries": str,
    "tag_trc": str,
    "tag_colorspace": str,
    "tag_range": str,
}

PIPELINE_SCHEMA: dict[str, Any] = {
    "m0_preprocess": {
        "target_fps": _NUM,
        "short_side": int,
        "hdr": {
            "model_input": {"hlg": str, "pq": str, "sdr": str},
            "pq_tonemap": {"operator": str, "npl": _NUM},
        },
        "shot_detect": {
            "mult": _NUM,
            "abs_min": _NUM,
            "sample_max": int,
            "min_shot_frames": int,
            "main_shot_min_cover": _NUM,
        },
    },
    "m1_track": {
        "min_person_height_px": _NUM,
        "height_ref_width": int,
        "height_hysteresis": _NUM,
        "max_gap_sec": _NUM,
        "min_segment_frames": int,
        "detector": {"score_thr": _NUM, "input_size": list},
        "assoc": {"cost_max": _NUM, "max_miss_frames": int},
        "sam2": {"enabled": bool, "checkpoint": str, "jpeg_quality": int, "short_side": int},
        "lock": {
            "edge_px": _NUM,
            "min_aspect": _NUM,
            "max_aspect": _NUM,
            "min_track_frames": int,
            "min_track_ratio": _NUM,
            "penalty_edge": _NUM,
            "penalty_short": _NUM,
            "penalty_jump": _NUM,
            "weight_duration": _NUM,
            "sam2_supervise_sec": _NUM,
            "sam2_drift_ratio": _NUM,
            "suspect_mean_conf": _NUM,
            "suspect_detect_pct": _NUM,
        },
    },
    "m2_pose2d": {
        "rot_retry": {
            "enabled": bool,
            "conf_min": _NUM,
            "tilt_deg": _NUM,
            "angles": list,
            "min_gain": _NUM,
        },
    },
    "m3_gemx": {
        "pad_frames": int,
        "max_segment_sec": _NUM,
        "camera_policy": {"tripod": str, "handheld": str, "on_failure": str},
    },
    "m3f_fusion": {
        "conf_min": _NUM,
        "smooth_window_sec": _NUM,
        "long_lpf_sec": _NUM,
        "final_smooth": {"enabled": bool, "window_sec": _NUM},
        "light_smooth": {"enabled": bool, "window_frames": int},
        "max_resid_gap_sec": _NUM,
        "bone_len_tolerance": _NUM,
        "reliability": {
            "time_continuity_ratio": _NUM,
            "two_model_agree_ratio": _NUM,
            "gem_obs_conf_min": _NUM,
        },
        "quality_gate": {
            "enabled": bool,
            "max_bone_ratio": _NUM,
            "reason": str,
            "warn_ratio_of_skeleton": _NUM,
        },
        "jitter_gate": {"enabled": bool, "max_jitter_ratio": _NUM},
        "rigid_align": {
            "scale_min": _NUM,
            "scale_max": _NUM,
            "max_rotate_deg": _NUM,
            "min_points": int,
        },
        "swap": {"enabled": bool, "swap_ratio": _NUM},
    },
    "m7_takeoff": {
        "event_detect": {
            "contact_on_thr": _NUM,
            "contact_off_thr": _NUM,
            "contact_smooth_frames": int,
            "min_air_frames": int,
            "min_event_gap_frames": int,
            "min_ground_between_events_frames": int,
            "min_approach_frames": int,
            "refine_window_frames": int,
            "kinematics_vy_thr_body_per_s": _NUM,
            "kinematics_ay_min_body_per_s2": _NUM,
            "kinematics_strong_contact_suppress_thr": _NUM,
            "max_approach_sec": _NUM,
            "post_landing_margin_frames": int,
        },
        "walkline": {
            "prefer_3d_gravity": bool,
            "max_3d_gravity_roll_deg": _NUM,
            "ground_smooth_frames": int,
            "trail_spatial_smooth_iters": int,
            "persist_after_takeoff_sec": _NUM,
            "homography": {
                "max_corners": int,
                "quality_level": _NUM,
                "snow_quality_level": _NUM,
                "use_clahe": bool,
                "min_distance_px": _NUM,
                "bbox_mask_pad_ratio": _NUM,
                "snow_region_top_ratio": _NUM,
                "support_band_above_feet_ratio": _NUM,
                "two_layer_ransac": bool,
                "fallback_macro_speed_min_px": _NUM,
                "fallback_min_cos_align": _NUM,
                "duplicate_frame_diff_thr": _NUM,
                "scene_cut_diff_thr": _NUM,
                "fb_err_max_px": _NUM,
                "ransac_reproj_thr_px": _NUM,
                "min_inliers": int,
                "min_inlier_ratio": _NUM,
                "scale_min": _NUM,
                "scale_max": _NUM,
                "max_rot_deg_per_frame": _NUM,
                "max_persp_norm": _NUM,
            },
            "kalman": {
                "enabled": bool,
                "cam_process_std_px": _NUM,
                "cam_meas_std_px": _NUM,
                "cam_innovation_gate_sigma": _NUM,
                "max_bridge_gap_frames": int,
                "snow_y_process_std_px": _NUM,
                "snow_y_meas_std_px": _NUM,
                "trail_process_std_px": _NUM,
                "trail_meas_std_px": _NUM,
            },
        },
        "knee_angle": {
            "prefer_3d": bool,
            "smooth_window_frames": int,
            "pre_search_sec": _NUM,
            "post_margin_sec": _NUM,
            "peak_pre_window_sec": _NUM,
            "no_pop_max_deg": _NUM,
            "full_pop_min_deg": _NUM,
            "absorb_min_deg": _NUM,
            "ollie_stagger_diff_deg": _NUM,
            "ollie_phase_lag_sec": _NUM,
            "power_profile": {
                "explosive_max_t10_90_s": _NUM,
                "explosive_min_peak_vel_deg_s": _NUM,
                "explosive_burstiness_min": _NUM,
                "explosive_burstiness_max_t10_90_s": _NUM,
                "sustained_min_t10_90_s": _NUM,
                "sustained_burstiness_max": _NUM,
                "shape_only_explosive_burstiness_min": _NUM,
                "shape_only_explosive_conc30_min": _NUM,
                "shape_only_sustained_burstiness_max": _NUM,
                "shape_only_sustained_conc30_max": _NUM,
            },
        },
        "render": {
            "walkline_px_per_720": _NUM,
            "plumb_px_per_720": _NUM,
            "pip_enabled": bool,
            "pip_width_ratio": _NUM,
            "pip_height_ratio": _NUM,
            "chart_width_px": int,
            "chart_height_px": int,
        },
    },
    "m8_render": {
        "line_px_per_720": _NUM,
        "halo_extra_px": _NUM,
        "joint_radius_per_720": _NUM,
        "gem_alpha": _NUM,
        "crf": _NUM,
        "color": {
            "sdr": {
                "versions": list,
                "codec": str,
                "pix_fmt": str,
                "tag_primaries": str,
                "tag_trc": str,
                "tag_colorspace": str,
                "tag_range": str,
            },
            "hlg": {
                "versions": list,
                "main": _HDR_MAIN_SCHEMA,
                "sdr_share": _HDR_SHARE_SCHEMA,
            },
            "pq": {
                "versions": list,
                "main": _HDR_MAIN_SCHEMA,
                "sdr_share": _HDR_SHARE_SCHEMA,
            },
            "skeleton_on_hdr": {
                "white_signal": _NUM,
                "halo_floor_signal": _NUM,
            },
        },
    },
}

STYLE_SCHEMA: dict[str, Any] = {
    "skeleton": {
        "left": str,
        "right": str,
        "center": str,
        "halo": str,
        "halo_alpha": _NUM,
        "line_px_per_720": _NUM,
        "halo_extra_px": _NUM,
        "joint_radius_per_720": _NUM,
        "track_dot": str,
    },
    "hud": {
        "bg": str,
        "bg_alpha": _NUM,
        "text": str,
        "sub": str,
        "font": str,
        "radius_px": _NUM,
    },
    "takeoff": {
        "walkline": str,
        "walkline_lip": str,
        "plumb_line": str,
        "knee_left": str,
        "knee_right": str,
        "knee_mean": str,
        "velocity_fill": str,
        "grade_full": str,
        "grade_partial": str,
        "grade_none": str,
        "grade_absorb": str,
    },
}


def _load_json(path: Path) -> object:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required config file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_pipeline_config(doc: object) -> list[str]:
    """Validate configs/pipeline.json schema, unknown keys, and semantic invariants."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["pipeline.json root must be a JSON object"]

    _check_schema(
        doc,
        PIPELINE_SCHEMA,
        prefix="pipeline.json",
        errors=errors,
    )
    if errors:
        return errors

    m0 = doc["m0_preprocess"]
    if m0["target_fps"] <= 0:
        errors.append("m0_preprocess.target_fps must be > 0")
    if m0["short_side"] <= 0:
        errors.append("m0_preprocess.short_side must be > 0")

    m1 = doc["m1_track"]
    if m1["min_person_height_px"] <= 0:
        errors.append("m1_track.min_person_height_px must be > 0")
    w_dur = m1["lock"]["weight_duration"]
    if not (0.0 <= w_dur <= 1.0):
        errors.append(f"m1_track.lock.weight_duration out of [0, 1]: {w_dur}")

    m3f = doc["m3f_fusion"]
    if not (0.0 < m3f["bone_len_tolerance"] < 2.0):
        errors.append("m3f_fusion.bone_len_tolerance must be in (0, 2)")
    ra = m3f["rigid_align"]
    if ra["scale_min"] >= ra["scale_max"]:
        errors.append("m3f_fusion.rigid_align.scale_min must be < scale_max")

    m7 = doc["m7_takeoff"]
    ev = m7["event_detect"]
    if not (0.0 <= ev["contact_off_thr"] < ev["contact_on_thr"] <= 1.0):
        errors.append("m7_takeoff.event_detect requires 0 <= contact_off_thr < contact_on_thr <= 1")
    if not (ev["contact_on_thr"] <= ev["kinematics_strong_contact_suppress_thr"] <= 1.0):
        errors.append(
            "m7_takeoff.event_detect requires contact_on_thr <= kinematics_strong_contact_suppress_thr <= 1"
        )
    if ev["min_air_frames"] < 2:
        errors.append("m7_takeoff.event_detect.min_air_frames must be >= 2")
    if ev["min_ground_between_events_frames"] < 0:
        errors.append("m7_takeoff.event_detect.min_ground_between_events_frames must be >= 0")
    if ev["min_approach_frames"] < 0:
        errors.append("m7_takeoff.event_detect.min_approach_frames must be >= 0")
    if ev["max_approach_sec"] <= 0:
        errors.append("m7_takeoff.event_detect.max_approach_sec must be > 0")

    wl_h = m7["walkline"]["homography"]
    if wl_h["scale_min"] >= wl_h["scale_max"]:
        errors.append("m7_takeoff.walkline.homography.scale_min must be < scale_max")
    if wl_h["min_inliers"] < 4:
        errors.append("m7_takeoff.walkline.homography.min_inliers must be >= 4")

    ka = m7["knee_angle"]
    if not (0.0 < ka["no_pop_max_deg"] < ka["full_pop_min_deg"] <= 180.0):
        errors.append("m7_takeoff.knee_angle requires 0 < no_pop_max_deg < full_pop_min_deg <= 180")
    pp = ka["power_profile"]
    if pp["explosive_max_t10_90_s"] >= pp["sustained_min_t10_90_s"]:
        errors.append("m7_takeoff.knee_angle.power_profile requires explosive_max_t10_90_s < sustained_min_t10_90_s")

    return errors


def validate_joint_names(doc: object) -> list[str]:
    """Validate configs/joint_names.json matches SOMA 77 contract."""
    errors: list[str] = []
    if not isinstance(doc, list):
        return ["joint_names.json must be a JSON array"]
    if len(doc) != 77:
        errors.append(f"joint_names.json must contain 77 SOMA joints, got {len(doc)}")
    if len(set(doc)) != len(doc):
        errors.append("joint_names.json contains duplicate joint names")
    for required in ("Hips", "Head", "HeadEnd", "LeftFoot", "RightFoot"):
        if required not in doc:
            errors.append(f"joint_names.json missing required joint: {required}")
    return errors


def validate_style_config(doc: object) -> list[str]:
    """Validate configs/style.json color tokens, required sections, and unknown keys."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["style.json root must be a JSON object"]

    _check_schema(doc, STYLE_SCHEMA, prefix="style.json", errors=errors)
    for section_name, section in doc.items():
        if not isinstance(section, dict):
            continue
        for k, v in section.items():
            if isinstance(v, str) and v.startswith("#") and not HEX_COLOR_RE.match(v):
                errors.append(f"style.json invalid hex color at {section_name}.{k}: {v}")
    return errors


def validate_videos_example(doc: object) -> list[str]:
    """Validate configs/videos.example.json structure."""
    errors: list[str] = []
    if not isinstance(doc, dict):
        return ["videos.example.json root must be a JSON object"]
    videos = doc.get("videos")
    if not isinstance(videos, list) or not videos:
        return ["videos.example.json must contain a non-empty 'videos' list"]
    for idx, item in enumerate(videos):
        if not isinstance(item, dict) or not item.get("id") or not item.get("file"):
            errors.append(f"videos.example.json videos[{idx}] must define 'id' and 'file'")
    return errors


def main() -> int:
    checks = [
        ("pipeline.json", validate_pipeline_config),
        ("joint_names.json", validate_joint_names),
        ("style.json", validate_style_config),
        ("videos.example.json", validate_videos_example),
    ]
    failed = False
    for filename, fn in checks:
        path = CONFIGS_DIR / filename
        try:
            doc = _load_json(path)
            errs = fn(doc)
        except Exception as exc:
            errs = [f"Failed to read/parse {filename}: {exc}"]

        if errs:
            failed = True
            print(f"FAIL configs/{filename}:")
            for err in errs:
                print(f"  - {err}")
        else:
            print(f"OK   configs/{filename}")

    if failed:
        return 1
    print("\nAll Airtime configurations are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
