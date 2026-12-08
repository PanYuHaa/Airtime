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
        },
    },
    "m1_track": {
        "min_person_height_px": _NUM,
        "height_ref_width": int,
        "height_hysteresis": _NUM,
        "max_gap_sec": _NUM,
        "min_segment_frames": int,
        "assoc": {"cost_max": _NUM, "max_miss_frames": int},
        "sam2": {"enabled": bool, "model": str, "jpeg_quality": int, "short_side": int},
        "lock": {
            "edge_px": _NUM,
            "min_aspect": _NUM,
            "max_aspect": _NUM,
            "min_track_frames": int,
            "min_track_ratio": _NUM,
            "penalty_edge": _NUM,
            "penalty_short": _NUM,
            "weight_duration": _NUM,
            "sam2_supervise_sec": _NUM,
            "sam2_iou_min": _NUM,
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
        },
    },
    "m3_gemx": {
        "pad_frames": int,
        "max_segment_sec": _NUM,
        "camera_policy": {"tripod": str, "handheld": str, "on_failure": str},
    },
    "m3f_fusion": {
        "conf_min": _NUM,
        "max_dist_body_ratio": _NUM,
        "smooth_window_sec": _NUM,
        "long_lpf_sec": _NUM,
        "final_smooth": {"enabled": bool, "window_sec": _NUM},
        "light_smooth": {"enabled": bool, "window_frames": int},
        "jump_threshold_body_ratio": _NUM,
        "max_resid_gap_sec": _NUM,
        "window_overlap_sec": _NUM,
        "bone_len_tolerance": _NUM,
        "reliability": {
            "time_continuity_ratio": _NUM,
            "two_model_agree_ratio": _NUM,
            "gem_obs_conf_min": _NUM,
        },
        "quality_gate": {
            "enabled": bool,
            "max_bone_ratio": _NUM,
            "downgrade_to": str,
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
    # Legacy sections pending cleanup in #7 (A18)
    "m4_ski": dict,
    "m5_cog": dict,
    "m6_rotation": dict,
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
        "inferred_alpha": _NUM,
    },
    "accent": {"com": str, "axis": str, "ski": str, "spin_axis": str},
    "hud": {
        "bg": str,
        "bg_alpha": _NUM,
        "text": str,
        "sub": str,
        "font": str,
        "radius_px": _NUM,
    },
    "scene3d": {
        "background": str,
        "grid": str,
        "body": str,
        "body_right": str,
        "ski": str,
        "ski_edge": str,
    },
    "chart": {
        "line": str,
        "line2": str,
        "accent": str,
        "grid": str,
        "mark": str,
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
        optional_keys={"m4_ski", "m5_cog", "m6_rotation"},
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
