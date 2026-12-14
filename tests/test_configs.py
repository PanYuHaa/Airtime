"""Unit tests for Airtime configuration files and schema validator."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

from airtime import cfg, segments
from airtime.pipeline import m1_track

SCRIPT_PATH = cfg.REPO_ROOT / "scripts" / "validate_configs.py"


def _load_validator():
    spec = importlib.util.spec_from_file_location("validate_configs", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_validate_configs_script_passes() -> None:
    validator = _load_validator()
    assert validator.main() == 0


def test_cfg_check_setup_non_strict_passes() -> None:
    assert cfg.check_setup(strict=False) == []


def test_style_config_has_valid_sections() -> None:
    style = cfg.load_config("style.json")
    validator = _load_validator()
    assert validator.validate_style_config(style) == []


def test_validate_pipeline_config_rejects_bad_scale_range() -> None:
    validator = _load_validator()
    bad = copy.deepcopy(cfg.load_pipeline_config())
    bad["m3f_fusion"]["rigid_align"]["scale_min"] = 2.0
    bad["m3f_fusion"]["rigid_align"]["scale_max"] = 1.0
    errs = validator.validate_pipeline_config(bad)
    assert any("scale_min" in e for e in errs)


def test_validate_pipeline_config_rejects_bad_m7_takeoff_thresholds() -> None:
    validator = _load_validator()
    bad = copy.deepcopy(cfg.load_pipeline_config())
    bad["m7_takeoff"]["knee_angle"]["no_pop_max_deg"] = 30.0
    bad["m7_takeoff"]["knee_angle"]["full_pop_min_deg"] = 20.0
    errs = validator.validate_pipeline_config(bad)
    assert any("no_pop_max_deg" in e for e in errs)


def test_validate_pipeline_config_rejects_unknown_keys() -> None:
    validator = _load_validator()
    bad = copy.deepcopy(cfg.load_pipeline_config())
    bad["m1_track"]["typo_param"] = 123
    bad["unknown_top_section"] = {}
    errs = validator.validate_pipeline_config(bad)
    assert any("m1_track.typo_param" in e and "unknown key" in e for e in errs)
    assert any("unknown_top_section" in e and "unknown key" in e for e in errs)


def test_validate_style_config_rejects_unknown_keys() -> None:
    validator = _load_validator()
    bad = copy.deepcopy(cfg.load_config("style.json"))
    bad["skeleton"]["bogus_color"] = "#FFFFFF"
    errs = validator.validate_style_config(bad)
    assert any("skeleton.bogus_color" in e and "unknown key" in e for e in errs)


def test_cfg_require_and_error() -> None:
    assert cfg.require("m1_track", "sam2.checkpoint") == "sam2.1_hiera_large.pt"
    assert cfg.require("m3_gemx", "camera_policy.on_failure") == "fallback_static_untrusted"
    with pytest.raises(cfg.ConfigError, match="m1_track.nonexistent"):
        cfg.require("m1_track", "nonexistent")


def test_default_out_and_no_silent_sam2_fallback(tmp_path: Path, monkeypatch) -> None:
    assert cfg.default_out() == cfg.OUTPUT_DIR / "default"
    # 即使目录里放了旧版 small/tiny 权重，缺失配置指定的 checkpoint 时也绝不静默回退（A20）
    (tmp_path / "sam2_hiera_small.pt").write_bytes(b"legacy")
    (tmp_path / "sam2.1_hiera_tiny.pt").write_bytes(b"tiny")
    monkeypatch.setattr(cfg, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(cfg, "SAM2_CKPT", tmp_path / "sam2.1_hiera_large.pt")
    assert m1_track._find_sam2_ckpt() is None


def test_strict_check_setup_reports_missing_gemx_python(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(cfg, "GEMX_PYTHON", "")
    monkeypatch.setattr(cfg, "SAM2_CKPT", tmp_path / "missing.pt")
    probs = cfg.check_setup(strict=True)
    assert any("AIRTIME_GEMX_PYTHON" in p for p in probs)
    assert any("SAM2 权重文件" in p for p in probs)


def test_segments_split_and_demote() -> None:
    status = ["skeleton"] * 4 + ["none"] + ["skeleton"] * 15
    segs, demoted = segments.split_segments(status, min_frames=15)
    assert segs == [(5, 19)]
    assert demoted == [0, 1, 2, 3]
    assert status[:4] == ["track_only"] * 4


def _leaf_keys(obj: object, prefix: str = "") -> list[str]:
    out: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.startswith("_") or k.endswith("_说明"):
                continue
            p = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out.extend(_leaf_keys(v, p))
            else:
                out.append(p)
    return out


def test_pipeline_config_keys_are_consumed_by_code() -> None:
    """H02：校验 pipeline.json 与 style.json 中全部非注释配置键均在 src/airtime/ 中被读取。"""
    src_text = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted((cfg.REPO_ROOT / "src" / "airtime").rglob("*.py"))
    )
    for cfg_name in ("pipeline.json", "style.json"):
        doc = cfg.load_config(cfg_name, use_cache=False)
        missing: list[str] = []
        for full_path in _leaf_keys(doc):
            leaf = full_path.split(".")[-1]
            tokens = (f'"{leaf}"', f"'{leaf}'", f'.{leaf}"', f".{leaf}'")
            if not any(t in src_text for t in tokens):
                missing.append(f"{cfg_name}:{full_path}")
        assert missing == [], f"以下配置键未被代码读取: {missing}"
