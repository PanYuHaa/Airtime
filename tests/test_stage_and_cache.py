"""Unit tests for PR-3 (#8): stage exit codes, B01/B02/B03/B07, C01-C04, D01-D02."""
from __future__ import annotations

import json
from pathlib import Path

from airtime import eval as airtime_eval
from airtime import run as airtime_run
from airtime import stage
from airtime.pipeline import m0_prep, m1_track, m2_pose2d, m3_gemx


def test_stage_finish_exit_codes_and_eval_ignores_failed_key(tmp_path: Path) -> None:
    res_ok = stage.StageResult()
    res_ok.record_ok("v1", {"frames": 10})
    assert stage.finish("demo", tmp_path, res_ok, require_nonempty=True) == 0
    doc = json.loads((tmp_path / "demo_stats.json").read_text(encoding="utf-8"))
    assert "v1" in doc and "_failed" not in doc

    res_fail = stage.StageResult()
    res_fail.record_ok("v1", {"frames": 10})
    res_fail.record_fail("v2", "boom")
    assert stage.finish("tracking", tmp_path, res_fail) == 1
    doc2 = json.loads((tmp_path / "tracking_stats.json").read_text(encoding="utf-8"))
    assert doc2["_failed"] == [{"video": "v2", "reason": "boom"}]
    # eval._discover_videos must ignore _failed
    assert airtime_eval._discover_videos(tmp_path) == ["v1"]


def test_b01_serialize_lost_runs_handles_3tuples() -> None:
    runs = [(10, 45, 5.97), (100, 140, 3.12)]
    out = m1_track._serialize_lost_runs(runs)
    assert out == [
        {"start": 10, "end": 45, "drift_ratio": 5.97},
        {"start": 100, "end": 140, "drift_ratio": 3.12},
    ]
    # Also ensure finish() serializes lost_runs and sam2 status cleanly
    res = m1_track.finish(
        "clip1",
        {"frames": 2},
        [None, None],
        ["none", "none"],
        ["none", "none"],
        [],
        {"method": "none"},
        False,
        0.0,
        lost_runs=runs,
        sam2_info={"status": "missing_ckpt", "reason": "not found", "filled": 0},
    )
    assert res["stats"]["sam2_lost_runs"] == out
    assert res["stats"]["sam2_status"]["status"] == "missing_ckpt"


def test_b07_compute_target_suspect() -> None:
    good_trk = [{"source": "detect"} for _ in range(8)] + [{"source": "sam2"} for _ in range(2)]
    ok = m2_pose2d.compute_target_suspect(0.75, good_trk, conf_thr=0.55, detect_pct_thr=20.0)
    assert ok["flag"] is False
    assert ok["detect_pct"] == 80.0
    assert ok["reasons"] == []

    bad_trk = [{"source": "detect"}] + [{"source": "sam2"} for _ in range(9)]
    bad = m2_pose2d.compute_target_suspect(0.42, bad_trk, conf_thr=0.55, detect_pct_thr=20.0)
    assert bad["flag"] is True
    assert bad["detect_pct"] == 10.0
    assert len(bad["reasons"]) == 2


def test_c02_single_video_manifest_never_silently_skipped(tmp_path: Path) -> None:
    vid_path = tmp_path / "new_clip.mp4"
    existing_cfg = {"videos": [{"id": "other", "file": "other.mp4", "camera": "tripod"}]}
    vid, manifest = airtime_run.build_single_video_manifest(vid_path, existing_cfg)
    assert vid == "new_clip"
    assert manifest["videos"] == [{"id": "new_clip", "file": "new_clip.mp4", "camera": "handheld"}]

    matched_cfg = {"videos": [{"id": "custom_id", "file": "new_clip.mp4", "camera": "tripod"}]}
    vid2, manifest2 = airtime_run.build_single_video_manifest(vid_path, matched_cfg)
    assert vid2 == "custom_id"
    assert manifest2["videos"][0]["camera"] == "tripod"


def test_d01_source_and_transcode_signatures(tmp_path: Path) -> None:
    f = tmp_path / "a.mp4"
    f.write_bytes(b"video-bytes-v1")
    s1 = m0_prep.compute_source_sig(f)
    f.write_bytes(b"video-bytes-v2-longer")
    s2 = m0_prep.compute_source_sig(f)
    assert s1 != s2

    t1 = m0_prep.compute_transcode_sig("scale=1080", 30, 1080)
    t2 = m0_prep.compute_transcode_sig("scale=720", 30, 720)
    assert t1 != t2


def test_b03_d02_chunk_tags_and_block_sig() -> None:
    chunks = m3_gemx.split_window_chunks(0, 407, fps=30.0, max_seg_sec=8.0, pad=10)
    assert len(chunks) == 2
    assert m3_gemx.window_block_tags(0, len(chunks)) == ["seg0_p0", "seg0_p1"]
    assert m3_gemx.window_block_tags(0, 1) == ["seg0"]

    sig1 = m3_gemx.compute_block_sig("c1", "t1", 0, 229, "background", "fallback_static_untrusted", 10)
    sig2 = m3_gemx.compute_block_sig("c1", "t2", 0, 229, "background", "fallback_static_untrusted", 10)
    assert sig1 != sig2
