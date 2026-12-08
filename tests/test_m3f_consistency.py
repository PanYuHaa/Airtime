"""Unit tests for PR-4 (#9): M3F quality gate ordering (B05), short-run demotion (B04), and D5-a rename (B06)."""
from __future__ import annotations

import inspect

from airtime.pipeline import m3f_fuse


def test_b04_resplit_and_demote_short_runs() -> None:
    # 模拟原本 32 帧连续 skeleton，质量门将第 20 帧降级后，右侧只剩 11 帧 (< 15)
    tracking = [{"i": k, "status": "skeleton"} for k in range(32)]
    tracking[20]["status"] = "track_only"
    tracking[20]["downgraded_from"] = "skeleton"
    tracking[20]["downgrade_reason"] = "bad_projection"

    new_segs, demoted = m3f_fuse.resplit_and_demote_short_runs(tracking, min_seg_frames=15)
    assert new_segs == [(0, 19)]
    assert demoted == list(range(21, 32))
    for k in range(21, 32):
        assert tracking[k]["status"] == "track_only"
        assert tracking[k]["downgraded_from"] == "skeleton"
        assert tracking[k]["downgrade_reason"] == "short_run_after_gate"
    # 原先质量门降级的第 20 帧原因保持不变
    assert tracking[20]["downgrade_reason"] == "bad_projection"


def test_b05_final_smooth_precedes_quality_gate() -> None:
    src = inspect.getsource(m3f_fuse.main)
    pos_fs = src.index("if fs_on:")
    pos_qg = src.index("if qg_on:")
    assert pos_fs < pos_qg, "final_smooth 必须在 quality_gate 之前执行"


def test_b06_d5_proj_bone_long_naming() -> None:
    src = inspect.getsource(m3f_fuse.main)
    assert '"proj_bone_long"' in src
    assert '"n_proj_bone_long"' in src
    assert '"proj_bone_long_frames"' in src
    assert '"n_bad_projection"' not in src
    assert '"bad_projection_frames"' not in src
