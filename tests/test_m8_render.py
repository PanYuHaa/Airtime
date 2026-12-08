"""Unit tests for PR-5 (#10): M8 config-driven style, HDR/SDR commands, and 8-bit fake-HLG downgrade."""
from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np

from airtime.pipeline import m8_overlay


def test_load_render_spec_reads_pipeline_and_style() -> None:
    spec = m8_overlay.load_render_spec()
    assert spec["c_left"] == (255, 255, 255)
    assert spec["c_right"] == (188, 176, 167)  # #A7B0BC -> BGR
    assert spec["c_track"] == (10, 214, 255)   # #FFD60A -> BGR
    assert spec["halo_alpha"] == 0.38
    assert spec["hud_bg_alpha"] == 0.45
    assert spec["gem_alpha"] == 0.6


def test_sdr_and_hdr_ffmpeg_commands_include_color_tags(tmp_path: Path) -> None:
    spec = m8_overlay.load_render_spec()
    sdr_cmd = m8_overlay.build_sdr_encode_cmd(1080, 1920, 30.0, tmp_path / "overlay.mp4", spec)
    assert "-color_primaries" in sdr_cmd and "bt709" in sdr_cmd
    assert "-color_trc" in sdr_cmd and "-colorspace" in sdr_cmd

    hdr_cmd = m8_overlay.build_hdr_main_encode_cmd(1920, 1080, 30.0, tmp_path / "overlay.mp4", "hlg", spec)
    assert "libx265" in hdr_cmd and "yuv420p10le" in hdr_cmd and "hvc1" in hdr_cmd
    assert "arib-std-b67" in hdr_cmd and "bt2020" in hdr_cmd

    share_cmd = m8_overlay.build_hdr_to_sdr_share_cmd(
        tmp_path / "overlay.mp4", tmp_path / "overlay_sdr.mp4", "hlg", spec
    )
    vf_arg = share_cmd[share_cmd.index("-vf") + 1]
    assert "tonemap=tonemap=hable" in vf_arg and "npl=203" in vf_arg
    assert "bt709" in share_cmd and "12M" in share_cmd


def test_probe_color_downgrades_8bit_fake_hlg(monkeypatch, tmp_path: Path) -> None:
    fake_out = json.dumps({
        "streams": [{
            "color_transfer": "arib-std-b67",
            "color_primaries": "bt2020",
            "pix_fmt": "yuv420p",
            "bits_per_raw_sample": "8",
        }]
    })
    monkeypatch.setattr(
        m8_overlay.subprocess,
        "run",
        lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout=fake_out, stderr=""),
    )
    res = m8_overlay.probe_color(tmp_path / "fake_hlg.mov")
    assert res["tagged"] == "hlg"
    assert res["kind"] == "sdr"
    assert res["downgraded"] is True


def test_draw_frame_sdr_and_hdr16_render_right_side_and_hud() -> None:
    spec = m8_overlay.load_render_spec()
    fd = {
        "status": "skeleton",
        "joints": {
            "Chest": [100.0, 100.0],
            "RightShoulder": [120.0, 100.0],
            "RightArm": [150.0, 120.0],
        },
        "sources": {"Chest": "fused", "RightShoulder": "fused", "RightArm": "fused"},
    }
    img8 = np.full((240, 320, 3), 200, dtype=np.uint8)
    lines8 = m8_overlay.draw_frame_sdr(img8, fd, None, 10, 30.0, 2, 4, 3, spec)
    assert lines8 == 2

    img16 = np.full((240, 320, 3), 40000, dtype=np.uint16)
    lines16 = m8_overlay.draw_frame_hdr16(img16, fd, None, 10, 30.0, 2, 4, 3, spec)
    assert lines16 == 2
    assert img16.dtype == np.uint16
    assert int(img16.max()) > 55000  # white_signal=0.97 mapped into 16-bit range
