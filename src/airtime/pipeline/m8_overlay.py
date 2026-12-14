#!/usr/bin/env python3
"""
M8 骨架叠加视频渲染（全配置驱动 + HDR/SDR 色彩管理）

设计要点（E01–E04 / D1-a）：
  - 配色、描边透明度、线宽、关节点半径与 HUD 样式全部从 configs/style.json 读取
  - 编码与色彩分流策略全部从 configs/pipeline.json (m8_render) 读取
  - 输出帧率以 skeleton/<vid>.json 的 fps 为准（不依赖视频容器元数据）
  - 普通 SDR 源片 → overlay.mp4（8-bit H.264 + bt709 标签）
  - 10-bit HLG/PQ HDR 源片 → overlay.mp4（10-bit HEVC Main10 + bt2020/HLG 或 PQ 标签）
                          + overlay_sdr.mp4（zscale 线性化 → hable npl=203 → bt709 分享版）
  - 8-bit 伪 HLG（带 HLG 标签但位深 < 10bit）自动降级按 SDR 处理，避免偏色
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .. import cfg as CFG
from .. import stage as STG
from ..takeoff_viz import (
    TextRenderer,
    WalklineTracker,
    draw_takeoff_pip_panel,
    draw_walkline_and_plumb,
    load_style_config,
)

# SOMA 骨骼连线（26 关节，与 skeleton.json 的 joint_names 一致）
BONES: list[tuple[str, str, str]] = [
    ("Hips", "Spine1", "center"), ("Spine1", "Spine2", "center"),
    ("Spine2", "Chest", "center"), ("Chest", "Neck1", "center"),
    ("Neck1", "Neck2", "center"), ("Neck2", "Head", "center"),
    ("Head", "HeadEnd", "center"),
    ("Chest", "LeftShoulder", "center"),
    ("Chest", "RightShoulder", "center"),
    ("LeftShoulder", "LeftArm", "left"), ("LeftArm", "LeftForeArm", "left"),
    ("LeftForeArm", "LeftHand", "left"),
    ("RightShoulder", "RightArm", "right"),
    ("RightArm", "RightForeArm", "right"),
    ("RightForeArm", "RightHand", "right"),
    ("Hips", "LeftLeg", "left"), ("Hips", "RightLeg", "right"),
    ("LeftLeg", "LeftShin", "left"), ("LeftShin", "LeftFoot", "left"),
    ("LeftFoot", "LeftToeBase", "left"),
    ("LeftToeBase", "LeftToeEnd", "left"),
    ("RightLeg", "RightShin", "right"), ("RightShin", "RightFoot", "right"),
    ("RightFoot", "RightToeBase", "right"),
    ("RightToeBase", "RightToeEnd", "right"),
]

JOINT_SIDE: dict[str, str] = {}
for _a, _b, _side in BONES:
    JOINT_SIDE.setdefault(_a, _side)
    JOINT_SIDE[_b] = _side
DRAW_JOINTS: list[str] = sorted(JOINT_SIDE.keys())

STYLE_REF_H = 720.0


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """将 #RRGGBB 转换为 OpenCV BGR 元组。"""
    s = hex_color.lstrip("#")
    return (int(s[4:6], 16), int(s[2:4], 16), int(s[0:2], 16))


def blend_color(base: tuple[int, int, int], alpha: float, bg: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple(int(round(c * alpha + b * (1.0 - alpha))) for c, b in zip(base, bg))


def load_render_spec() -> dict[str, Any]:
    """从 configs/pipeline.json 与 configs/style.json 加载完整渲染配置（零硬编码）。"""
    m8 = CFG.require("m8_render")
    style_skel = CFG.require("skeleton", config_name="style.json")
    style_hud = CFG.require("hud", config_name="style.json")
    return {
        "c_left": hex_to_bgr(style_skel["left"]),
        "c_right": hex_to_bgr(style_skel["right"]),
        "c_center": hex_to_bgr(style_skel["center"]),
        "c_halo": hex_to_bgr(style_skel["halo"]),
        "c_track": hex_to_bgr(style_skel["track_dot"]),
        "halo_alpha": float(style_skel["halo_alpha"]),
        "line_px_per_720": float(style_skel["line_px_per_720"]),
        "halo_extra_px": float(style_skel["halo_extra_px"]),
        "joint_radius_per_720": float(style_skel["joint_radius_per_720"]),
        "m8_line_px_per_720": float(m8["line_px_per_720"]),
        "m8_halo_extra_px": float(m8["halo_extra_px"]),
        "m8_joint_radius_per_720": float(m8["joint_radius_per_720"]),
        "gem_alpha": float(m8["gem_alpha"]),
        "crf": int(m8["crf"]),
        "color": m8["color"],
        "hud_bg": hex_to_bgr(style_hud["bg"]),
        "hud_bg_alpha": float(style_hud["bg_alpha"]),
        "hud_text": hex_to_bgr(style_hud["text"]),
        "hud_sub": hex_to_bgr(style_hud["sub"]),
        "hud_font": str(style_hud["font"]),
        "hud_radius_px": int(round(float(style_hud["radius_px"]))),
    }


def probe_color(video: Path) -> dict[str, Any]:
    """探测源片色彩类型与位深；8-bit 伪 HLG/PQ 自动按 SDR 处理。"""
    r = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries",
            "stream=color_transfer,color_primaries,color_space,pix_fmt,bits_per_raw_sample",
            "-of", "json", str(video),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        s = json.loads(r.stdout)["streams"][0]
    except Exception:
        return {
            "kind": "sdr", "transfer": None, "primaries": None, "pix_fmt": None,
            "tagged": "sdr", "bitdepth": 8, "downgraded": False, "reason": "",
        }

    tr = (s.get("color_transfer") or "").strip()
    pr = (s.get("color_primaries") or "").strip()
    pf = (s.get("pix_fmt") or "").strip()
    tagged = "hlg" if tr == "arib-std-b67" else ("pq" if tr == "smpte2084" else "sdr")

    bitdepth = 8
    for d in (16, 12, 10):
        if str(d) in pf:
            bitdepth = d
            break
    else:
        try:
            b = int(s.get("bits_per_raw_sample") or 0)
            if b >= 10:
                bitdepth = b
        except Exception:
            pass

    kind = tagged
    downgraded = False
    reason = ""
    if tagged != "sdr" and bitdepth < 10:
        kind = "sdr"
        downgraded = True
        reason = f"源片标了 {tagged.upper()} 但只有 {bitdepth} 位（{pf}），按 SDR 处理"
    return {
        "kind": kind, "transfer": tr, "primaries": pr, "pix_fmt": pf,
        "tagged": tagged, "bitdepth": bitdepth, "downgraded": downgraded, "reason": reason,
    }


def _side_color(side: str, spec: dict[str, Any]) -> tuple[int, int, int]:
    if side == "right":
        return spec["c_right"]
    if side == "center":
        return spec["c_center"]
    return spec["c_left"]


def _draw_rounded_pill(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    radius: int,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """在图像局部 ROI 上绘制半透明圆角 HUD 背景胶囊。"""
    h, w = img.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    rw, rh = x1 - x0, y1 - y0
    rad = max(0, min(radius, rw // 2, rh // 2))
    mask = np.zeros((rh, rw), dtype=np.uint8)
    if rad > 0:
        cv2.rectangle(mask, (rad, 0), (rw - rad, rh), 255, -1)
        cv2.rectangle(mask, (0, rad), (rw, rh - rad), 255, -1)
        for cx, cy in ((rad, rad), (rw - rad, rad), (rad, rh - rad), (rw - rad, rh - rad)):
            cv2.circle(mask, (cx, cy), rad, 255, -1)
    else:
        mask[:] = 255
    m = mask > 0
    overlay = roi.copy()
    overlay[m] = color
    blended = cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0)
    roi[m] = blended[m]


def _draw_hud_8bit(img: np.ndarray, k: int, fps: float, st: str, spec: dict[str, Any]) -> None:
    st_name = {"skeleton": "SKELETON", "track_only": "TRACK", "none": "NONE"}.get(st, "?")
    primary = f"F{k}  {k / fps:.2f}s"
    secondary = st_name
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.68
    (pw, ph), _ = cv2.getTextSize(primary, font, scale, 1)
    (sw, _), _ = cv2.getTextSize(secondary, font, scale, 1)
    pad_x, pad_y, gap = 12, 8, 12
    x0, y0 = 10, 10
    x1 = x0 + pad_x * 2 + pw + gap + sw
    y1 = y0 + pad_y * 2 + ph
    _draw_rounded_pill(
        img, x0, y0, x1, y1, spec["hud_radius_px"], spec["hud_bg"], spec["hud_bg_alpha"]
    )
    ty = y0 + pad_y + ph
    cv2.putText(img, primary, (x0 + pad_x, ty), font, scale, spec["hud_text"], 1, cv2.LINE_AA)
    cv2.putText(
        img, secondary, (x0 + pad_x + pw + gap, ty), font, scale, spec["hud_sub"], 1, cv2.LINE_AA
    )


def draw_frame_sdr(
    img: np.ndarray,
    fd: dict[str, Any],
    trk_frame: dict[str, Any] | None,
    k: int,
    fps: float,
    lw: int,
    lw_halo: int,
    jr: int,
    spec: dict[str, Any],
) -> int:
    """在 8-bit BGR 帧上绘制符合 style.json 规范的骨架与 HUD。"""
    st = fd.get("status", "none")
    n_lines = 0
    c_halo = spec["c_halo"]
    halo_alpha = spec["halo_alpha"]
    gem_alpha = spec["gem_alpha"]

    if st == "skeleton" and fd.get("joints"):
        joints = fd["joints"]
        sources = fd.get("sources") or {}

        # 1) 半透明描边（按 style.json skeleton.halo_alpha 混合，仅在绘制区域混合）
        halo_layer = img.copy()
        halo_mask = np.zeros(img.shape[:2], dtype=np.uint8)
        for ja, jb, _ in BONES:
            pa, pb = joints.get(ja), joints.get(jb)
            if pa is None or pb is None:
                continue
            p1, p2 = (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1]))
            cv2.line(halo_layer, p1, p2, c_halo, lw_halo, cv2.LINE_AA)
            cv2.line(halo_mask, p1, p2, 255, lw_halo, cv2.LINE_AA)
        for jn in DRAW_JOINTS:
            p = joints.get(jn)
            if p is None:
                continue
            pt = (int(p[0]), int(p[1]))
            cv2.circle(halo_layer, pt, jr, c_halo, -1, cv2.LINE_AA)
            cv2.circle(halo_mask, pt, jr, 255, -1, cv2.LINE_AA)
        m = halo_mask > 0
        if m.any():
            blended = cv2.addWeighted(halo_layer, halo_alpha, img, 1.0 - halo_alpha, 0)
            img[m] = blended[m]

        # 2) 骨骼主线（左/右/中按 style.json 区分，纯 GEM 段用 gem_alpha 局部 ROI 混合）
        for ja, jb, side in BONES:
            pa, pb = joints.get(ja), joints.get(jb)
            if pa is None or pb is None:
                continue
            both_gem = sources.get(ja) == "gem" and sources.get(jb) == "gem"
            base = _side_color(side, spec)
            x1, y1 = int(pa[0]), int(pa[1])
            x2, y2 = int(pb[0]), int(pb[1])
            if both_gem:
                pad = lw + 4
                rx0 = max(0, min(x1, x2) - pad)
                ry0 = max(0, min(y1, y2) - pad)
                rx1 = min(img.shape[1], max(x1, x2) + pad)
                ry1 = min(img.shape[0], max(y1, y2) + pad)
                if rx1 <= rx0 or ry1 <= ry0:
                    continue
                roi = img[ry0:ry1, rx0:rx1]
                tmp_roi = roi.copy()
                cv2.line(tmp_roi, (x1 - rx0, y1 - ry0), (x2 - rx0, y2 - ry0), base, lw, cv2.LINE_AA)
                cv2.addWeighted(tmp_roi, gem_alpha, roi, 1.0 - gem_alpha, 0, roi)
            else:
                cv2.line(img, (x1, y1), (x2, y2), base, lw, cv2.LINE_AA)
            n_lines += 1

        # 3) 关节点（左右侧按 style.json 区分，gem 来源按 gem_alpha 柔化）
        for jn in DRAW_JOINTS:
            p = joints.get(jn)
            if p is None:
                continue
            base = _side_color(JOINT_SIDE[jn], spec)
            src = sources.get(jn, "gem")
            col = base if src == "fused" else blend_color(base, gem_alpha, c_halo)
            cv2.circle(img, (int(p[0]), int(p[1])), max(1, jr - 1), col, -1, cv2.LINE_AA)

    elif st == "track_only":
        b = (trk_frame or {}).get("bbox") if isinstance(trk_frame, dict) else None
        if b and len(b) == 4:
            cx = int((b[0] + b[2]) / 2)
            cy = int((b[1] + b[3]) / 2)
            r_dot = max(3, jr)
            cv2.circle(img, (cx, cy), r_dot + 1, c_halo, -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), r_dot, spec["c_track"], -1, cv2.LINE_AA)

    _draw_hud_8bit(img, k, fps, st, spec)
    return n_lines


def draw_frame_hdr16(
    img16: np.ndarray,
    fd: dict[str, Any],
    trk_frame: dict[str, Any] | None,
    k: int,
    fps: float,
    lw: int,
    lw_halo: int,
    jr: int,
    spec: dict[str, Any],
) -> int:
    """在 16-bit BGR HDR 帧上通过 8-bit 掩码层按配置信号值范围合成骨架与 HUD。"""
    h, w = img16.shape[:2]
    layer = np.zeros((h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    st = fd.get("status", "none")
    n_lines = 0
    gem_alpha = spec["gem_alpha"]

    if st == "skeleton" and fd.get("joints"):
        joints = fd["joints"]
        sources = fd.get("sources") or {}

        for ja, jb, _ in BONES:
            pa, pb = joints.get(ja), joints.get(jb)
            if pa is None or pb is None:
                continue
            p1, p2 = (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1]))
            cv2.line(layer, p1, p2, (1, 1, 1), lw_halo, cv2.LINE_AA)
            cv2.line(mask, p1, p2, 255, lw_halo, cv2.LINE_AA)

        for ja, jb, side in BONES:
            pa, pb = joints.get(ja), joints.get(jb)
            if pa is None or pb is None:
                continue
            base = _side_color(side, spec)
            both_gem = sources.get(ja) == "gem" and sources.get(jb) == "gem"
            col = blend_color(base, gem_alpha, (40, 40, 40)) if both_gem else base
            p1, p2 = (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1]))
            cv2.line(layer, p1, p2, col, lw, cv2.LINE_AA)
            cv2.line(mask, p1, p2, 255, lw, cv2.LINE_AA)
            n_lines += 1

        for jn in DRAW_JOINTS:
            p = joints.get(jn)
            if p is None:
                continue
            base = _side_color(JOINT_SIDE[jn], spec)
            src = sources.get(jn, "gem")
            col = base if src == "fused" else blend_color(base, gem_alpha, (40, 40, 40))
            pt = (int(p[0]), int(p[1]))
            cv2.circle(layer, pt, jr, col, -1, cv2.LINE_AA)
            cv2.circle(mask, pt, jr, 255, -1, cv2.LINE_AA)

    elif st == "track_only":
        b = (trk_frame or {}).get("bbox") if isinstance(trk_frame, dict) else None
        if b and len(b) == 4:
            cx = int((b[0] + b[2]) / 2)
            cy = int((b[1] + b[3]) / 2)
            r_dot = max(3, jr)
            cv2.circle(layer, (cx, cy), r_dot + 1, (1, 1, 1), -1, cv2.LINE_AA)
            cv2.circle(layer, (cx, cy), r_dot, spec["c_track"], -1, cv2.LINE_AA)
            cv2.circle(mask, (cx, cy), r_dot + 1, 255, -1, cv2.LINE_AA)

    # HUD 绘制到掩码层
    st_name = {"skeleton": "SKELETON", "track_only": "TRACK", "none": "NONE"}.get(st, "?")
    hud_txt = f"F{k}  {k / fps:.2f}s  {st_name}"
    cv2.putText(layer, hud_txt, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.70, (1, 1, 1), 4, cv2.LINE_AA)
    cv2.putText(layer, hud_txt, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.70, spec["hud_text"], 1, cv2.LINE_AA)
    cv2.putText(mask, hud_txt, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.70, 255, 5, cv2.LINE_AA)

    m = mask > 0
    if m.any():
        hdr_sig = spec["color"]["skeleton_on_hdr"]
        white = float(hdr_sig["white_signal"])
        floor = float(hdr_sig["halo_floor_signal"])
        base = layer.astype(np.float32) / 255.0
        sig = np.clip(base * (white - floor) + floor, 0.0, 1.0)
        sig16 = (sig * 65535.0).clip(0, 65535).astype(np.uint16)
        img16[m] = sig16[m]
    return n_lines


def build_sdr_encode_cmd(
    W: int,
    H: int,
    fps: float,
    dst: Path,
    spec: dict[str, Any],
) -> list[str]:
    sc = spec["color"]["sdr"]
    return [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", str(sc["codec"]), "-preset", "medium", "-crf", str(spec["crf"]),
        "-pix_fmt", str(sc["pix_fmt"]),
        "-color_primaries", str(sc["tag_primaries"]),
        "-color_trc", str(sc["tag_trc"]),
        "-colorspace", str(sc["tag_colorspace"]),
        "-color_range", str(sc["tag_range"]),
        "-movflags", "+faststart", "-an", str(dst),
    ]


def build_hdr_main_encode_cmd(
    W: int,
    H: int,
    fps: float,
    dst: Path,
    kind: str,
    spec: dict[str, Any],
) -> list[str]:
    mc = spec["color"][kind]["main"]
    prim = str(mc["tag_primaries"])
    trc = str(mc["tag_trc"])
    cm = str(mc["tag_colorspace"])
    rng = str(mc["tag_range"])
    x265_range = "limited" if rng == "tv" else "full"
    return [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", str(mc["codec"]),
        "-pix_fmt", str(mc["pix_fmt"]),
        "-tag:v", str(mc["tag"]),
        "-crf", str(mc["crf"]),
        "-preset", str(mc["preset"]),
        "-x265-params", f"colorprim={prim}:transfer={trc}:colormatrix={cm}:range={x265_range}",
        "-color_primaries", prim,
        "-color_trc", trc,
        "-colorspace", cm,
        "-color_range", rng,
        "-movflags", "+faststart", "-an", str(dst),
    ]


def build_hdr_to_sdr_share_cmd(
    hdr_main: Path,
    dst: Path,
    kind: str,
    spec: dict[str, Any],
) -> list[str]:
    mc = spec["color"][kind]["main"]
    sh = spec["color"][kind]["sdr_share"]
    in_trc = str(mc["tag_trc"])
    npl = sh["npl"]
    tonemap = str(sh["tonemap"])
    pix_fmt = str(sh["pix_fmt"])
    vf = (
        f"zscale=tin={in_trc}:t=linear:npl={npl},format=gbrpf32le,"
        f"zscale=p={sh['tag_primaries']},tonemap=tonemap={tonemap}:desat=0,"
        f"zscale=t={sh['tag_trc']}:m={sh['tag_colorspace']}:r={sh['tag_range']},"
        f"format={pix_fmt}"
    )
    return [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(hdr_main),
        "-vf", vf,
        "-c:v", str(sh["codec"]), "-preset", "medium",
        "-crf", str(sh["crf"]),
        "-maxrate", str(sh["maxrate"]), "-bufsize", str(sh["bufsize"]),
        "-pix_fmt", pix_fmt,
        "-color_primaries", str(sh["tag_primaries"]),
        "-color_trc", str(sh["tag_trc"]),
        "-colorspace", str(sh["tag_colorspace"]),
        "-color_range", str(sh["tag_range"]),
        "-movflags", "+faststart", "-an", str(dst),
    ]


def _probe_nb_frames(path: Path) -> int:
    r = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=nb_frames", "-of", "csv=p=0", str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(r.stdout.strip())
    except Exception:
        return -1


def _resolve_source_video(meta: dict[str, Any], videos_dir: Path | None) -> Path | None:
    sp = meta.get("source_path")
    if sp:
        p = Path(sp)
        if p.is_file():
            return p
    fname = meta.get("file")
    if fname and videos_dir is not None:
        p = videos_dir / fname
        if p.is_file():
            return p
    if fname:
        p = CFG.DATA_DIR / "videos" / fname
        if p.is_file():
            return p
    return None


def _composite_bgr8_onto_hdr16(
    img16: np.ndarray,
    overlay8: np.ndarray,
    diff_mask: np.ndarray,
    spec: dict[str, Any],
) -> None:
    """将 8-bit 叠加层变化像素按 skeleton_on_hdr 信号值范围合成到 16-bit HDR 帧。"""
    if not diff_mask.any():
        return
    hdr_sig = spec["color"]["skeleton_on_hdr"]
    white = float(hdr_sig["white_signal"])
    floor = float(hdr_sig["halo_floor_signal"])
    base = overlay8.astype(np.float32) / 255.0
    sig = np.clip(base * (white - floor) + floor, 0.0, 1.0)
    sig16 = (sig * 65535.0).clip(0, 65535).astype(np.uint16)
    img16[diff_mask] = sig16[diff_mask]


def _render_sdr_video(
    clip: Path,
    dst: Path,
    frames_data: list[dict[str, Any]],
    tracking: list[dict[str, Any]],
    W: int,
    H: int,
    fps: float,
    lw: int,
    lw_halo: int,
    jr: int,
    spec: dict[str, Any],
    *,
    analysis_doc: dict[str, Any] | None = None,
    walkline_tracker: WalklineTracker | None = None,
    analysis_render_cfg: dict[str, Any] | None = None,
    style_cfg: dict[str, Any] | None = None,
    text_renderer: TextRenderer | None = None,
) -> tuple[bool, int, int, str]:
    cap = cv2.VideoCapture(str(clip))
    cmd = build_sdr_encode_cmd(W, H, fps, dst, spec)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    n_skel_drawn = 0
    n_lines_drawn = 0
    try:
        for k, fd in enumerate(frames_data):
            ok, img = cap.read()
            if not ok or img is None:
                break
            # 先画雪面走线与髋垂线（位于骨架之下，避免遮挡肢体）
            if walkline_tracker is not None:
                wl_state = walkline_tracker.step(k, W, H)
                draw_walkline_and_plumb(img, wl_state, style_cfg=style_cfg, render_cfg=analysis_render_cfg)
            trk_f = tracking[k] if k < len(tracking) else None
            n_lines_drawn += draw_frame_sdr(img, fd, trk_f, k, fps, lw, lw_halo, jr, spec)
            if fd.get("status") == "skeleton" and fd.get("joints"):
                n_skel_drawn += 1
            # 右下角同步起跳曲线与分级画中画
            if analysis_doc is not None and text_renderer is not None:
                draw_takeoff_pip_panel(img, analysis_doc, k, text_renderer, style_cfg=style_cfg)
            assert proc.stdin is not None
            proc.stdin.write(img.tobytes())
    except BrokenPipeError:
        pass
    finally:
        cap.release()
        if proc.stdin is not None:
            proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="replace")[-300:] if proc.stderr else ""
    proc.wait()
    return proc.returncode == 0, n_skel_drawn, n_lines_drawn, err


def _render_hdr_video(
    src_video: Path,
    dst_dir: Path,
    kind: str,
    frames_data: list[dict[str, Any]],
    tracking: list[dict[str, Any]],
    W: int,
    H: int,
    fps: float,
    lw: int,
    lw_halo: int,
    jr: int,
    spec: dict[str, Any],
    *,
    analysis_doc: dict[str, Any] | None = None,
    walkline_tracker: WalklineTracker | None = None,
    analysis_render_cfg: dict[str, Any] | None = None,
    style_cfg: dict[str, Any] | None = None,
    text_renderer: TextRenderer | None = None,
) -> tuple[bool, list[str], int, int, str]:
    """流式 16-bit 解码原片 → 合成 HDR 走线/骨架/画中画 → 写 overlay.mp4，再转 overlay_sdr.mp4。"""
    versions_cfg = spec["color"][kind]["versions"]
    main_name = versions_cfg[0]
    share_name = versions_cfg[1] if len(versions_cfg) > 1 else None
    main_dst = dst_dir / main_name

    vf_dec = f"scale={W}:{H}:flags=lanczos,fps={fps},format=rgb48le"
    dec = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-i", str(src_video),
            "-vf", vf_dec, "-fps_mode", "cfr",
            "-f", "rawvideo", "-pix_fmt", "rgb48le", "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    enc = subprocess.Popen(
        build_hdr_main_encode_cmd(W, H, fps, main_dst, kind, spec),
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    frame_bytes = W * H * 6
    n_skel_drawn = 0
    n_lines_drawn = 0
    written = 0
    try:
        assert dec.stdout is not None and enc.stdin is not None
        for k, fd in enumerate(frames_data):
            buf = dec.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            arr_rgb = np.frombuffer(buf, dtype=np.uint16).reshape(H, W, 3)
            img16 = arr_rgb[:, :, ::-1].copy()
            # 1) 雪面走线与髋垂线（位于骨架之下）
            if walkline_tracker is not None:
                base8 = (img16 >> 8).astype(np.uint8)
                wl_layer = base8.copy()
                wl_state = walkline_tracker.step(k, W, H)
                draw_walkline_and_plumb(wl_layer, wl_state, style_cfg=style_cfg, render_cfg=analysis_render_cfg)
                _composite_bgr8_onto_hdr16(img16, wl_layer, np.any(wl_layer != base8, axis=2), spec)
            # 2) 骨架与 HUD
            trk_f = tracking[k] if k < len(tracking) else None
            n_lines_drawn += draw_frame_hdr16(img16, fd, trk_f, k, fps, lw, lw_halo, jr, spec)
            if fd.get("status") == "skeleton" and fd.get("joints"):
                n_skel_drawn += 1
            # 3) 右下角同步起跳曲线画中画
            if analysis_doc is not None and text_renderer is not None:
                base8 = (img16 >> 8).astype(np.uint8)
                pip_layer = base8.copy()
                draw_takeoff_pip_panel(pip_layer, analysis_doc, k, text_renderer, style_cfg=style_cfg)
                _composite_bgr8_onto_hdr16(img16, pip_layer, np.any(pip_layer != base8, axis=2), spec)
            enc.stdin.write(img16[:, :, ::-1].tobytes())
            written += 1
    except BrokenPipeError:
        pass
    finally:
        if dec.stdout is not None:
            dec.stdout.close()
        if enc.stdin is not None:
            enc.stdin.close()

    dec_err = dec.stderr.read().decode("utf-8", errors="replace")[-200:] if dec.stderr else ""
    enc_err = enc.stderr.read().decode("utf-8", errors="replace")[-200:] if enc.stderr else ""
    dec.wait()
    enc.wait()

    if enc.returncode != 0:
        return False, [], n_skel_drawn, n_lines_drawn, f"HDR 编码失败: {enc_err or dec_err}"
    if written != len(frames_data):
        return (
            False,
            [main_name],
            n_skel_drawn,
            n_lines_drawn,
            f"HDR 解码帧数不匹配: 仅写出 {written}/{len(frames_data)} 帧",
        )

    produced = [main_name]
    if share_name:
        share_dst = dst_dir / share_name
        r2 = subprocess.run(
            build_hdr_to_sdr_share_cmd(main_dst, share_dst, kind, spec),
            capture_output=True,
            text=True,
            check=False,
        )
        if r2.returncode != 0:
            return (
                False,
                produced,
                n_skel_drawn,
                n_lines_drawn,
                f"SDR 分享版转码失败: {r2.stderr[-250:]}",
            )
        produced.append(share_name)

    return True, produced, n_skel_drawn, n_lines_drawn, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default="")
    ap.add_argument("--out", default=str(CFG.default_out()))
    ap.add_argument("--videos", default="", help="原始源视频目录（HDR 渲染需读原片；缺省使用 meta.source_path）")
    ap.add_argument("--only", default="")
    ap.add_argument("--no-analysis", action="store_true", help="关闭 M7 雪面走线与起跳曲线画中画叠加")
    a = ap.parse_args()
    if not a.pkg:
        a.pkg = a.out

    spec = load_render_spec()
    style_cfg = load_style_config()
    text_renderer = TextRenderer()
    pkg = Path(a.pkg)
    out = Path(a.out)
    videos_dir = Path(a.videos).expanduser().resolve() if a.videos else None
    (out / "render").mkdir(parents=True, exist_ok=True)

    index_p = pkg / "index.json"
    if not index_p.is_file():
        print(f"  x 缺少 {index_p}")
        return 1
    index = json.load(open(index_p, encoding="utf-8"))
    only = [x for x in a.only.split(",") if x]

    stage_res = STG.StageResult()

    for vid in sorted(index):
        if only and vid not in only:
            continue

        _t_vid = time.time()
        meta = index[vid]
        skel_p = out / "skeleton" / f"{vid}.json"
        if not skel_p.exists():
            skel_p = pkg / "skeleton" / f"{vid}.json"
        trk_p = out / "tracking" / f"{vid}.json"
        if not trk_p.exists():
            trk_p = pkg / "tracking" / f"{vid}.json"
        clip = pkg / "clips" / f"{vid}.mp4"

        if not (skel_p.exists() and trk_p.exists() and clip.exists()):
            print(f"  x {vid}: 缺输入")
            stage_res.record_fail(vid, "缺少 skeleton / tracking / clip 输入")
            continue

        skel = json.load(open(skel_p, encoding="utf-8"))
        tracking = json.load(open(trk_p, encoding="utf-8"))
        frames_data = skel["frames_data"]
        n = len(frames_data)
        # E04：帧率以 skeleton.json 为准，而非视频容器元数据
        fps = float(skel["fps"])
        if meta.get("output_size"):
            W, H = [int(x) for x in meta["output_size"]]
        else:
            _cap_sz = cv2.VideoCapture(str(clip))
            W = int(_cap_sz.get(cv2.CAP_PROP_FRAME_WIDTH))
            H = int(_cap_sz.get(cv2.CAP_PROP_FRAME_HEIGHT))
            _cap_sz.release()

        analysis_p = out / "analysis" / f"{vid}.json"
        analysis_doc = None
        walkline_tracker = None
        analysis_render_cfg = None
        if not a.no_analysis and analysis_p.is_file():
            analysis_doc = json.load(open(analysis_p, encoding="utf-8"))
            walkline_tracker = WalklineTracker(analysis_doc)
            analysis_render_cfg = (analysis_doc.get("config") or {}).get("render", {})

        lw = max(2, int(round(spec["line_px_per_720"] * H / STYLE_REF_H)))
        lw_halo = lw + max(2, int(round(spec["halo_extra_px"] * H / STYLE_REF_H)))
        jr = max(2, int(round(spec["joint_radius_per_720"] * H / STYLE_REF_H)))

        src_video = _resolve_source_video(meta, videos_dir)
        color_info = (
            probe_color(src_video)
            if src_video is not None
            else {
                "kind": "sdr", "transfer": None, "primaries": None, "pix_fmt": None,
                "tagged": "sdr", "bitdepth": 8, "downgraded": False, "reason": "",
            }
        )
        kind = color_info["kind"]
        dst_dir = out / "render" / vid
        dst_dir.mkdir(parents=True, exist_ok=True)

        if kind in ("hlg", "pq") and src_video is not None:
            ok, versions, n_skel_drawn, n_lines_drawn, err = _render_hdr_video(
                src_video, dst_dir, kind, frames_data, tracking, W, H, fps, lw, lw_halo, jr, spec,
                analysis_doc=analysis_doc,
                walkline_tracker=walkline_tracker,
                analysis_render_cfg=analysis_render_cfg,
                style_cfg=style_cfg,
                text_renderer=text_renderer,
            )
        else:
            sdr_name = spec["color"]["sdr"]["versions"][0]
            ok, n_skel_drawn, n_lines_drawn, err = _render_sdr_video(
                clip, dst_dir / sdr_name, frames_data, tracking, W, H, fps, lw, lw_halo, jr, spec,
                analysis_doc=analysis_doc,
                walkline_tracker=walkline_tracker,
                analysis_render_cfg=analysis_render_cfg,
                style_cfg=style_cfg,
                text_renderer=text_renderer,
            )
            versions = [sdr_name] if ok else []

        if not ok:
            print(f"  x {vid}: {err}")
            stage_res.record_fail(vid, err)
            continue

        # 完整性自检：核对每个输出文件的帧数是否与 skeleton.json 一致
        trunc_errs: list[str] = []
        outputs_mb: dict[str, float] = {}
        for fname in versions:
            p = dst_dir / fname
            if not p.is_file():
                trunc_errs.append(f"{fname} 不存在")
                continue
            got = _probe_nb_frames(p)
            if got >= 0 and got != n:
                trunc_errs.append(f"{fname} 帧数截断 ({got}/{n})")
            outputs_mb[fname] = round(p.stat().st_size / 1024**2, 1)

        if trunc_errs:
            msg = "; ".join(trunc_errs)
            print(f"  x {vid}: {msg}")
            stage_res.record_fail(vid, msg)
            continue

        sz_str = ", ".join(f"{k_} {v_}MB" for k_, v_ in outputs_mb.items())
        print(
            f"  ✓ {vid}: {n_skel_drawn}/{n} 帧骨架, {n_lines_drawn} 条线, "
            f"{kind.upper()} → {sz_str}",
            flush=True,
        )
        stage_res.record_ok(
            vid,
            {
                "frames": n,
                "fps": fps,
                "skeleton_drawn": n_skel_drawn,
                "lines_drawn": n_lines_drawn,
                "analysis_overlay": analysis_doc is not None,
                "color_kind": kind,
                "source_color": color_info,
                "versions": versions,
                "outputs": outputs_mb,
                "mb": outputs_mb.get("overlay.mp4", 0.0),
                "sec": round(time.time() - _t_vid, 1),
            },
        )

    print(f"\n完成 {len(stage_res.ok)} 条")
    return STG.finish("render", out, stage_res, require_nonempty=True)


if __name__ == "__main__":
    raise SystemExit(main())
