#!/usr/bin/env python3
"""Airtime 一键入口：从一段滑雪视频生成骨架数据。

用法：
    python -m airtime.run input.mp4                    # 全流程
    python -m airtime.run input.mp4 --out runs/demo    # 指定输出
    python -m airtime.run input.mp4 --stage fuse       # 只跑到某个阶段

阶段：
    prep     M0  预处理（转码 / 旋转校正 / 镜头切分 / 统一 30fps 1080）
    track    M1  目标跟踪（YOLOX 检测 + SAM2 分割，锁定滑雪者）
    pose2d   M2  2D 关键点（RTMPose-x，Halpe26）
    gemx     M3  3D 人体重建（GEM-X，SOMA 77 关节）
    fuse     M3F 2D/3D 融合（得到最终骨架）
    analyze  M7  起跳走线与膝关节发力曲线分析（可选 --no-analysis 跳过）
    overlay  M8  骨架叠加视频（可选，需要源视频）
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import cfg

STAGES = ["prep", "track", "pose2d", "gemx", "fuse", "analyze", "overlay"]
PIPELINE_DIR = Path(__file__).resolve().parent / "pipeline"


def _run_stage(script: str, args: list[str]) -> int:
    """在子进程里跑一个阶段，返回退出码。"""
    mod = f"airtime.pipeline.{Path(script).stem}"
    cmd = [sys.executable, "-m", mod, *args]
    print(f"\n{'=' * 70}\n  {script}\n{'=' * 70}")
    return subprocess.call(cmd)


def _check_deps() -> list[str]:
    """检查运行依赖。"""
    missing = []
    for mod in ("cv2", "numpy"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    return missing


def build_single_video_manifest(
    video: Path,
    videos_cfg: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """为单视频入口构建确定性临时清单（C02），避免被已有 configs/videos.json 静默跳过。"""
    entry: dict[str, Any] | None = None
    if isinstance(videos_cfg, dict):
        for item in videos_cfg.get("videos", []):
            if isinstance(item, dict) and item.get("file") == video.name:
                entry = dict(item)
                break
    if entry is None:
        entry = {"id": video.stem, "file": video.name, "camera": "handheld"}
    vid = str(entry["id"])
    return vid, {"videos": [entry]}


def _load_optional_videos_cfg() -> dict[str, Any] | None:
    try:
        return cfg.load_videos_config()
    except FileNotFoundError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="airtime",
        description="Airtime — 从单段视频重建滑雪者 3D 骨架",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("video", help="输入视频（mp4 / mov）")
    ap.add_argument("--out", default=str(cfg.default_out()),
                    help="输出目录")
    ap.add_argument("--stage", default="overlay",
                    choices=STAGES + ["all"],
                    help="跑到哪个阶段停止（默认 overlay = 全流程）")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"],
                    help="推理设备")
    ap.add_argument("--no-overlay", action="store_true",
                    help="跳过叠加视频（更快，只要骨架/分析数据时用）")
    ap.add_argument("--no-analysis", action="store_true",
                    help="跳过 M7 起跳走线与膝关节曲线分析及叠加")
    args = ap.parse_args()

    video = Path(args.video).expanduser().resolve()
    if not video.exists():
        print(f"错误：找不到视频 {video}", file=sys.stderr)
        return 1

    missing = _check_deps()
    if missing:
        print(f"错误：缺少依赖 {missing}，请先 pip install -e .", file=sys.stderr)
        return 1

    probs = cfg.check_setup(strict=False)
    if probs:
        print("配置有问题：", file=sys.stderr)
        for p in probs:
            print(f"  ✗ {p}", file=sys.stderr)
        return 1

    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    stop = "overlay" if args.stage == "all" else args.stage
    if args.no_overlay and stop == "overlay":
        stop = "fuse" if args.no_analysis else "analyze"
    upto = STAGES.index(stop) + 1
    todo = [s for s in STAGES[:upto] if not (args.no_analysis and s == "analyze")]

    vid, manifest = build_single_video_manifest(video, _load_optional_videos_cfg())
    manifest_p = out / "_input_manifest.json"
    manifest_p.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"输入视频: {video} (id={vid})")
    print(f"输出目录: {out}")
    print(f"执行阶段: {' -> '.join(todo)}")

    t0 = time.time()
    pkg = out

    if "prep" in todo:
        rc = _run_stage("m0_prep.py", [
            "--videos", str(video.parent),
            "--list", str(manifest_p),
            "--out", str(pkg),
            "--only", vid,
        ])
        if rc != 0:
            return rc

    if "track" in todo:
        rc = _run_stage("m1_track.py", [
            "--pkg", str(pkg),
            "--out", str(pkg),
            "--only", vid,
            "--device", args.device,
        ])
        if rc != 0:
            return rc

    if "pose2d" in todo:
        rc = _run_stage("m2_pose2d.py", [
            "--track", str(pkg),
            "--out", str(pkg),
            "--only", vid,
            "--device", args.device,
        ])
        if rc != 0:
            return rc

    if "gemx" in todo:
        rc = _run_stage("m3_gemx.py", [
            "--pkg", str(pkg),
            "--out", str(pkg),
            "--only", vid,
            "--device", args.device,
        ])
        if rc != 0:
            return rc

    if "fuse" in todo:
        rc = _run_stage("m3f_fuse.py", [
            "--out", str(pkg),
            "--only", vid,
        ])
        if rc != 0:
            return rc

    if "analyze" in todo:
        rc = _run_stage("m7_takeoff.py", [
            "--pkg", str(pkg),
            "--out", str(pkg),
            "--only", vid,
        ])
        if rc != 0:
            return rc

    if "overlay" in todo:
        ov_args = [
            "--pkg", str(pkg),
            "--out", str(pkg),
            "--only", vid,
        ]
        if args.no_analysis:
            ov_args.append("--no-analysis")
        rc = _run_stage("m8_overlay.py", ov_args)
        if rc != 0:
            return rc

    dt = time.time() - t0
    print(f"\n{'=' * 70}")
    print(f"  ✓ 完成，用时 {dt:.1f}s")
    print(f"  输出: {pkg}")
    seg_p = pkg / "segments" / f"{vid}.json"
    if seg_p.is_file():
        sam2_st = json.loads(seg_p.read_text(encoding="utf-8")).get("stats", {}).get("sam2_status")
        if isinstance(sam2_st, dict):
            print(f"  SAM2 状态: {sam2_st.get('status')} (filled={sam2_st.get('filled', 0)})"
                  + (f" — {sam2_st['reason']}" if sam2_st.get("reason") else ""))
    meta_p = pkg / "meta" / f"{vid}.json"
    if meta_p.is_file():
        suspect = json.loads(meta_p.read_text(encoding="utf-8")).get("target_suspect")
        if isinstance(suspect, dict):
            flag_str = "⚠ 可疑" if suspect.get("flag") else "正常"
            print(
                f"  目标自检: {flag_str} "
                f"(mean_conf={suspect.get('mean_conf')}, detect_pct={suspect.get('detect_pct')}%)"
            )
    skel = pkg / "skeleton"
    if skel.is_dir():
        js = sorted(skel.glob("*.json"))
        print(f"  骨架文件: {len(js)} 个")
    ana = pkg / "analysis"
    if ana.is_dir():
        ajs = sorted(ana.glob("*.json"))
        apng = sorted(ana.glob("*.png"))
        print(f"  起跳分析: {len(ajs)} 个 JSON, {len(apng)} 张曲线图")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
