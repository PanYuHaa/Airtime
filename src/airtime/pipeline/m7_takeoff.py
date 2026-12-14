#!/usr/bin/env python3
"""M7 滑雪起跳走线与膝关节发力曲线分析阶段。

独立于重型 3D 推理环境（纯 CPU，NumPy + OpenCV），可直接对已跑完 M0–M3F 的目录增量运行：
    python -m airtime.pipeline.m7_takeoff --pkg runs/demo --out runs/demo

输出：
    analysis/<vid>.json                  结构化多段起跳事件 + 逐帧雪面走线/单应性 + 膝角/角速度
    analysis/<vid>_event<idx>_curve.png  各起跳事件高清双曲线分析图（角度 + 角速度）
    analysis/<vid>_overview.png          多事件整片时间轴概览图（检出 ≥ 2 个事件时生成）
    takeoff_stats.json                   全批汇总统计与耗时
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from .. import cfg as CFG
from .. import stage as STG
from ..takeoff_analysis import analyze_video_takeoff, load_stitched_gem_3d
from ..takeoff_viz import (
    TextRenderer,
    load_style_config,
    render_overview_chart_png,
    render_takeoff_chart_png,
)


def _load_json_if_exists(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _discover_video_ids(pkg: Path, out: Path) -> list[str]:
    vids: set[str] = set()
    index_doc = _load_json_if_exists(pkg / "index.json")
    if isinstance(index_doc, dict):
        vids.update(index_doc.keys())
    skel_dir = out / "skeleton"
    if skel_dir.is_dir():
        for p in skel_dir.glob("*.json"):
            vids.add(p.stem)
    return sorted(vids)


def run_takeoff_stage(
    pkg: Path,
    out: Path,
    *,
    only: list[str] | None = None,
    generate_charts: bool = True,
    events_override: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """对整个 run 目录执行 M7 起跳分析与图表生成，返回汇总统计。"""
    p_cfg = CFG.load_pipeline_config()
    m7_cfg = p_cfg["m7_takeoff"]
    default_overlap_frames = max(1, 2 * int(p_cfg["m3_gemx"]["pad_frames"]))
    style_cfg = load_style_config()
    text_renderer = TextRenderer()

    index_doc = _load_json_if_exists(pkg / "index.json") or {}
    analysis_dir = out / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    only_set = set(only or [])
    stage_res = STG.StageResult()

    for vid in _discover_video_ids(pkg, out):
        if only_set and vid not in only_set:
            continue

        skel_p = out / "skeleton" / f"{vid}.json"
        if not skel_p.is_file():
            skel_p = pkg / "skeleton" / f"{vid}.json"
        trk_p = out / "tracking" / f"{vid}.json"
        if not trk_p.is_file():
            trk_p = pkg / "tracking" / f"{vid}.json"
        if not (skel_p.is_file() and trk_p.is_file()):
            print(f"  x {vid}: 缺 skeleton 或 tracking 输入", flush=True)
            stage_res.record_fail(vid, "缺少 skeleton 或 tracking 输入")
            continue

        t0 = time.time()
        skel_doc = json.loads(skel_p.read_text(encoding="utf-8"))
        tracking = json.loads(trk_p.read_text(encoding="utf-8"))
        n_frames = len(skel_doc.get("frames_data") or [])

        meta_vid = index_doc.get(vid, {}) if isinstance(index_doc, dict) else {}
        static_cam = bool(meta_vid.get("static_cam", False))
        video_p = pkg / "clips" / f"{vid}.mp4"
        tc_doc = _load_json_if_exists(out / "frames" / f"{vid}.json") or _load_json_if_exists(
            pkg / "frames" / f"{vid}.json"
        )

        # 读取并拼接 GEM-X 3D 数据（无 gem 目录时平滑回退 2D）
        gem_dir = out / "gem" / vid
        if not gem_dir.is_dir():
            gem_dir = pkg / "gem" / vid
        overlap_frames = max(1, int(skel_doc.get("window_overlap_frames") or default_overlap_frames))
        gem_3d = load_stitched_gem_3d(
            gem_dir,
            n_frames=n_frames,
            overlap_frames=overlap_frames,
        )

        manual_ev = (events_override or {}).get(vid)
        doc = analyze_video_takeoff(
            video_id=vid,
            skel_doc=skel_doc,
            tracking=tracking,
            gem_3d=gem_3d,
            video_path=video_p if video_p.is_file() else None,
            time_contract=tc_doc,
            static_cam=static_cam,
            cfg=m7_cfg,
            manual_events=manual_ev,
        )

        charts_written: list[str] = []
        if generate_charts and doc["events"]:
            for idx, ev in enumerate(doc["events"]):
                eid = int(ev["event_id"])
                chart_p = analysis_dir / f"{vid}_event{eid}_curve.png"
                render_takeoff_chart_png(doc, idx, chart_p, style_cfg=style_cfg, text_renderer=text_renderer)
                ev["chart_png"] = f"analysis/{chart_p.name}"
                charts_written.append(ev["chart_png"])

            if len(doc["events"]) >= 2:
                ov_p = analysis_dir / f"{vid}_overview.png"
                render_overview_chart_png(doc, ov_p, style_cfg=style_cfg, text_renderer=text_renderer)
                doc["overview_png"] = f"analysis/{ov_p.name}"
                charts_written.append(doc["overview_png"])

        out_json = analysis_dir / f"{vid}.json"
        out_json.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

        dt = round(time.time() - t0, 2)
        ev_summaries = [
            {
                "event_id": ev["event_id"],
                "takeoff_frame": ev["takeoff_frame"],
                "landing_frame": ev["landing_frame"],
                "pop_grade": (ev.get("knee_takeoff") or {}).get("pop_grade"),
                "power_type": (ev.get("knee_takeoff") or {}).get("power_type"),
                "delta_angle_deg": (ev.get("knee_takeoff") or {}).get("delta_angle_deg"),
            }
            for ev in doc["events"]
        ]
        stage_res.record_ok(
            vid,
            {
                "frames": n_frames,
                "n_events": len(doc["events"]),
                "stab_mean_conf": doc["stabilization_summary"]["mean_conf"],
                "stab_degraded_frames": doc["stabilization_summary"]["degraded_frames"],
                "charts": charts_written,
                "events": ev_summaries,
                "sec": dt,
            },
        )
        print(
            f"  ✓ {vid}: 检出 {len(doc['events'])} 次起跳, "
            f"背景稳定度 {doc['stabilization_summary']['mean_conf']:.2f}, "
            f"图表 {len(charts_written)} 张  ({dt:.2f}s)",
            flush=True,
        )

    print(f"\n完成 M7 起跳分析: {len(stage_res.ok)} 条", flush=True)
    STG.finish("takeoff", out, stage_res, require_nonempty=False)
    return dict(stage_res.ok)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="airtime.pipeline.m7_takeoff",
        description="M7 滑雪上台走线与起跳膝关节夹角/发力曲线分析",
    )
    ap.add_argument("--pkg", default="", help="输入包目录（默认同 --out）")
    ap.add_argument("--out", default=str(CFG.default_out()), help="输出目录")
    ap.add_argument("--only", default="", help="逗号分隔的视频 ID 白名单")
    ap.add_argument("--no-charts", action="store_true", help="跳过 PNG 高清曲线图生成")
    ap.add_argument(
        "--events-json",
        default="",
        help="可选人工覆盖事件 JSON（格式: {vid: [{takeoff_frame, approach_start_frame?, landing_frame?}]}）",
    )
    a = ap.parse_args(argv)

    out = Path(a.out).expanduser().resolve()
    pkg = Path(a.pkg).expanduser().resolve() if a.pkg else out
    only = [x for x in a.only.split(",") if x]
    overrides = _load_json_if_exists(Path(a.events_json)) if a.events_json else None

    stats = run_takeoff_stage(
        pkg=pkg,
        out=out,
        only=only,
        generate_charts=not a.no_charts,
        events_override=overrides if isinstance(overrides, dict) else None,
    )
    stats_doc = _load_json_if_exists(out / "takeoff_stats.json") or {}
    if isinstance(stats_doc, dict) and stats_doc.get("_failed"):
        return 1
    if not stats:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
