#!/usr/bin/env python3
"""
跟踪（通用修法版）

按工程原则：
  - 目标锁定用通用规则（自动打分 + target_hint 标准输入），不含视频编号分支
  - 切段写成函数：段内只能是连续 skeleton，坏帧 > 15 帧断开
  - 相机模式统一策略（三脚架 static，移动 background）
  - 不再用旧框填充

输出：
  tracking/<vid>.json    每帧 t/bbox/source/box_h/status
  segments/<vid>.json    严格连续的 skeleton 段 + 推理窗口
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .. import cfg as CFG
from .. import det_deterministic as DET
from .. import segments as SEG
from .. import stage as STG
from ..cfg import CONFIGS_DIR, SAM2_DIR, YOLOX_ONNX
from ..m1_lock import box_quality, lock_target

# 全部参数从 configs/pipeline.json 严格读取，代码里不硬编码
_T = CFG.require("m1_track")
MIN_HEIGHT_PX = float(CFG.require("m1_track", "min_person_height_px"))
REF_WIDTH = int(CFG.require("m1_track", "height_ref_width"))
HEIGHT_HYSTERESIS = float(CFG.require("m1_track", "height_hysteresis"))
MAX_GAP_SEC = float(CFG.require("m1_track", "max_gap_sec"))
FPS = float(CFG.require("m0_preprocess", "target_fps"))
MIN_SEG_FRAMES = int(CFG.require("m1_track", "min_segment_frames"))
DET_CFG = CFG.require("m1_track", "detector")
SAM2_CFG = CFG.require("m1_track", "sam2")
_LOCK = CFG.require("m1_track", "lock")


def detect_all(video, score_thr=None, input_size=None, device="cuda"):
    from rtmlib import YOLOX
    if score_thr is None:
        score_thr = float(DET_CFG["score_thr"])
    if input_size is None:
        input_size = tuple(int(x) for x in DET_CFG["input_size"])
    # 确定性：必须在建 YOLOX 之前打补丁，否则会话已经按默认（非确定）配置建好。
    DET.patch_rtmlib(verbose=False)
    det = YOLOX(
        str(YOLOX_ONNX),
        model_input_size=input_size, score_thr=score_thr,
        backend="onnxruntime", device=device)
    cap = cv2.VideoCapture(str(video))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    all_dets = []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        r = det(im)
        all_dets.append([list(map(float, b[:4])) for b in (r if len(r) else [])])
    cap.release()
    return all_dets, W, H


def _find_sam2_ckpt() -> Path | None:
    """只使用显式配置的 SAM2 权重，不静默回退到旧版或更小的模型（A20）。"""
    return CFG.SAM2_CKPT if CFG.SAM2_CKPT.is_file() else None


def sam2_fill(video, seed_k, seed_box, W, H, device="cuda"):
    """SAM2 从种子传播，返回 ``(boxes_dict, sam2_meta)``。

    通过独立子进程调用含 torch 的解释器（AIRTIME_SAM2_PYTHON / AIRTIME_GEMX_PYTHON，
    未设置时回退当前解释器），避免主流程轻量环境强绑 torch；所有跳过/失败原因如实记录（C03）。
    """
    import subprocess
    import tempfile

    if not bool(SAM2_CFG["enabled"]):
        return {}, {"status": "disabled", "reason": "m1_track.sam2.enabled=false", "filled": 0}

    ckpt = _find_sam2_ckpt()
    if ckpt is None:
        return {}, {
            "status": "missing_ckpt",
            "reason": f"未找到 SAM2 权重: {CFG.SAM2_CKPT}",
            "filled": 0,
        }
    if not SAM2_DIR.is_dir():
        return {}, {
            "status": "missing_dir",
            "reason": f"未找到 SAM2 目录: {SAM2_DIR}",
            "filled": 0,
        }

    py = CFG.SAM2_PYTHON or sys.executable
    cfg_rel = CFG.resolve_sam2_config(ckpt)
    runner = Path(__file__).resolve().parent / "m1_run_sam2.py"

    with tempfile.TemporaryDirectory(prefix="sam2_ipc_") as tmp:
        out_json = Path(tmp) / "boxes.json"
        cmd = [
            py,
            str(runner),
            "--video", str(video),
            "--seed-k", str(int(seed_k)),
            "--seed-box", json.dumps([float(x) for x in seed_box]),
            "--width", str(int(W)),
            "--height", str(int(H)),
            "--sam2-dir", str(SAM2_DIR),
            "--ckpt", str(ckpt),
            "--cfg", cfg_rel,
            "--short-side", str(int(SAM2_CFG["short_side"])),
            "--jpeg-quality", str(int(SAM2_CFG["jpeg_quality"])),
            "--device", str(device),
            "--out", str(out_json),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if r.returncode != 0:
            tail = (r.stderr or r.stdout or "").strip()[-300:]
            raise RuntimeError(f"SAM2 子进程失败 (rc={r.returncode}): {tail}")
        if not out_json.is_file():
            return {}, {"status": "error", "reason": "SAM2 子进程未产出结果文件", "filled": 0}
        raw = json.loads(out_json.read_text(encoding="utf-8"))
        boxes_out = {int(k): [float(x) for x in v] for k, v in raw.items()}
        return boxes_out, {"status": "ok", "reason": "", "filled": 0}


def build_status(boxes, sources, thr_h):
    """判定每帧状态：进门门限为 ``thr_h``，出门门限为 ``thr_h * (1 - height_hysteresis)``。

    默认 ``height_hysteresis == 0.0``（进出门同一门限），可在 ``configs/pipeline.json`` 中调整。
    ``sam2_lost`` 帧一律判为 ``track_only``。
    """
    exit_h = thr_h * (1.0 - HEIGHT_HYSTERESIS)
    status = []
    prev_in = False
    for k, b in enumerate(boxes):
        if b is None:
            status.append("none")
            prev_in = False
            continue
        h = b[3] - b[1]
        good_src = sources[k] in ("detect", "sam2")
        lim = exit_h if prev_in else thr_h
        is_skel = good_src and h >= lim
        status.append("skeleton" if is_skel else "track_only")
        prev_in = is_skel
    return status


def split_segments(status, min_frames):
    """按连续 skeleton 切段，碎段降为 track_only（委托给 ``airtime.segments``）。"""
    kept, _ = SEG.split_segments(status, min_frames)
    return kept


def merge_windows(segs, max_gap_frames):
    """合并相邻骨架段为 GEM-X 推理窗口（委托给 ``airtime.segments``）。"""
    return SEG.merge_windows(segs, max_gap_frames)


def process(vid, video, meta, config, device="cuda"):
    W, H = meta["output_size"]
    n = meta["frames"]
    thr_h = MIN_HEIGHT_PX * W / REF_WIDTH
    is_tripod = bool(meta.get("static_cam"))

    print(f"\n{'='*74}", flush=True)
    print(f"  {vid}: {W}x{H}, {n} 帧, {'三脚架' if is_tripod else '移动机位'}",
          flush=True)
    print(f"{'='*74}", flush=True)

    t0 = time.time()
    print("  [1/4] YOLOX 检测...", flush=True)
    all_dets, _, _ = detect_all(video, device=device)
    n_raw = sum(1 for d in all_dets if d)
    print(f"    有检测帧: {n_raw}/{n}", flush=True)

    # 目标锁定（通用规则 + target_hint）
    print("  [2/4] 目标锁定（通用规则）...", flush=True)
    hint = config.get("target_hint")
    boxes, lock_info = lock_target(all_dets, W, H, thr_h=thr_h,
                                   target_hint=hint, verbose=True)
    if lock_info["method"] == "none":
        print("    x 无候选轨迹", flush=True)
        sources = ["none"] * n
        status = ["none"] * n
        return finish(
            vid, meta, boxes, sources, status, [], lock_info, is_tripod, t0,
            lost_runs=[],
            sam2_info={"status": "skipped", "reason": "无候选轨迹", "filled": 0},
        )

    n_track = sum(1 for b in boxes if b is not None)
    print(f"    锁定后: {n_track}/{n} 帧", flush=True)

    # SAM2 补缺。种子 = 锁定轨迹里**合格**且框最大的帧。
    sources = ["detect" if boxes[k] is not None else "none" for k in range(n)]
    missing = [k for k in range(n) if boxes[k] is None]
    sam2_info = {"status": "not_needed", "reason": "", "filled": 0}
    if missing and not bool(SAM2_CFG["enabled"]):
        print("  [3/4] SAM2 已在配置中关闭（m1_track.sam2.enabled=false），跳过补缺", flush=True)
        sam2_info = {"status": "disabled", "reason": "m1_track.sam2.enabled=false", "filled": 0}
    elif missing:
        areas = [(boxes[k][3]-boxes[k][1]) if boxes[k] else 0
                 for k in range(n)]
        cand = [k for k in range(n)
                if boxes[k] is not None
                and box_quality(boxes[k], W, H, thr_h)[0]]
        if not cand:
            print("  [3/4] 无合格种子帧，跳过 SAM2", flush=True)
            seed_k = None
            sam2_info = {"status": "no_valid_seed", "reason": "无合格检测框可作种子", "filled": 0}
        else:
            seed_k = max(cand, key=lambda k: areas[k])
        if seed_k is not None and areas[seed_k] > 0:
            _big = int(np.argmax(areas))
            if _big != seed_k:
                print(f"  [3/4] 最大框在帧 {_big}（贴边，不作种子），"
                      f"改用合格的最大框 帧 {seed_k}", flush=True)
            print(f"  [3/4] SAM2 补 {len(missing)} 帧...", flush=True)
            try:
                sb, sam2_info = sam2_fill(video, seed_k, boxes[seed_k], W, H, device=device)
                filled = 0
                for k, b in sb.items():
                    if 0 <= k < n and boxes[k] is None:
                        boxes[k] = b
                        sources[k] = "sam2"
                        filled += 1
                sam2_info["filled"] = filled
                if sam2_info["status"] == "ok":
                    print(f"    SAM2 补 {filled} 帧", flush=True)
                else:
                    print(f"    ⚠ SAM2 ({sam2_info['status']}): {sam2_info['reason']}", flush=True)
            except Exception as e:
                print(f"    x SAM2: {e}", flush=True)
                sam2_info = {"status": "error", "reason": str(e)[:300], "filled": 0}
    else:
        print("  [3/4] 无需 SAM2 补缺", flush=True)

    # ---- SAM2 监督：长时间漂移就判跟丢（2026-11-24 加）----
    # 改动前状态：锁到拍摄者影子，SAM2 连续 450 帧（13 秒）没有任何检测
    # 印证，框从拍摄者身上一路滑到影子上 —— 完整/互换/撕裂三项照样全过，
    # 只有目视能看出锁错人。
    #
    # 判据经过两次修正，两个坑都记在这：
    #   坑 1「要求 SAM2 帧必须有检测印证」→ 把正常补缺全判成跟丢。
    #        SAM2 本来就是检测器漏检时才补，那些帧本来就该没有检测框。
    #        实测 某条素材 骨架帧从 405 掉到 318（误伤）。
    #   坑 2「连续一段时间没有检测器确认」→ 仍会误伤长时间补缺的条子
    #        （video4/9/10/11 等 10 条统计都变了）。
    #
    # 真正要抓的是**漂移**：正常的 SAM2 补缺，框基本停在原地（检测器暂时
    # 漏检而已）；跟丢时框会持续往一个方向滑走。所以判据是
    #   「连续 sam2 帧里，框中心累计位移 > sam2_drift_ratio × 起始框高」
    # 实测（tests/drift_analysis.py）：
    #   跟丢时漂移 597% 起始框高、尺寸变化 7.5 倍  ← 真跟丢
    #   某条素材 漂移 14%、某条素材 44%、某条素材 21%       ← 正常补缺
    sup_sec = float(_LOCK["sam2_supervise_sec"])
    sup_frames = max(1, int(sup_sec * FPS))
    drift_ratio = float(_LOCK["sam2_drift_ratio"])

    lost_runs = []
    k = 0
    while k < n:
        if sources[k] != "sam2":
            k += 1
            continue
        s = k
        while k < n and sources[k] == "sam2":
            k += 1
        e = k - 1
        if (e - s + 1) < sup_frames:
            continue
        # 段内逐帧相对于段起点框的累计位移
        b0 = boxes[s]
        if b0 is None:
            continue
        h0 = max(b0[3] - b0[1], 1.0)
        cx0, cy0 = (b0[0] + b0[2]) / 2, (b0[1] + b0[3]) / 2
        max_drift = 0.0
        for i in range(s, e + 1):
            bi = boxes[i]
            if bi is None:
                continue
            d = np.hypot((bi[0] + bi[2]) / 2 - cx0,
                         (bi[1] + bi[3]) / 2 - cy0)
            max_drift = max(max_drift, d)
        if max_drift / h0 >= drift_ratio:
            lost_runs.append((s, e, round(max_drift / h0, 2)))

    n_lost = sum(e - s + 1 for s, e, _ in lost_runs)
    if lost_runs:
        print(f"    SAM2 漂移 {len(lost_runs)} 段、{n_lost} 帧"
              f"（位移 ≥ {drift_ratio}× 起始框高），改标 track_only",
              flush=True)
        for s, e, dr in lost_runs:
            print(f"      {s}-{e} ({e-s+1}帧, {s/FPS:.2f}-{e/FPS:.2f}s, "
                  f"漂移 {dr}× 框高)", flush=True)
            for i in range(s, e + 1):
                sources[i] = "sam2_lost"

    # 插值只用于轨迹显示，source 如实标 interp
    have = [k for k in range(n) if boxes[k] is not None]
    if len(have) >= 2:
        for k in range(n):
            if boxes[k] is None:
                prev = max([i for i in have if i < k], default=None)
                nxt = min([i for i in have if i > k], default=None)
                if prev is not None and nxt is not None:
                    w = (k - prev) / (nxt - prev)
                    boxes[k] = [boxes[prev][c]*(1-w) + boxes[nxt][c]*w
                                for c in range(4)]
                    sources[k] = "interp"

    status = build_status(boxes, sources, thr_h)
    segs = split_segments(status, MIN_SEG_FRAMES)

    from collections import Counter
    print("\n  结果:", flush=True)
    print(f"    来源: {dict(Counter(sources))}", flush=True)
    print(f"    状态: {dict(Counter(status))}", flush=True)
    print(f"    段: {len(segs)} 个", flush=True)
    for s, e in segs:
        print(f"      {s}-{e} ({e-s+1}帧, {s/FPS:.2f}-{e/FPS:.2f}s)", flush=True)

    return finish(vid, meta, boxes, sources, status, segs, lock_info,
                  is_tripod, t0, lost_runs=lost_runs, sam2_info=sam2_info)


def _serialize_lost_runs(lost_runs) -> list[dict]:
    """将漂移段记录统一序列化（兼容 2 元组与 3 元组，修复 B01 解包错误）。"""
    out = []
    for item in (lost_runs or []):
        if len(item) >= 3:
            out.append({"start": int(item[0]), "end": int(item[1]), "drift_ratio": float(item[2])})
        elif len(item) == 2:
            out.append({"start": int(item[0]), "end": int(item[1])})
    return out


def finish(vid, meta, boxes, sources, status, segs, lock_info, is_tripod, t0,
           lost_runs=None, sam2_info=None):
    n = meta["frames"]
    max_gap = int(MAX_GAP_SEC * FPS)

    tracking = []
    for k in range(n):
        b = boxes[k]
        tracking.append({
            "i": k, "t": round(k/FPS, 4),
            "bbox": [round(float(x), 1) for x in b] if b is not None else None,
            "source": sources[k],
            "box_h": round(float(b[3]-b[1]), 1) if b is not None else 0,
            "status": status[k],
        })

    # 相机模式统一策略：三脚架 → static；移动 → background
    cam_planned = "static" if is_tripod else "background"
    groups = merge_windows(segs, max_gap)

    seg_json = [{"start": int(s), "end": int(e), "frames": int(e-s+1),
                 "t_start": round(s/FPS, 3), "t_end": round(e/FPS, 3)}
                for s, e in segs]
    win_json = [{"win_start": int(ws), "win_end": int(we),
                 "win_frames": int(we-ws+1),
                 "segments": [[int(s), int(e)] for s, e in mem],
                 "camera_planned": cam_planned}
                for ws, we, mem in groups]

    from collections import Counter
    st_c = Counter(status)
    src_c = Counter(sources)

    return {
        "video": vid,
        "meta": meta,
        "tracking": tracking,
        "segments": seg_json,
        "inference_windows": win_json,
        "target_lock": lock_info,
        "stats": {
            "frames": n,
            "detect": src_c.get("detect", 0),
            "sam2": src_c.get("sam2", 0),
            "sam2_lost": src_c.get("sam2_lost", 0),
            "interp": src_c.get("interp", 0),
            "none": src_c.get("none", 0),
            "skeleton": st_c.get("skeleton", 0),
            "track_only": st_c.get("track_only", 0),
            "n_segments": len(segs),
            "n_windows": len(groups),
            "camera_planned": cam_planned,
            "sam2_status": sam2_info or {"status": "unknown", "reason": "", "filled": 0},
            "sam2_lost_runs": _serialize_lost_runs(lost_runs),
            "sec": round(time.time()-t0, 1),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default="")
    ap.add_argument("--out", default=str(CFG.default_out()))
    ap.add_argument("--only", default="")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = ap.parse_args()
    if not a.pkg:
        a.pkg = a.out

    pkg = Path(a.pkg)
    out = Path(a.out)
    (out / "tracking").mkdir(parents=True, exist_ok=True)
    (out / "segments").mkdir(parents=True, exist_ok=True)

    index_p = pkg / "index.json"
    if not index_p.is_file():
        print(f"  x 缺少 {index_p}", flush=True)
        return 1
    index = json.load(open(index_p, encoding="utf-8"))

    # 读 videos.json 拿 target_hint（标准输入，所有视频都可选填）
    vcfg_p = CONFIGS_DIR / "videos.json"
    vcfg = {}
    if vcfg_p.exists():
        for v in json.load(open(vcfg_p, encoding="utf-8"))["videos"]:
            vcfg[v["id"]] = v

    only = [x for x in a.only.split(",") if x]
    stage_res = STG.StageResult()

    for vid in sorted(index):
        if only and vid not in only:
            continue
        video = pkg / "clips" / f"{vid}.mp4"
        if not video.exists():
            print(f"  x {vid}: 视频不存在", flush=True)
            stage_res.record_fail(vid, f"clip 不存在: {video}")
            continue

        cfg = vcfg.get(vid, {})
        try:
            r = process(vid, video, index[vid], cfg, device=a.device)
        except Exception as exc:
            print(f"  x {vid}: 跟踪异常 {exc}", flush=True)
            stage_res.record_fail(vid, str(exc)[:300])
            continue

        (out / "tracking" / f"{vid}.json").write_text(
            json.dumps(r["tracking"], ensure_ascii=False), encoding="utf-8")
        (out / "segments" / f"{vid}.json").write_text(
            json.dumps({"video": vid, "segments": r["segments"],
                        "inference_windows": r["inference_windows"],
                        "target_lock": r["target_lock"],
                        "stats": r["stats"]},
                       ensure_ascii=False, indent=2), encoding="utf-8")
        stage_res.record_ok(vid, r["stats"])

    results = stage_res.ok
    print(f"\n{'='*74}")
    print(f"  完成 {len(results)} 条")
    print(f"{'='*74}")
    print(f"\n{'视频':<9} {'帧':>4} {'detect':>7} {'sam2':>5} {'interp':>7} "
          f"{'none':>5} {'skel':>5} {'段':>3} {'窗口':>5} {'相机'}", flush=True)
    print("-" * 76, flush=True)
    for vid, s in results.items():
        print(f"{vid:<9} {s['frames']:>4} {s['detect']:>7} {s['sam2']:>5} "
              f"{s['interp']:>7} {s['none']:>5} {s['skeleton']:>5} "
              f"{s['n_segments']:>3} {s['n_windows']:>5} {s['camera_planned']}",
              flush=True)
    return STG.finish("tracking", out, stage_res, require_nonempty=True)


if __name__ == "__main__":
    raise SystemExit(main())
