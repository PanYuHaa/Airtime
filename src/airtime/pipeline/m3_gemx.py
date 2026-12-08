#!/usr/bin/env python3
"""
GEM-X 按段推理

要求：
  - 每个推理窗口按配置切块并单独跑 GEM-X
  - 用 M1 的框替换 GEM-X 自动跟踪
  - 相机模式按 configs/pipeline.json 的 m3_gemx.camera_policy 执行
  - 缓存与输入签名绑定（B02 / B03 / D02），避免复用过期结果或丢失不可信标记
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .. import cfg as CFG
from .. import stage as STG

# 必须在 torch 初始化 CUDA 之前设置，否则 use_deterministic_algorithms
# 会报 "CUBLAS_WORKSPACE_CONFIG" 相关的错误。放模块顶层、torch 导入之前。
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

M3_EXPORT = str(Path(__file__).resolve().parent / "m3_export.py")
PAD = int(CFG.require("m3_gemx", "pad_frames"))


def _gemx_python() -> str:
    py = CFG.GEMX_PYTHON
    if not py:
        raise RuntimeError(
            "未设置环境变量 AIRTIME_GEMX_PYTHON（指向含 torch + GEM-X 的 Python 解释器）。"
        )
    return py


def _fast_file_sig(path: Path) -> str:
    st = path.stat()
    h = hashlib.sha256()
    h.update(f"{st.st_size}:{st.st_mtime_ns}:".encode())
    with path.open("rb") as f:
        h.update(f.read(65536))
        if st.st_size > 65536:
            f.seek(max(0, st.st_size - 65536))
            h.update(f.read(65536))
    return h.hexdigest()[:16]


def compute_block_sig(
    clip_sig: str,
    trk_sig: str,
    start: int,
    end: int,
    camera: str,
    on_failure: str,
    pad: int,
) -> str:
    """计算单个 GEM-X 块的输入签名，用于缓存一致性校验（B02 / B03 / D02）。"""
    h = hashlib.sha256()
    h.update(
        f"{clip_sig}|{trk_sig}|{start}:{end}|cam={camera}|fail={on_failure}|pad={pad}".encode()
    )
    return h.hexdigest()[:20]


def split_window_chunks(
    ws: int,
    we: int,
    *,
    fps: float,
    max_seg_sec: float,
    pad: int,
) -> list[tuple[int, int]]:
    """超长窗口切块（每块核心 <= max_seg_sec*fps - 2*pad）。"""
    max_core = max(int(fps), int(max_seg_sec * fps) - 2 * pad)
    if (we - ws + 1) <= max_core:
        return [(ws, we)]
    chunks: list[tuple[int, int]] = []
    s = ws
    while s <= we:
        e = min(we, s + max_core - 1)
        chunks.append((s, e))
        s = e + 1
    return chunks


def window_block_tags(wi: int, n_chunks: int) -> list[str]:
    if n_chunks > 1:
        return [f"seg{wi}_p{si}" for si in range(n_chunks)]
    return [f"seg{wi}"]


def _read_sidecar(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else None
    except Exception:
        return None


def crop_segment(video, start, end, out_path, fps=None):
    if fps is None:
        fps = int(CFG.require("m0_preprocess", "target_fps"))
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    s = max(0, start - PAD)
    e = min(n - 1, end + PAD)
    cap.set(cv2.CAP_PROP_POS_FRAMES, s)
    frames = []
    for _ in range(e - s + 1):
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    cap.release()
    if not frames:
        return None

    h, w = frames[0].shape[:2]
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
         "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
         str(out_path)],
        stdin=subprocess.PIPE)
    for im in frames:
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    proc.wait()
    return {"start": s, "end": e, "n": len(frames), "W": w, "H": h}


def run_gemx_segment(clip, bbx, pt_out, gem, camera_mode="background", device="cuda"):
    """单个段跑 GEM-X（跨进程调用含 torch 的解释器）。"""
    import tempfile as _tmp

    runner = Path(__file__).resolve().parent / "m3_run_gemx.py"
    py = _gemx_python()
    with _tmp.TemporaryDirectory() as td:
        bbx_p = Path(td) / "bbx.npy"
        np.save(bbx_p, np.asarray(bbx, dtype=np.float32))
        r = subprocess.run(
            [py, str(runner),
             "--clip", str(clip),
             "--bbx", str(bbx_p),
             "--out", str(pt_out),
             "--gem", str(gem),
             "--camera", camera_mode,
             "--device", str(device)],
            capture_output=True, text=True, cwd=str(gem))
        if r.returncode != 0:
            tail = (r.stderr or r.stdout or "")[-400:]
            raise RuntimeError(f"GEM-X 进程失败 rc={r.returncode}: {tail}")
    if not Path(pt_out).exists():
        raise RuntimeError(f"GEM-X 未产出 {pt_out}")
    return pt_out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", default="")
    ap.add_argument("--out", default=str(CFG.default_out()))
    ap.add_argument("--gem", default=str(CFG.GEMX_DIR))
    ap.add_argument("--only", default="")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = ap.parse_args()
    if not a.pkg:
        a.pkg = a.out

    fps = float(CFG.require("m0_preprocess", "target_fps"))
    global PAD
    PAD = int(CFG.require("m3_gemx", "pad_frames"))
    max_seg_sec = float(CFG.require("m3_gemx", "max_segment_sec"))
    cam_policy = CFG.require("m3_gemx", "camera_policy")
    cam_tripod = str(cam_policy["tripod"])
    cam_handheld = str(cam_policy["handheld"])
    on_failure = str(cam_policy["on_failure"])
    py_gemx = _gemx_python()

    pkg = Path(a.pkg)
    out = Path(a.out)
    gem = Path(a.gem)

    index_p = pkg / "index.json"
    if not index_p.is_file():
        print(f"  x 缺少 {index_p}", flush=True)
        return 1
    index = json.load(open(index_p, encoding="utf-8"))
    only = [x for x in a.only.split(",") if x]

    stage_res = STG.StageResult()

    for vid in sorted(index):
        if only and vid not in only:
            continue

        _t_vid = time.time()
        video = pkg / "clips" / f"{vid}.mp4"
        seg_p = out / "segments" / f"{vid}.json"
        trk_p = out / "tracking" / f"{vid}.json"

        if not (video.exists() and seg_p.exists() and trk_p.exists()):
            print(f"  x {vid}: 缺输入", flush=True)
            stage_res.record_fail(vid, "缺少 clip / segments / tracking 输入")
            continue

        seg_doc = json.load(open(seg_p, encoding="utf-8"))
        segs = seg_doc["segments"]
        windows = seg_doc.get("inference_windows", [])
        tracking = json.load(open(trk_p, encoding="utf-8"))
        n = len(tracking)

        clip_sig = _fast_file_sig(video)
        trk_sig = _fast_file_sig(trk_p)

        is_tripod = bool(index[vid].get("static_cam"))
        camera = cam_tripod if is_tripod else cam_handheld

        gem_dir = out / "gem" / vid
        gem_dir.mkdir(parents=True, exist_ok=True)
        work = out / "work" / vid
        work.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*74}")
        print(f"  {vid}: {n} 帧, {len(segs)} 段, {len(windows)} 窗口, "
              f"相机={camera} ({'三脚架' if is_tripod else '移动机位'})")
        print(f"{'='*74}")

        expected_npzs: set[str] = set()
        vid_errors: list[str] = []

        for wi, win in enumerate(windows):
            ws, we = win["win_start"], win["win_end"]
            members = win["segments"]
            sub_windows = split_window_chunks(
                ws, we, fps=fps, max_seg_sec=max_seg_sec, pad=PAD
            )
            tags = window_block_tags(wi, len(sub_windows))
            for tag in tags:
                expected_npzs.add(f"{tag}.npz")

            # B03 + D02：按完整分块集合与输入签名判断是否全部命中缓存
            all_cached = True
            for tag, (ss, se) in zip(tags, sub_windows):
                s_pad = max(0, ss - PAD)
                e_pad = min(n - 1, se + PAD)
                sig = compute_block_sig(clip_sig, trk_sig, s_pad, e_pad, camera, on_failure, PAD)
                sc = _read_sidecar(work / f"{tag}.json")
                if not ((gem_dir / f"{tag}.npz").is_file() and sc is not None and sc.get("sig") == sig):
                    all_cached = False
                    break

            if all_cached:
                print(f"  窗口{wi}: {ws}-{we} 全部 {len(tags)} 块命中缓存（签名一致）", flush=True)
                continue

            dur = (we - ws + 1) / fps
            print(f"  窗口{wi}: {ws}-{we} ({we-ws+1}帧, {dur:.2f}s), "
                  f"含 {len(members)} 段", flush=True)
            if len(sub_windows) > 1:
                max_core = max(int(fps), int(max_seg_sec * fps) - 2 * PAD)
                print(f"    窗口 {we-ws+1} 帧超限 → 切成 {len(sub_windows)} 块"
                      f"（每块核心 <= {max_core} 帧，含 pad 后 <= "
                      f"{max_core + 2*PAD}）", flush=True)

            seg_results = []
            for tag, (ss, se) in zip(tags, sub_windows):
                clip = work / f"{tag}.mp4"
                pt = work / f"{tag}.pt"
                sidecar_p = work / f"{tag}.json"
                s_pad = max(0, ss - PAD)
                e_pad = min(n - 1, se + PAD)
                block_sig = compute_block_sig(
                    clip_sig, trk_sig, s_pad, e_pad, camera, on_failure, PAD
                )
                prev_sc = _read_sidecar(sidecar_p)
                sig_match = prev_sc is not None and prev_sc.get("sig") == block_sig

                if clip.is_file() and sig_match:
                    info = {"start": s_pad, "end": e_pad}
                else:
                    info = crop_segment(video, ss, se, clip, fps=int(fps))
                    if info is None:
                        print(f"    {tag}: x 裁片失败", flush=True)
                        vid_errors.append(f"{tag}: 裁片失败")
                        continue

                bbx_slice = []
                for k in range(info["start"], info["end"] + 1):
                    b = tracking[k]["bbox"]
                    if b is None:
                        idx = next((i for i in range(k + 1, n)
                                    if tracking[i]["bbox"] is not None), None)
                        if idx is None:
                            idx = next((i for i in range(k - 1, -1, -1)
                                        if tracking[i]["bbox"] is not None),
                                       None)
                        b = (tracking[idx]["bbox"] if idx is not None
                             else [0, 0, 50, 50])
                    bbx_slice.append(b)
                bbx_slice = np.array(bbx_slice, dtype=np.float32)

                t0 = time.time()
                cam_used = camera
                cam_trusted = True
                cam_note = ""

                # B02 + D02：仅在签名一致时复用 .pt，并从 sidecar 恢复 camera_trusted
                if pt.is_file() and sig_match:
                    cam_used = str(prev_sc.get("camera_mode", camera))
                    cam_trusted = bool(prev_sc.get("camera_trusted", True))
                    cam_note = str(prev_sc.get("camera_note", ""))
                    print(f"    {tag}: 复用缓存 (相机={cam_used}, trusted={cam_trusted})", flush=True)
                else:
                    if pt.is_file():
                        pt.unlink(missing_ok=True)
                    try:
                        run_gemx_segment(clip, bbx_slice, pt, gem, camera, device=a.device)
                        print(f"    {tag}: ✓ {time.time()-t0:.0f}s "
                              f"(相机={camera})", flush=True)
                    except Exception as ex:
                        err = f"{type(ex).__name__}: {str(ex)[:130]}"
                        print(f"    {tag}: {camera} 失败: {err}", flush=True)

                        if camera == cam_handheld and on_failure == "fallback_static_untrusted":
                            cam_trusted = False
                            cam_note = err
                            print(f"    {tag}: → 用 {cam_tripod} 兜底（相机状态标不可信）",
                                  flush=True)
                            try:
                                run_gemx_segment(clip, bbx_slice, pt, gem, cam_tripod, device=a.device)
                                cam_used = cam_tripod
                                print(f"    {tag}: ✓ {time.time()-t0:.0f}s "
                                      f"({cam_tripod} 兜底, 不可信)", flush=True)
                            except Exception as ex2:
                                msg = f"{tag}: {cam_tripod} 也失败: {str(ex2)[:120]}"
                                print(f"    x {msg}", flush=True)
                                vid_errors.append(msg)
                                continue
                        else:
                            vid_errors.append(f"{tag}: {err}")
                            continue

                # 写入 sidecar（记录签名与相机可信状态，防止 B02 复用丢标记）
                sidecar_p.write_text(
                    json.dumps(
                        {
                            "sig": block_sig,
                            "start": int(info["start"]),
                            "end": int(info["end"]),
                            "camera_mode": cam_used,
                            "camera_trusted": cam_trusted,
                            "camera_note": cam_note,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                # 导出
                tmp_npz = work / f"{tag}.npz"
                r = subprocess.run(
                    [py_gemx, M3_EXPORT,
                     "--pt", str(pt), "--out", str(tmp_npz),
                     "--soma", str(gem / "assets/soma"),
                     "--device", str(a.device)],
                    capture_output=True, text=True)
                if r.returncode != 0 or not tmp_npz.exists():
                    msg = f"{tag}: 导出失败 {r.stderr[-150:]}"
                    print(f"    x {msg}", flush=True)
                    vid_errors.append(msg)
                    continue

                d = dict(np.load(tmp_npz))
                d["frame_offset"] = np.array(info["start"], dtype=np.int32)
                d["camera_mode"] = np.array(cam_used)
                d["camera_trusted"] = np.array(cam_trusted)
                d["camera_note"] = np.array(cam_note)
                d["win_segments"] = np.array(members, dtype=np.int32)
                d["block_sig"] = np.array(block_sig)
                save_p = gem_dir / f"{tag}.npz"
                np.savez_compressed(save_p, **d)
                tmp_npz.unlink(missing_ok=True)
                seg_results.append({"file": save_p.name,
                                    "camera": cam_used,
                                    "trusted": cam_trusted,
                                    "note": cam_note})

            if seg_results:
                meta_p = gem_dir / f"seg{wi}_meta.json"
                meta_p.write_text(json.dumps({
                    "window": [ws, we],
                    "segments": members,
                    "camera_planned": camera,
                    "parts": seg_results,
                }, ensure_ascii=False, indent=2), encoding="utf-8")

        # D02：清理不属于当前窗口划分的陈旧 seg*.npz，避免新旧块混用
        for old_p in sorted(gem_dir.glob("seg*.npz")):
            if old_p.name not in expected_npzs:
                old_p.unlink(missing_ok=True)

        if vid_errors:
            stage_res.record_fail(vid, "; ".join(vid_errors))
        else:
            stage_res.record_ok(vid, {
                "frames": n,
                "n_windows": len(windows),
                "n_blocks": len(list(gem_dir.glob("seg*.npz"))) if gem_dir.exists() else 0,
                "sec": round(time.time() - _t_vid, 1),
            })

    print(f"\n{'='*74}")
    print("  完成")
    print(f"{'='*74}")
    for vid in sorted(index):
        vd = out / "gem" / vid
        if vd.exists():
            npzs = sorted(vd.glob("seg*.npz"))
            metas = sorted(vd.glob("seg*_meta.json"))
            cams = []
            for m in metas:
                md = json.loads(m.read_text(encoding="utf-8"))
                for p in md["parts"]:
                    cams.append(f"{p['camera']}{'' if p['trusted'] else '(不可信)'}")
            print(f"  {vid:<9} {len(npzs)} 块  相机: {cams}")

    return STG.finish("gem", out, stage_res, require_nonempty=bool(index))


if __name__ == "__main__":
    raise SystemExit(main())
