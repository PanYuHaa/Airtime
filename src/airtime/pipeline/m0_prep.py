#!/usr/bin/env python3
"""
预处理 v2（修正旋转与尺寸）

关键修正：
  1. **不再手动 transpose**：ffmpeg 默认按 rotation 元数据自动转正，显式 transpose 会叠加两次
  2. **短边 = 1080**：竖屏 → 1080x1920，横屏 → 1920x1080（用表达式自适应）
  3. **镜头切分保守化**：主镜头覆盖 < 60% 时保留整段（避免误切掉落地段）
  4. 转码后用 cv2 实测尺寸并校验，与 meta 一致
"""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .. import cfg as CFG
from .. import stage as STG
from .. import time_contract as TC
from ..cfg import DATA_DIR


def compute_source_sig(path: Path) -> str:
    """基于文件大小、mtime 与首尾 64KB 内容计算源视频签名（D01）。"""
    st = path.stat()
    h = hashlib.sha256()
    h.update(f"{st.st_size}:{st.st_mtime_ns}:".encode())
    with path.open("rb") as f:
        head = f.read(65536)
        h.update(head)
        if st.st_size > 65536:
            f.seek(max(0, st.st_size - 65536))
            h.update(f.read(65536))
    return h.hexdigest()[:20]


def compute_transcode_sig(vf: str, target_fps: int, short_side: int) -> str:
    """计算转码参数签名（D01）。"""
    h = hashlib.sha256()
    h.update(f"{vf}|fps={target_fps}|short={short_side}".encode())
    return h.hexdigest()[:20]

VIDEOS = DATA_DIR / "videos"
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


def _videos_cfg() -> dict:
    """惰性读视频清单：没配也不该在 import 时炸掉。"""
    try:
        return CFG.load_videos_config()
    except FileNotFoundError:
        return {}


def _auto_list(videos_dir: Path) -> list:
    """没给清单时，按目录里实际存在的视频自动生成。"""
    items = []
    if videos_dir.is_dir():
        for q in sorted(videos_dir.iterdir()):
            if q.suffix.lower() in VIDEO_EXTS:
                items.append({"id": q.stem, "file": q.name, "camera": "handheld"})
    return items


def probe(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate:stream_tags=rotate:stream_side_data=rotation",
         "-show_entries",
         "stream=color_transfer,color_primaries,pix_fmt",
         "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True)
    d = json.loads(r.stdout)
    s = d["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rot = 0
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(float(sd["rotation"])) % 360
    if rot == 0:
        rot = int(s.get("tags", {}).get("rotate", 0)) % 360
    dw, dh = (h, w) if rot in (90, 270) else (w, h)
    num, den = s["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    dur = float(d.get("format", {}).get("duration", 0))

    # HDR 判定：HLG(arib-std-b67) / PQ(smpte2084) 或 10bit
    tr = (s.get("color_transfer") or "").strip()
    pr = (s.get("color_primaries") or "").strip()
    pf = (s.get("pix_fmt") or "").strip()
    hdr = tr in ("arib-std-b67", "smpte2084") or pf.endswith("10le")
    return {"coded_w": w, "coded_h": h, "rotation": rot,
            "disp_w": dw, "disp_h": dh, "fps": fps, "duration": dur,
            "color_transfer": tr, "color_primaries": pr, "pix_fmt": pf,
            "hdr": bool(hdr), "hdr_transfer": tr if hdr else None}


def detect_cuts(video, mult=None, abs_min=None, sample_max=None):
    """保守镜头切分：只认非常强的突变。参数默认从 configs/pipeline.json 读取。"""
    sd_cfg = CFG.require("m0_preprocess", "shot_detect")
    if mult is None:
        mult = float(sd_cfg["mult"])
    if abs_min is None:
        abs_min = float(sd_cfg["abs_min"])
    if sample_max is None:
        sample_max = int(sd_cfg["sample_max"])

    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n < 20:
        cap.release()
        return [], n

    step = max(1, n // max(sample_max, 1))
    hists, idxs = [], []
    for i in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, im = cap.read()
        if not ok:
            break
        small = cv2.resize(im, (160, 90))
        h = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        hists.append(cv2.normalize(h, h).flatten())
        idxs.append(i)
    cap.release()

    if len(hists) < 3:
        return [], n

    diffs = [(idxs[i], float(np.linalg.norm(hists[i] - hists[i-1])))
             for i in range(1, len(hists))]
    ds = [d for _, d in diffs]
    med = float(np.median(ds))
    thr = max(med * mult, abs_min)
    cuts = [i for i, d in diffs if d > thr]
    return cuts, n


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=str(VIDEOS), help="视频文件夹")
    ap.add_argument("--list", default="", help="清单 videos.json（默认用项目自带的）")
    ap.add_argument("--out", default=str(CFG.default_out()), help="输出文件夹")
    ap.add_argument("--only", default="")
    ap.add_argument("--slowmo-factor", type=float, default=None,
                    help="慢放倍率（如 1.0=常速，4.0=4倍慢放；未指定时不确认真实物理时间）")
    a = ap.parse_args()

    target_fps = int(CFG.require("m0_preprocess", "target_fps"))
    short_side = int(CFG.require("m0_preprocess", "short_side"))
    hdr_model_in = CFG.require("m0_preprocess", "hdr.model_input")
    pq_tonemap = CFG.require("m0_preprocess", "hdr.pq_tonemap")
    sd_cfg = CFG.require("m0_preprocess", "shot_detect")
    min_shot_frames = int(sd_cfg["min_shot_frames"])
    main_shot_min_cover = float(sd_cfg["main_shot_min_cover"])

    videos_dir = Path(a.videos)
    out = Path(a.out)
    if a.list:
        list_doc = json.load(open(a.list, encoding="utf-8"))
        vcfg = list_doc if isinstance(list_doc, dict) else {"videos": list_doc}
    else:
        # 没给 --list 时读仓库配置；再没有就按目录里实际视频自动建清单
        vcfg = _videos_cfg()
        if not vcfg.get("videos"):
            vcfg = {"videos": _auto_list(videos_dir)}

    only = [x for x in a.only.split(",") if x]
    (out / "clips").mkdir(parents=True, exist_ok=True)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "frames").mkdir(parents=True, exist_ok=True)

    index = {}
    stage_res = STG.StageResult()

    for v in vcfg["videos"]:
        vid = v["id"]
        if only and vid not in only:
            continue

        src = videos_dir / v["file"]
        if not src.exists():
            print(f"  x {vid}: 源不存在 {src}", flush=True)
            stage_res.record_fail(vid, f"源视频不存在: {src}")
            continue

        dst = out / "clips" / f"{vid}.mp4"
        meta_p = out / "meta" / f"{vid}.json"
        _t_vid = time.time()

        camera = v.get("camera", "handheld")
        print(f"\n{'='*74}", flush=True)
        print(f"  {vid}: {v['file']} [{camera}]", flush=True)
        print(f"{'='*74}", flush=True)

        info = probe(src)
        print(f"  编码 {info['coded_w']}x{info['coded_h']}  旋转 {info['rotation']}°  "
              f"显示 {info['disp_w']}x{info['disp_h']}  {info['fps']:.1f}fps", flush=True)

        # 短边 = 1080 的表达（竖屏 1080x1920，横屏 1920x1080）
        #
        # HDR 处理（关键）：iPhone 的 HLG HDR（bt2020 + arib-std-b67 + 10bit）
        # 如果直接 `format=yuv420p` 转 8bit，等于把 HDR 数据当 SDR 用 ——
        # 结果是一大片灰白的雪、人物轮廓糊掉，看不清。
        # 【2026-11-23 定稿】给模型的输入**保持现状，不做色调映射**。
        # 参考实测 3 条 HLG（IMG_2617 / IMG_2606 / IMG_2451，各约 40 帧，
        # 跑 YOLOX + RTMPose-X）：
        #   A 不做映射(现状)  关键点置信度 0.794 / 0.665 / 0.769
        #   C 只换原色+矩阵    0.763 / 0.672 / 0.760
        #   H mobius npl1000  0.761 / 0.661 / 0.771
        #   M mobius npl100   0.730 / 0.645 / 0.745
        #   R reinhard        0.759 / 0.665 / 0.770
        #   检出率五种方案完全相同；置信度差 ≤0.03，不做映射往往最高。
        # 原因：iPhone 的 HLG 设计上「当 SDR 显示也基本正常」，
        #      模型看到的画面并没有坏到影响识别。
        # 已验收的 12 条（其中 5 条也是 HLG）就是按不做映射跑通的，不受影响。
        #
        # 「人看着发灰/过曝」是**播放器显示**的问题（重编码丢了色彩标签），
        # 已在渲染层解决：见 m8_overlay.py（产出视频跟随原片格式）。
        #
        # 但 PQ(smpte2084) 不同 —— 它不向下兼容，当普通视频看是错的，
        # 必须先色调映射再进模型。现有素材里没有 PQ，规则保留。
        tr_kind = (
            "pq" if info.get("hdr_transfer") == "smpte2084"
            else "hlg" if info.get("hdr")
            else "sdr"
        )
        in_mode = hdr_model_in[tr_kind]
        hdr_chain = ""
        if in_mode == "tonemap":
            op = pq_tonemap["operator"]
            npl = pq_tonemap["npl"]
            tin = "smpte2084" if tr_kind == "pq" else "arib-std-b67"
            hdr_chain = (f"zscale=tin={tin}:t=linear:npl={npl},"
                         "format=gbrpf32le,zscale=p=bt709,"
                         f"tonemap=tonemap={op}:desat=0,"
                         "zscale=t=bt709:m=bt709:r=tv,")
        vf = (hdr_chain +
              f"scale='if(gt(iw,ih),-2,{short_side})':'if(gt(iw,ih),{short_side},-2)'"
              f":flags=lanczos,fps={target_fps},format=yuv420p")

        if info.get("hdr"):
            branch = (f"{tr_kind.upper()} → {in_mode}"
                      + (f" ({pq_tonemap['operator']} npl={pq_tonemap['npl']})"
                         if in_mode == "tonemap" else ""))
            print(f"  HDR: {info['color_transfer']} / "
                  f"{info['color_primaries']} / {info['pix_fmt']}"
                  f" → {branch}", flush=True)

        source_sig = compute_source_sig(src)
        transcode_sig = compute_transcode_sig(vf, target_fps, short_side)
        prev_meta = None
        if meta_p.is_file():
            try:
                prev_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            except Exception:
                prev_meta = None

        cache_hit = (
            dst.is_file()
            and isinstance(prev_meta, dict)
            and prev_meta.get("source_sig") == source_sig
            and prev_meta.get("transcode_sig") == transcode_sig
        )

        if not cache_hit:
            if dst.is_file():
                print("  ↻ 源视频或转码参数已变更，重新转码", flush=True)
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
                   "-vf", vf, "-fps_mode", "cfr",
                   "-c:v", "libx264", "-crf", "18", "-preset", "fast",
                   # 显式写 bt709 标签，避免播放器各自猜色彩
                   "-color_primaries", "bt709", "-color_trc", "bt709",
                   "-colorspace", "bt709", "-color_range", "tv",
                   "-an", str(dst)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                err = r.stderr[-300:]
                print(f"  x 转码失败: {err}", flush=True)
                stage_res.record_fail(vid, f"ffmpeg 转码失败: {err}")
                continue
            print("  ✓ 转码", flush=True)
        else:
            print("  -- 命中缓存（source_sig / transcode_sig 一致）", flush=True)

        # 实测输出尺寸
        cap = cv2.VideoCapture(str(dst))
        ow = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        oh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        on = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        # 校验方向
        expect_portrait = info["disp_h"] > info["disp_w"]
        got_portrait = oh > ow
        orient_ok = expect_portrait == got_portrait
        print(f"  输出 {ow}x{oh}, {on} 帧  "
              f"{'竖屏' if got_portrait else '横屏'} {'✓' if orient_ok else '✗ 方向错误'}",
              flush=True)

        # 镜头切分（保守）
        cuts, _ = detect_cuts(
            dst,
            mult=float(sd_cfg["mult"]),
            abs_min=float(sd_cfg["abs_min"]),
            sample_max=int(sd_cfg["sample_max"]),
        )
        if cuts:
            bounds = [0] + cuts + [on]
            segs = [(bounds[i], bounds[i+1]-1) for i in range(len(bounds)-1)]
            segs = [(s, e) for s, e in segs if e - s + 1 >= min_shot_frames]
            if segs:
                main = max(segs, key=lambda x: x[1]-x[0])
                cover = (main[1]-main[0]+1) / on
                if cover < main_shot_min_cover:
                    print(f"  切分: {len(segs)} 段, 主镜头仅 {cover*100:.0f}% → 保留整段", flush=True)
                    main = (0, on-1)
                else:
                    print(f"  切分: {len(segs)} 段, 主镜头 {main[0]}-{main[1]} "
                          f"({cover*100:.0f}%)", flush=True)
            else:
                main = (0, on-1)
        else:
            main = (0, on-1)
            print("  切分: 单镜头", flush=True)

        # 构建精确时序契约（源帧号 / PTS / VFR 检测 / 慢放倍率）
        slowmo = v.get("slowmo_factor") if v.get("slowmo_factor") is not None else a.slowmo_factor
        src_tl = TC.probe_source_timeline(src)
        t_contract = TC.build_time_contract(src_tl, clip_frames=on, clip_fps=target_fps, slowmo_factor=slowmo)
        (out / "frames" / f"{vid}.json").write_text(
            json.dumps(t_contract, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        meta = {
            "video": vid, "file": v["file"],
            "source_path": str(src.resolve()),
            "source_sig": source_sig,
            "transcode_sig": transcode_sig,
            "camera": camera, "static_cam": camera == "tripod",
            "time_contract": t_contract["summary"],
            "rotation_deg": info["rotation"],
            "coded_size": [info["coded_w"], info["coded_h"]],
            "display_size": [info["disp_w"], info["disp_h"]],
            "output_size": [ow, oh],
            "orientation": "portrait" if got_portrait else "landscape",
            "fps": target_fps, "frames": on,
            "duration": round(on / target_fps, 3),
            "main_shot": [main[0], main[1]],
            "main_shot_frames": main[1] - main[0] + 1,
            "shot_cuts": cuts,
            "source_fps": round(info["fps"], 2),
            "source_hdr": bool(info.get("hdr")),
            "source_color": {
                "transfer": info.get("color_transfer"),
                "primaries": info.get("color_primaries"),
                "pix_fmt": info.get("pix_fmt"),
            },
            # 这个字段记的是「进模型时做了什么」，不是渲染输出。
            # HLG 进模型是不做映射（实测识别最好），所以记 passthrough；
            # 以前一律写 mobius 是错的 —— 与 configs 里 model_input.hlg=passthrough
            # 相互矛盾，会让看包的人以为模型输入被映射过。
            "hdr_tonemap": (
                "passthrough (HLG 原样进模型；实测不映射识别最好)"
                if info.get("hdr_transfer") != "smpte2084"
                else "mobius (PQ→linear npl=1000→BT.709；PQ 不向下兼容，必须映射)"
            ) if info.get("hdr") else None,
            "render_sdr_share_tonemap": (
                "hable npl=203 (HLG→linear→BT.709；苹果系统转换 ΔE 5.7)"
                if info.get("hdr_transfer") != "smpte2084"
                else "hable npl=203 (PQ→linear→BT.709)"
            ) if info.get("hdr") else None,
            "sec": round(time.time() - _t_vid, 1),
        }
        if cache_hit and isinstance(prev_meta, dict) and "target_suspect" in prev_meta:
            meta["target_suspect"] = prev_meta["target_suspect"]
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                          encoding="utf-8")
        index[vid] = meta
        stage_res.record_ok(vid, meta)

    (out / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")

    if only:
        for req_vid in only:
            if req_vid not in index and not any(f["video"] == req_vid for f in stage_res.failed):
                stage_res.record_fail(req_vid, "清单中未找到该视频 ID")

    print(f"\n{'='*74}")
    print(f"  完成 {len(index)} 条")
    print(f"{'='*74}")
    print(f"\n{'视频':<9} {'旋转':>4} {'编码':<11} {'输出':<11} {'方向':<6} {'帧':>4} {'主镜头':<12}", flush=True)
    print("-" * 70, flush=True)
    bad = []
    for vid, m in index.items():
        o = m["output_size"]
        ms = m["main_shot"]
        print(f"{vid:<9} {m['rotation_deg']:>3}° {m['coded_size'][0]}x{m['coded_size'][1]:<6} "
              f"{o[0]}x{o[1]:<6} {m['orientation'][:5]:<6} {m['frames']:>4} "
              f"{ms[0]}-{ms[1]}", flush=True)
        if o[0] != short_side and o[1] != short_side:
            bad.append(f"{vid}: 短边非 {short_side}")
    if bad:
        print(f"\n⚠ {bad}")
    else:
        print(f"\n✓ 全部短边 = {short_side}")
    return STG.finish("prep", out, stage_res, require_nonempty=True)


if __name__ == "__main__":
    raise SystemExit(main())
