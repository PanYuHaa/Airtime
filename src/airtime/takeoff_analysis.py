"""Airtime M7 滑雪起跳走线与膝关节发力分析核心库。

纯 NumPy + OpenCV 确定性实现（不依赖 torch / matplotlib / scipy），包含：
1. GEM-X 3D 序列重叠拼接（j3d_cam / j3d_world / R_w2c / K / contact）；
2. 移动/跟拍镜头背景光流 + RANSAC 单应性/仿射运动补偿（屏蔽人物框 + 白雪安全降级）；
3. 多段起跳/离台事件自动检测（融合足部 contact 信号与背景补偿垂向运动学弧线）；
4. 髋中心沿 3D 重力方向（回退 2D 竖直方向）垂落到雪面的地面走线投影；
5. 3D/2D 膝关节内角（左/右/综合）、起跳充分度分级、有效蹬伸耗时 t_10_90、
   爆发/持续发力模式分类（严格遵守 time_contract 慢放契约）。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import cfg as CFG

SCHEMA_VERSION = "airtime.takeoff_analysis.v1"

# SOMA 77 关键下肢与躯干关节索引（与 configs/joint_names.json 一致）
_SOMA_DEFAULT_IDX = {
    "Hips": 0,
    "Head": 6,
    "LeftLeg": 67,
    "LeftShin": 68,
    "LeftFoot": 69,
    "LeftToeBase": 70,
    "LeftToeEnd": 71,
    "RightLeg": 72,
    "RightShin": 73,
    "RightFoot": 74,
    "RightToeBase": 75,
    "RightToeEnd": 76,
}

FOOT_JOINTS = (
    "LeftFoot",
    "RightFoot",
    "LeftToeBase",
    "RightToeBase",
    "LeftToeEnd",
    "RightToeEnd",
)

POP_GRADE_LABELS: dict[str, tuple[str, str]] = {
    "full_pop": ("起跳充分", "FULL POP"),
    "partial_pop": ("起跳不充分", "PARTIAL POP"),
    "no_pop": ("未起跳", "NO POP"),
    "absorb": ("下压吸收", "ABSORB"),
    "unknown": ("数据不足", "INSUFFICIENT"),
}

POWER_TYPE_LABELS: dict[str, tuple[str, str]] = {
    "explosive": ("爆发发力", "EXPLOSIVE"),
    "sustained": ("持续发力", "SUSTAINED"),
    "progressive": ("渐进发力", "PROGRESSIVE"),
    "none": ("无主动发力", "NO DRIVE"),
}


def _soma_indices() -> dict[str, int]:
    """从 configs/joint_names.json 解析 SOMA 关节索引，缺失时使用标准映射。"""
    try:
        names = json.loads(CFG.SOMA_JOINT_NAMES.read_text(encoding="utf-8"))
        if isinstance(names, list) and len(names) == 77:
            return {nm: i for i, nm in enumerate(names)}
    except Exception:
        pass
    return dict(_SOMA_DEFAULT_IDX)


def default_takeoff_config() -> dict[str, Any]:
    """读取 configs/pipeline.json 中的 m7_takeoff 配置段。"""
    return CFG.load_pipeline_config()["m7_takeoff"]


# ============================================================================
# 基础几何与平滑工具
# ============================================================================


def _orthonormalize_rotation(mat: np.ndarray) -> np.ndarray:
    """用 SVD 将加权混合后的 3x3 旋转矩阵投影回 SO(3)。"""
    u, _, vt = np.linalg.svd(mat)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r.astype(np.float32)


def _binomial_smooth_1d(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """零相位二项式平滑（跳过 NaN，不跨连续有效段混合）。"""
    out = np.asarray(arr, dtype=np.float64).copy()
    n = len(out)
    w = int(window)
    if n < 3 or w < 3:
        return out
    if w % 2 == 0:
        w += 1
    half = w // 2
    kern = np.array([math.comb(w - 1, i) for i in range(w)], dtype=np.float64)
    kern /= kern.sum()

    # 按连续有限值段独立平滑
    finite = np.isfinite(out)
    k = 0
    while k < n:
        if not finite[k]:
            k += 1
            continue
        s = k
        while k < n and finite[k]:
            k += 1
        e = k  # [s, e)
        seg = out[s:e]
        L = len(seg)
        if L < 3:
            continue
        sm = np.empty(L, dtype=np.float64)
        for i in range(L):
            lo = max(0, i - half)
            hi = min(L, i + half + 1)
            kw = kern[half - (i - lo) : half + (hi - i)]
            kw_sum = kw.sum()
            sm[i] = float(np.sum(seg[lo:hi] * kw) / kw_sum) if kw_sum > 0 else float(seg[i])
        out[s:e] = sm
    return out


def _central_derivative(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    """在有限值有效帧上用时间中心差分计算一阶导数。"""
    n = len(values)
    vel = np.full(n, np.nan, dtype=np.float64)
    for k in range(n):
        if not np.isfinite(values[k]):
            continue
        has_prev = k > 0 and np.isfinite(values[k - 1])
        has_next = k + 1 < n and np.isfinite(values[k + 1])
        if has_prev and has_next:
            dt = float(times[k + 1] - times[k - 1])
            if dt > 1e-9:
                vel[k] = (float(values[k + 1]) - float(values[k - 1])) / dt
        elif has_next:
            dt = float(times[k + 1] - times[k])
            if dt > 1e-9:
                vel[k] = (float(values[k + 1]) - float(values[k])) / dt
        elif has_prev:
            dt = float(times[k] - times[k - 1])
            if dt > 1e-9:
                vel[k] = (float(values[k]) - float(values[k - 1])) / dt
    return vel


def compute_interior_angle_deg(
    p_hip: np.ndarray,
    p_knee: np.ndarray,
    p_ankle: np.ndarray,
) -> float | None:
    """计算膝关节内角（度）：伸直=180°，屈膝下蹲减小。支持 2D 或 3D 坐标。"""
    a = np.asarray(p_hip, dtype=np.float64)
    b = np.asarray(p_knee, dtype=np.float64)
    c = np.asarray(p_ankle, dtype=np.float64)
    if not (np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(c).all()):
        return None
    u = a - b
    v = c - b
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu < 1e-6 or nv < 1e-6:
        return None
    cos_val = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def warp_point_2d(H: np.ndarray, pt: tuple[float, float] | np.ndarray) -> tuple[float, float] | None:
    """用 3x3 单应性/仿射矩阵 H 将 2D 点从前一帧映射到当前帧。"""
    x, y = float(pt[0]), float(pt[1])
    w = float(H[2, 0] * x + H[2, 1] * y + H[2, 2])
    if abs(w) < 1e-6 or not math.isfinite(w):
        return None
    nx = float((H[0, 0] * x + H[0, 1] * y + H[0, 2]) / w)
    ny = float((H[1, 0] * x + H[1, 1] * y + H[1, 2]) / w)
    if not (math.isfinite(nx) and math.isfinite(ny)):
        return None
    return (nx, ny)


def _extract_time_axes(
    n_frames: int,
    fps: float,
    time_contract: dict[str, Any] | None,
) -> tuple[np.ndarray, np.ndarray | None, bool, float | None]:
    """提取播放时间轴与真实物理时间轴（严格遵守 time_contract 契约）。"""
    play_t = np.arange(n_frames, dtype=np.float64) / max(float(fps), 1e-6)
    if not isinstance(time_contract, dict):
        return play_t, None, False, None

    summary = time_contract.get("summary") or {}
    frames = time_contract.get("frames") or []
    confirmed = bool(summary.get("real_time_confirmed", False))
    slowmo = summary.get("slowmo_factor")

    if frames:
        for item in frames:
            if not isinstance(item, dict) or item.get("i") is None:
                continue
            k = int(item["i"])
            if 0 <= k < n_frames and item.get("playback_time_s") is not None:
                play_t[k] = float(item["playback_time_s"])

    if confirmed and slowmo is not None and float(slowmo) > 0:
        real_t = play_t / float(slowmo)
        if frames:
            for item in frames:
                if not isinstance(item, dict) or item.get("i") is None:
                    continue
                k = int(item["i"])
                if 0 <= k < n_frames and item.get("real_time_s") is not None:
                    real_t[k] = float(item["real_time_s"])
        return play_t, real_t, True, float(slowmo)

    return play_t, None, False, None


# ============================================================================
# 1. GEM-X 3D 序列重叠拼接
# ============================================================================


def _reduce_contact_array(contact: np.ndarray) -> np.ndarray:
    """将 GEM-X contact 静态置信度规约为逐帧足部触地概率 [0, 1]。"""
    arr = np.asarray(contact, dtype=np.float32)
    if arr.ndim == 1:
        return np.clip(arr, 0.0, 1.0)
    if arr.ndim >= 2:
        flat = arr.reshape(arr.shape[0], -1)
        # GEM-X static_conf_logits 前 4 个通道对应左右脚踝/脚趾触地置信度
        n_foot = min(4, flat.shape[1])
        return np.clip(np.nanmax(flat[:, :n_foot], axis=1), 0.0, 1.0)
    return np.full((0,), np.nan, dtype=np.float32)


def load_stitched_gem_3d(
    gem_dir: Path,
    n_frames: int,
    overlap_frames: int = 30,
) -> dict[str, np.ndarray] | None:
    """读取并拼接 gem/<vid>/seg*.npz 为逐帧连续 3D 序列。"""
    if not gem_dir.is_dir():
        return None

    blocks: list[dict[str, Any]] = []
    for seg_p in sorted(gem_dir.glob("seg*.npz")):
        if seg_p.name.endswith("_meta.npz"):
            continue
        with np.load(seg_p, allow_pickle=True) as d:
            if "j3d_cam" not in d:
                continue
            off = int(d["frame_offset"]) if "frame_offset" in d else 0
            j3d_cam = np.asarray(d["j3d_cam"], dtype=np.float32)
            L = len(j3d_cam)
            j3d_world = (
                np.asarray(d["j3d_world"], dtype=np.float32)
                if "j3d_world" in d
                else np.full_like(j3d_cam, np.nan)
            )
            R_w2c = (
                np.asarray(d["R_w2c"], dtype=np.float32)
                if "R_w2c" in d
                else np.broadcast_to(np.eye(3, dtype=np.float32), (L, 3, 3)).copy()
            )
            K = (
                np.asarray(d["K"], dtype=np.float32)
                if "K" in d
                else np.full((L, 3, 3), np.nan, dtype=np.float32)
            )
            contact = (
                _reduce_contact_array(d["contact"])
                if "contact" in d
                else np.full((L,), np.nan, dtype=np.float32)
            )
            trusted = bool(d["camera_trusted"]) if "camera_trusted" in d else True
            blocks.append(
                {
                    "offset": off,
                    "len": L,
                    "j3d_cam": j3d_cam,
                    "j3d_world": j3d_world,
                    "R_w2c": R_w2c,
                    "K": K,
                    "contact": contact,
                    "trusted": trusted,
                }
            )

    if not blocks:
        return None

    blocks.sort(key=lambda b: b["offset"])

    j3d_cam_out = np.full((n_frames, 77, 3), np.nan, dtype=np.float32)
    j3d_world_out = np.full((n_frames, 77, 3), np.nan, dtype=np.float32)
    R_w2c_out = np.full((n_frames, 3, 3), np.nan, dtype=np.float32)
    K_out = np.full((n_frames, 3, 3), np.nan, dtype=np.float32)
    contact_out = np.full((n_frames,), np.nan, dtype=np.float32)
    trusted_out = np.zeros((n_frames,), dtype=bool)

    for i, b in enumerate(blocks):
        s = b["offset"]
        L = b["len"]
        e = s + L - 1
        w = np.ones(L, dtype=np.float32)

        if i > 0:
            prev = blocks[i - 1]
            prev_e = prev["offset"] + prev["len"] - 1
            ov = prev_e - s + 1
            if ov > 0:
                ov_len = min(ov, max(1, overlap_frames), L)
                for k in range(ov_len):
                    w[k] = (k + 1) / (ov_len + 1)

        if i < len(blocks) - 1:
            nxt = blocks[i + 1]
            ov = e - nxt["offset"] + 1
            if ov > 0:
                ov_len = min(ov, max(1, overlap_frames), L)
                for k in range(ov_len):
                    idx = L - 1 - k
                    if idx >= 0:
                        w[idx] *= 1.0 - (k + 1) / (ov_len + 1)

        for k in range(L):
            gk = s + k
            if gk < 0 or gk >= n_frames:
                continue
            ww = float(w[k])

            jc = b["j3d_cam"][k]
            if np.isfinite(jc).all():
                if np.isfinite(j3d_cam_out[gk]).all():
                    j3d_cam_out[gk] = j3d_cam_out[gk] * (1.0 - ww) + jc * ww
                else:
                    j3d_cam_out[gk] = jc

            jw = b["j3d_world"][k]
            if np.isfinite(jw).all():
                if np.isfinite(j3d_world_out[gk]).all():
                    j3d_world_out[gk] = j3d_world_out[gk] * (1.0 - ww) + jw * ww
                else:
                    j3d_world_out[gk] = jw

            rk = b["R_w2c"][k]
            if np.isfinite(rk).all():
                if np.isfinite(R_w2c_out[gk]).all():
                    R_w2c_out[gk] = _orthonormalize_rotation(R_w2c_out[gk] * (1.0 - ww) + rk * ww)
                else:
                    R_w2c_out[gk] = rk

            kk = b["K"][k]
            if np.isfinite(kk).all():
                if np.isfinite(K_out[gk]).all():
                    K_out[gk] = K_out[gk] * (1.0 - ww) + kk * ww
                else:
                    K_out[gk] = kk

            ck = b["contact"][k]
            if np.isfinite(ck):
                if np.isfinite(contact_out[gk]):
                    contact_out[gk] = contact_out[gk] * (1.0 - ww) + ck * ww
                else:
                    contact_out[gk] = ck

            trusted_out[gk] = bool(b["trusted"])

    return {
        "j3d_cam": j3d_cam_out,
        "j3d_world": j3d_world_out,
        "R_w2c": R_w2c_out,
        "K": K_out,
        "foot_contact": contact_out,
        "camera_trusted": trusted_out,
    }


# ============================================================================
# 2. 移动/跟拍镜头背景单应性估计（屏蔽人物框 + 安全降级）
# ============================================================================


def _expand_bbox(
    bbox: list[float] | None,
    w: int,
    h: int,
    pad_ratio: float,
) -> tuple[int, int, int, int] | None:
    if not bbox or len(bbox) < 4:
        return None
    x0, y0, x1, y1 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    bh = max(y1 - y0, 1.0)
    pad = bh * pad_ratio
    return (
        max(0, int(math.floor(x0 - pad))),
        max(0, int(math.floor(y0 - pad))),
        min(w, int(math.ceil(x1 + pad))),
        min(h, int(math.ceil(y1 + pad))),
    )


def _is_valid_homography(
    H: np.ndarray | None,
    img_w: int,
    img_h: int,
    cfg: dict[str, Any],
) -> bool:
    if H is None or H.shape != (3, 3) or not np.isfinite(H).all():
        return False
    if abs(float(H[2, 2])) < 1e-6:
        return False
    Hn = H / H[2, 2]

    # 防止透视项发散导致画面四角符号翻转
    max_persp = float(cfg.get("max_persp_norm", 0.002))
    if math.hypot(float(Hn[2, 0]), float(Hn[2, 1])) > max_persp:
        return False
    if abs(float(Hn[2, 0])) * img_w + abs(float(Hn[2, 1])) * img_h > 0.35:
        return False

    A = Hn[:2, :2]
    det = float(np.linalg.det(A))
    if det <= 0:
        return False
    u, s, vt = np.linalg.svd(A)
    s_min = float(cfg.get("scale_min", 0.92))
    s_max = float(cfg.get("scale_max", 1.08))
    if float(s.min()) < s_min or float(s.max()) > s_max:
        return False

    R = u @ vt
    rot_deg = abs(math.degrees(math.atan2(float(R[1, 0]), float(R[0, 0]))))
    if rot_deg > float(cfg.get("max_rot_deg_per_frame", 8.0)):
        return False

    # 帧间平移不能超过画面对角线的 35%
    tx, ty = float(Hn[0, 2]), float(Hn[1, 2])
    if math.hypot(tx, ty) > 0.35 * math.hypot(img_w, img_h):
        return False

    return True


def compute_athlete_travel_priors(
    skel_frames: list[dict[str, Any]],
    tracking: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """提取每帧运动员脚底支撑面高度 feet_y，供脚底支撑带掩码精确定位道具/雪坡。

    注：自由式滑雪上道具存在正滑、倒滑（switch）与 90° 横板（boardslide），
    因此「人的整体走向」先验不由脆弱的脚尖朝向推断，而是由 ``estimate_frame_homographies``
    依据动量守恒从助滑单层一致帧自动累积维护。
    """
    n = len(skel_frames)
    priors: list[dict[str, Any]] = []
    for k in range(n):
        fd = skel_frames[k]
        trk = tracking[k] if k < len(tracking) else {}
        bbox = trk.get("bbox")
        joints = fd.get("joints") if fd.get("status") == "skeleton" else None

        fy_vals: list[float] = []
        if isinstance(joints, dict):
            for nm in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase", "LeftToeEnd", "RightToeEnd"):
                p = joints.get(nm)
                if p is not None and np.isfinite(p).all():
                    fy_vals.append(float(p[1]))

        if fy_vals:
            fy: float | None = float(np.percentile(fy_vals, 75))
        elif bbox and len(bbox) >= 4:
            fy = float(bbox[3])
        else:
            fy = None
        priors.append({"i": k, "feet_y": fy})
    return priors


def _fit_two_cluster_translation(
    disp: np.ndarray,
    min_inliers: int,
) -> list[dict[str, Any]]:
    """对脚底支撑带光流位移做确定性双簇 2D 纯平移 RANSAC（无绕图像原点旋转放大失真）。"""
    n_total = len(disp)
    if n_total < min_inliers:
        return []
    cands: list[dict[str, Any]] = []
    rem = np.ones(n_total, dtype=bool)

    for cluster_idx in range(2):
        idx_r = np.where(rem)[0]
        req_n = min_inliers if cluster_idx == 0 else max(min_inliers, int(n_total * 0.18))
        if len(idx_r) < req_n:
            break
        sub = disp[idx_r]
        best_inl: np.ndarray | None = None
        best_v: np.ndarray | None = None
        step = max(1, len(sub) // 28)
        for ci in range(0, len(sub), step):
            v = sub[ci]
            thr = max(4.5, 0.16 * float(np.linalg.norm(v)) + 3.0)
            inl = np.linalg.norm(sub - v, axis=1) <= thr
            if best_inl is None or int(inl.sum()) > int(best_inl.sum()):
                best_inl = inl
                best_v = np.median(sub[inl], axis=0)

        if best_inl is None or best_v is None or int(best_inl.sum()) < req_n:
            break
        # 用簇中位数再精修一次内点集
        thr_ref = max(4.5, 0.16 * float(np.linalg.norm(best_v)) + 3.0)
        inl_ref = np.linalg.norm(sub - best_v, axis=1) <= thr_ref
        n_inl = int(inl_ref.sum())
        if n_inl < req_n:
            break
        v_med = np.median(sub[inl_ref], axis=0)
        tx, ty = float(v_med[0]), float(v_med[1])
        H_tr = np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
        ratio = n_inl / max(n_total, 1)
        conf = min(1.0, 0.5 * ratio + 0.5 * min(1.0, n_inl / max(min_inliers * 3.0, 1.0)))
        cands.append(
            {
                "H": H_tr,
                "inliers": n_inl,
                "inlier_ratio": round(ratio, 4),
                "stab_conf": round(conf, 4),
                "status": "ok",
                "n_clusters": 1,
            }
        )
        rem[idx_r[inl_ref]] = False

    if len(cands) == 2:
        d_sep = math.hypot(
            float(cands[0]["H"][0, 2] - cands[1]["H"][0, 2]),
            float(cands[0]["H"][1, 2] - cands[1]["H"][1, 2]),
        )
        if d_sep < 8.0:
            cands = [cands[0]]
        else:
            for c in cands:
                c["n_clusters"] = 2
    return cands


def estimate_pair_homography(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    prev_bbox: list[float] | None,
    curr_bbox: list[float] | None,
    cfg: dict[str, Any],
    *,
    feet_y: float | None = None,
    expected_surface_dir: tuple[float, float] | None = None,
    expected_surface_speed: float = 0.0,
    prev_motion: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """估计相邻两帧支撑面（雪坡/道具）运动变换 H_{prev->curr}，结合人的整体走向排除远景视差。

    核心策略：
    1. 检测 CFR 重复帧直接返回 ``status="duplicate"``；
    2. 在严格脚底支撑带（``y ∈ [feet_y - 0.05*bh, feet_y + 0.65*bh]``）做 CLAHE + 大窗 LK +
       **2D 纯平移双簇 RANSAC**，彻底消除绕图像左上角旋转放大失真并隔绝上方酒店/天空；
    3. 当出现近景道具快层与远景背景慢层时，结合 ``expected_surface_dir``（由入台前助滑段动量
       维护的整体走向先验）与「禁止支撑面往天上飘」物理约束自动锁定真实道具/雪面层；
    4. 脚底带特征不足时回退全背景 4-DoF 相似变换，无纹理白雪安全降级 ``status="degraded"``。
    """
    img_h, img_w = prev_gray.shape[:2]
    ident = np.eye(3, dtype=np.float64)

    dup_thr = float(cfg.get("duplicate_frame_diff_thr", 0.8))
    scene_cut_thr = float(cfg.get("scene_cut_diff_thr", 42.0))
    mean_diff = float(np.mean(cv2.absdiff(prev_gray, curr_gray)))
    if mean_diff < dup_thr:
        return {
            "H": ident,
            "inliers": 0,
            "inlier_ratio": 1.0,
            "stab_conf": 1.0,
            "status": "duplicate",
            "n_clusters": 1,
        }
    if mean_diff >= scene_cut_thr:
        return {
            "H": ident,
            "inliers": 0,
            "inlier_ratio": 0.0,
            "stab_conf": 0.0,
            "status": "scene_cut",
            "n_clusters": 0,
        }

    if bool(cfg.get("use_clahe", True)):
        if float(np.std(prev_gray)) < 1.5 or float(np.std(curr_gray)) < 1.5:
            return {
                "H": ident,
                "inliers": 0,
                "inlier_ratio": 0.0,
                "stab_conf": 0.0,
                "status": "degraded",
                "n_clusters": 0,
            }
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        g0 = clahe.apply(prev_gray)
        g1 = clahe.apply(curr_gray)
    else:
        g0, g1 = prev_gray, curr_gray

    base_mask = np.full((img_h, img_w), 255, dtype=np.uint8)
    if img_h > 8 and img_w > 8:
        base_mask[:2, :] = 0
        base_mask[-2:, :] = 0
        base_mask[:, :2] = 0
        base_mask[:, -2:] = 0

    pad_ratio = float(cfg.get("bbox_mask_pad_ratio", 0.14))
    pb = _expand_bbox(prev_bbox, img_w, img_h, pad_ratio)
    cb = _expand_bbox(curr_bbox, img_w, img_h, pad_ratio)
    if pb is not None:
        base_mask[pb[1] : pb[3], pb[0] : pb[2]] = 0

    min_inliers = int(cfg.get("min_inliers", 10))
    min_inlier_ratio = float(cfg.get("min_inlier_ratio", 0.32))
    fb_max = float(cfg.get("fb_err_max_px", 2.0))
    reproj_thr = float(cfg.get("ransac_reproj_thr_px", 3.5))
    max_shift = 0.30 * math.hypot(img_w, img_h)

    high_res = max(img_h, img_w) >= 900
    lk_params = dict(
        winSize=(31, 31) if high_res else (21, 21),
        maxLevel=4 if high_res else 3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, 0.03),
    )

    def _track_points(region_mask: np.ndarray, q_level: float) -> tuple[np.ndarray, np.ndarray] | None:
        pts0 = cv2.goodFeaturesToTrack(
            g0,
            maxCorners=int(cfg.get("max_corners", 280)),
            qualityLevel=q_level,
            minDistance=float(cfg.get("min_distance_px", 14)),
            mask=region_mask,
        )
        if pts0 is None or len(pts0) < min_inliers:
            return None
        pts1, st_f, _ = cv2.calcOpticalFlowPyrLK(g0, g1, pts0, None, **lk_params)
        if pts1 is None or st_f is None:
            return None
        pts0_back, st_b, _ = cv2.calcOpticalFlowPyrLK(g1, g0, pts1, None, **lk_params)
        if pts0_back is None or st_b is None:
            return None

        p0 = pts0.reshape(-1, 2)
        p1 = pts1.reshape(-1, 2)
        pb_pts = pts0_back.reshape(-1, 2)
        fb_err = np.linalg.norm(p0 - pb_pts, axis=1)

        keep = (
            (st_f.reshape(-1) == 1)
            & (st_b.reshape(-1) == 1)
            & (fb_err <= fb_max)
            & (p1[:, 0] >= 0)
            & (p1[:, 0] < img_w)
            & (p1[:, 1] >= 0)
            & (p1[:, 1] < img_h)
        )
        if cb is not None:
            in_curr_box = (
                (p1[:, 0] >= cb[0])
                & (p1[:, 0] <= cb[2])
                & (p1[:, 1] >= cb[1])
                & (p1[:, 1] <= cb[3])
            )
            keep &= ~in_curr_box
        src, dst = p0[keep], p1[keep]
        if len(src) < min_inliers:
            return None
        return src, dst

    def _score_candidate(cand: dict[str, Any]) -> float:
        tx = float(cand["H"][0, 2])
        ty = float(cand["H"][1, 2])
        spd = math.hypot(tx, ty)
        score = 0.40 * float(cand["inlier_ratio"]) + 0.25 * min(1.0, cand["inliers"] / 45.0)

        # 物理约束：承托滑雪者的道具/雪坡不会纯向上往天上飘（远景建筑下坡俯仰视差特征）
        if ty < -5.0 and abs(ty) > abs(tx) * 1.05:
            score -= 0.75

        # 结合「人的整体走向」动量先验打分（顺应入台滑行流向大幅加分）
        if expected_surface_dir is not None and spd > 2.5:
            ex, ey = expected_surface_dir
            cos_align = (tx * ex + ty * ey) / spd
            score += 0.75 * cos_align

        # 相邻帧速度连续性打分（保持锁定在同一支撑面深度层）
        if prev_motion is not None:
            px, py = prev_motion
            p_spd = math.hypot(px, py)
            if p_spd > 4.0 and spd > 2.5:
                cos_prev = (tx * px + ty * py) / (spd * p_spd)
                score += 0.35 * cos_prev
        return score

    # 第 1 级：脚底紧贴支撑面带（道具本体 + 脚下雪坡）纯平移双簇 RANSAC
    above_ratio = float(cfg.get("support_band_above_feet_ratio", 0.05))
    bh_est = float(cb[3] - cb[1]) if cb is not None else float(img_h * 0.25)
    if feet_y is not None:
        sup_y0 = int(round(feet_y - above_ratio * bh_est))
        sup_y1 = int(round(feet_y + 0.65 * bh_est))
    elif cb is not None:
        sup_y0 = int(round(cb[3] - above_ratio * bh_est))
        sup_y1 = int(round(cb[3] + 0.65 * bh_est))
    else:
        sup_y0 = int(round(img_h * float(cfg.get("snow_region_top_ratio", 0.50))))
        sup_y1 = img_h - 4
    sup_y0 = max(0, min(img_h - 100, sup_y0))
    sup_y1 = min(img_h - 2, max(sup_y0 + 100, sup_y1))

    fallback_macro_spd_min = float(cfg.get("fallback_macro_speed_min_px", 15.0))
    fallback_min_cos = float(cfg.get("fallback_min_cos_align", 0.15))

    if sup_y1 - sup_y0 >= 80:
        sup_mask = base_mask.copy()
        if sup_y0 > 0:
            sup_mask[:sup_y0, :] = 0
        if sup_y1 < img_h:
            sup_mask[sup_y1:, :] = 0
        tracked = _track_points(sup_mask, float(cfg.get("snow_quality_level", 0.004)))
        if tracked is not None:
            src_s, dst_s = tracked
            disp = dst_s - src_s
            cands = [
                c
                for c in _fit_two_cluster_translation(disp, min_inliers=min_inliers)
                if math.hypot(float(c["H"][0, 2]), float(c["H"][1, 2])) <= max_shift
            ]
            if cands:
                # 单簇或关闭双层时取主簇；双簇（道具快层 vs 远景慢层）按人的整体走向择优
                use_two_layer = bool(cfg.get("two_layer_ransac", True))
                chosen = cands[0] if (len(cands) == 1 or not use_two_layer) else max(cands, key=_score_candidate)
                ctx, cty = float(chosen["H"][0, 2]), float(chosen["H"][1, 2])
                cspd = math.hypot(ctx, cty)
                reversed_outlier = False
                if (
                    expected_surface_dir is not None
                    and expected_surface_speed >= fallback_macro_spd_min
                    and cspd > 4.0
                ):
                    cos_c = (ctx * expected_surface_dir[0] + cty * expected_surface_dir[1]) / cspd
                    if cos_c < -0.35:
                        reversed_outlier = True
                if not reversed_outlier:
                    chosen["layer"] = "support"
                    return chosen

    # 第 2 级：回退全画面背景 4-DoF 相似变换 RANSAC
    tracked_full = _track_points(base_mask, float(cfg.get("quality_level", 0.01)))
    if tracked_full is not None:
        src_f, dst_f = tracked_full
        aff, inl_aff = cv2.estimateAffinePartial2D(
            src_f,
            dst_f,
            method=cv2.RANSAC,
            ransacReprojThreshold=reproj_thr,
        )
        if aff is not None and inl_aff is not None:
            H_aff = np.eye(3, dtype=np.float64)
            H_aff[:2, :] = aff
            n_inl = int(inl_aff.sum())
            ratio = n_inl / max(len(src_f), 1)
            if n_inl >= min_inliers and ratio >= min_inlier_ratio and _is_valid_homography(H_aff, img_w, img_h, cfg):
                # 近景高速跟拍遇到雪雾/白雪缺特征时，禁止远景酒店反向摇摄视差冒充雪面位移，安全降级由卡尔曼-RTS 桥接
                reject_parallax = False
                if expected_surface_dir is not None and expected_surface_speed >= fallback_macro_spd_min:
                    ref_x = 0.5 * img_w
                    ref_y = float(feet_y) if feet_y is not None else 0.72 * img_h
                    ref_dst = H_aff @ np.array([ref_x, ref_y, 1.0], dtype=np.float64)
                    dx_f = float(ref_dst[0] - ref_x)
                    dy_f = float(ref_dst[1] - ref_y)
                    spd_f = math.hypot(dx_f, dy_f)
                    is_sky_pitch_f = dy_f < -5.0 and abs(dy_f) > abs(dx_f) * 1.05
                    cos_f = (
                        (dx_f * expected_surface_dir[0] + dy_f * expected_surface_dir[1]) / spd_f
                        if spd_f > 4.0
                        else 1.0
                    )
                    if is_sky_pitch_f or (spd_f > 4.0 and cos_f < fallback_min_cos):
                        reject_parallax = True
                if not reject_parallax:
                    conf = min(1.0, 0.5 * ratio + 0.5 * min(1.0, n_inl / max(min_inliers * 3.0, 1.0)))
                    return {
                        "H": H_aff,
                        "inliers": n_inl,
                        "inlier_ratio": round(ratio, 4),
                        "stab_conf": round(conf, 4),
                        "status": "ok",
                        "n_clusters": 1,
                        "layer": "full_fallback",
                    }

    return {
        "H": ident,
        "inliers": 0,
        "inlier_ratio": 0.0,
        "stab_conf": 0.0,
        "status": "degraded",
        "n_clusters": 0,
    }


def estimate_frame_homographies(
    video_path: Path | None,
    tracking: list[dict[str, Any]],
    static_cam: bool,
    cfg: dict[str, Any],
    *,
    travel_priors: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """逐帧流式估计支撑面背景运动变换矩阵列表，按动量守恒持续维护「人的整体走向」先验。"""
    n_frames = len(tracking)
    ident = np.eye(3, dtype=np.float64)
    if n_frames == 0:
        return []

    if static_cam or video_path is None or not Path(video_path).is_file():
        status = "static" if static_cam else "degraded"
        conf = 1.0 if static_cam else 0.0
        return [
            {
                "i": k,
                "H": ident.copy(),
                "inliers": 0,
                "inlier_ratio": 1.0 if static_cam else 0.0,
                "stab_conf": conf,
                "status": status,
            }
            for k in range(n_frames)
        ]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [
            {
                "i": k,
                "H": ident.copy(),
                "inliers": 0,
                "inlier_ratio": 0.0,
                "stab_conf": 0.0,
                "status": "degraded",
            }
            for k in range(n_frames)
        ]

    out: list[dict[str, Any]] = []
    prev_gray: np.ndarray | None = None
    ema_motion: tuple[float, float] | None = None
    # 动量宏观滑行流向（由非上飘的高置信支撑面帧长窗平滑累积，不受倒滑/横板影响）
    macro_vel: tuple[float, float] | None = None
    try:
        for k in range(n_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                out.append(
                    {
                        "i": k,
                        "H": ident.copy(),
                        "inliers": 0,
                        "inlier_ratio": 0.0,
                        "stab_conf": 0.0,
                        "status": "degraded",
                    }
                )
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if k == 0 or prev_gray is None:
                out.append(
                    {
                        "i": k,
                        "H": ident.copy(),
                        "inliers": 0,
                        "inlier_ratio": 1.0,
                        "stab_conf": 1.0,
                        "status": "ok",
                    }
                )
            else:
                pb = tracking[k - 1].get("bbox") if k - 1 < len(tracking) else None
                cb = tracking[k].get("bbox") if k < len(tracking) else None
                pr = travel_priors[k] if (travel_priors is not None and k < len(travel_priors)) else {}
                macro_dir: tuple[float, float] | None = None
                macro_spd = 0.0
                if macro_vel is not None:
                    macro_spd = math.hypot(macro_vel[0], macro_vel[1])
                    if macro_spd > 4.0:
                        macro_dir = (macro_vel[0] / macro_spd, macro_vel[1] / macro_spd)

                res = estimate_pair_homography(
                    prev_gray,
                    gray,
                    pb,
                    cb,
                    cfg,
                    feet_y=pr.get("feet_y"),
                    expected_surface_dir=macro_dir,
                    expected_surface_speed=macro_spd,
                    prev_motion=ema_motion,
                )
                if res["status"] == "scene_cut":
                    # 遇到硬切镜头立刻清零跨镜头动量记忆
                    ema_motion = None
                    macro_vel = None
                elif res["status"] == "ok":
                    tx, ty = float(res["H"][0, 2]), float(res["H"][1, 2])
                    if ema_motion is None:
                        ema_motion = (tx, ty)
                    else:
                        ema_motion = (0.65 * ema_motion[0] + 0.35 * tx, 0.65 * ema_motion[1] + 0.35 * ty)
                    # 仅用非「纯往天上飘」的可靠支撑面观测更新宏观滑行方向动量（不让远景回退帧污染近景动量）
                    is_sky_pitch = ty < -5.0 and abs(ty) > abs(tx) * 1.05
                    is_support_layer = res.get("layer", "support") == "support" or macro_vel is None
                    if is_support_layer and not is_sky_pitch and math.hypot(tx, ty) > 4.0 and res["stab_conf"] >= 0.45:
                        if macro_vel is None:
                            macro_vel = (tx, ty)
                        else:
                            macro_vel = (0.88 * macro_vel[0] + 0.12 * tx, 0.88 * macro_vel[1] + 0.12 * ty)
                out.append({"i": k, **res})
            prev_gray = gray
    finally:
        cap.release()

    return out


# ============================================================================
# 2b. 双层卡尔曼滤波 + RTS 零相位平滑（相机雪面运动 + 雪面走线惯性轨迹）
# ============================================================================


def _decompose_similarity(H: np.ndarray) -> tuple[float, float, float, float]:
    """从 3x3 矩阵提取 4-DoF 相似参数 (tx, ty, theta_rad, log_scale)。"""
    Hn = H / (H[2, 2] if abs(float(H[2, 2])) > 1e-6 else 1.0)
    A = Hn[:2, :2]
    u, s, vt = np.linalg.svd(A)
    scale = max(0.5, min(2.0, float(np.sqrt(max(float(s[0] * s[1]), 1e-6)))))
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, -1] *= -1.0
        R = u @ vt
    theta = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return float(Hn[0, 2]), float(Hn[1, 2]), theta, math.log(scale)


def _compose_similarity(tx: float, ty: float, theta: float, log_scale: float) -> np.ndarray:
    """由 (tx, ty, theta_rad, log_scale) 重建 3x3 相似变换矩阵。"""
    s = math.exp(max(-0.15, min(0.15, float(log_scale))))
    c, sn = math.cos(theta) * s, math.sin(theta) * s
    return np.array([[c, -sn, float(tx)], [sn, c, float(ty)], [0.0, 0.0, 1.0]], dtype=np.float64)


def _kalman_rts_cv_1d(
    meas: np.ndarray,
    meas_std: np.ndarray,
    process_std: float,
    dt: float = 1.0,
    gate_sigma: float = 3.0,
    advance_mask: np.ndarray | None = None,
) -> np.ndarray:
    """1D 恒速卡尔曼滤波 + RTS 反向零相位平滑（支持缺测预测桥接与马氏野点门控）。"""
    n = len(meas)
    if n == 0:
        return np.zeros(0, dtype=np.float64)

    valid_idx = np.where(np.isfinite(meas) & np.isfinite(meas_std) & (meas_std > 0))[0]
    if len(valid_idx) == 0:
        return np.zeros(n, dtype=np.float64)

    F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    H_obs = np.array([[1.0, 0.0]], dtype=np.float64)
    q_var = max(float(process_std) ** 2, 1e-6)
    Q = q_var * np.array(
        [[0.25 * (dt**4), 0.5 * (dt**3)], [0.5 * (dt**3), dt**2]],
        dtype=np.float64,
    )

    x_filt = np.zeros((n, 2), dtype=np.float64)
    P_filt = np.zeros((n, 2, 2), dtype=np.float64)
    x_pred = np.zeros((n, 2), dtype=np.float64)
    P_pred = np.zeros((n, 2, 2), dtype=np.float64)

    x_cur = np.array([float(meas[valid_idx[0]]), 0.0], dtype=np.float64)
    P_cur = np.diag([max(float(meas_std[valid_idx[0]]) ** 2, 1.0), q_var * 4.0 + 1.0])

    for k in range(n):
        do_adv = True if (advance_mask is None or k == 0) else bool(advance_mask[k])
        if k == 0 or not do_adv:
            xp = x_cur.copy()
            Pp = P_cur.copy()
        else:
            xp = F @ x_cur
            Pp = F @ P_cur @ F.T + Q
        x_pred[k] = xp
        P_pred[k] = Pp

        if do_adv and np.isfinite(meas[k]) and np.isfinite(meas_std[k]) and meas_std[k] > 0:
            z = float(meas[k])
            R = float(meas_std[k]) ** 2
            innov = z - float(xp[0])
            S = float(Pp[0, 0]) + R
            # 马氏距离软门控（Huber 权重）：抑制单帧雪雾/视差毛刺而不丢失真实急转
            if gate_sigma > 0 and S > 1e-9:
                mahal = abs(innov) / math.sqrt(S)
                if mahal > gate_sigma:
                    R *= (mahal / gate_sigma) ** 2
                    S = float(Pp[0, 0]) + R
            K_gain = (Pp @ H_obs.T) / max(S, 1e-9)
            x_cur = xp + (K_gain[:, 0] * innov)
            I_KH = np.eye(2) - K_gain @ H_obs
            P_cur = I_KH @ Pp @ I_KH.T + (K_gain @ K_gain.T) * R
        else:
            x_cur = xp
            P_cur = Pp

        x_filt[k] = x_cur
        P_filt[k] = P_cur

    # RTS 反向平滑（零相位、消除滞后、把后续观测信息平滑回传给缺测帧）
    x_sm = x_filt.copy()
    P_sm = P_filt.copy()
    for k in range(n - 2, -1, -1):
        do_adv = True if advance_mask is None else bool(advance_mask[k + 1])
        if not do_adv:
            x_sm[k] = x_sm[k + 1]
            P_sm[k] = P_sm[k + 1]
            continue
        try:
            C = P_filt[k] @ F.T @ np.linalg.inv(P_pred[k + 1])
        except np.linalg.LinAlgError:
            continue
        x_sm[k] = x_filt[k] + C @ (x_sm[k + 1] - x_pred[k + 1])
        P_sm[k] = P_filt[k] + C @ (P_sm[k + 1] - P_pred[k + 1]) @ C.T

    return x_sm[:, 0]


def kalman_rts_smooth_camera_motion(
    homographies: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """对帧间雪面相机运动 (tx, ty, rot, scale) 执行分镜头有界卡尔曼-RTS 滤波。

    核心效果：
    - 遇到 ``scene_cut`` 硬切镜头自动分段，绝不跨镜头泄漏或外推位移；
    - 短白雪/雪雾缺测段（长度 <= ``max_bridge_gap_frames`` 且两端有 ``ok`` 支撑）平滑桥接，
      且桥接位移受两端有效观测包络约束，彻底杜绝长缺测段恒速外推飞线；
    - 超过门限的长缺测段或片头/片尾无支撑缺测段安全维持 ``degraded`` 单位阵；
    - 静态三脚架与 CFR 重复帧严格保持单位阵 ``I_3``。
    """
    n = len(homographies)
    if n < 3 or not cfg.get("enabled", True):
        return homographies
    if all(h.get("status") == "static" for h in homographies):
        return homographies
    if not any(h.get("status") == "ok" for h in homographies[1:]):
        return homographies

    base_meas = float(cfg.get("cam_meas_std_px", 6.0))
    proc_std = float(cfg.get("cam_process_std_px", 4.5))
    gate_sig = float(cfg.get("cam_innovation_gate_sigma", 3.0))
    max_gap = max(0, int(cfg.get("max_bridge_gap_frames", 18)))

    out = [dict(h) for h in homographies]
    # 按 scene_cut 将全片拆分为相互独立的连续镜头段
    cuts = [k for k in range(1, n) if out[k].get("status") == "scene_cut"]
    shot_bounds: list[tuple[int, int]] = []
    seg_s = 1
    for c in cuts:
        if c > seg_s:
            shot_bounds.append((seg_s, c))
        out[c]["H"] = np.eye(3, dtype=np.float64)
        seg_s = c + 1
    if seg_s < n:
        shot_bounds.append((seg_s, n))

    for s_idx, e_idx in shot_bounds:
        L = e_idx - s_idx
        if L < 2:
            continue
        ok_locals = [i for i in range(L) if out[s_idx + i].get("status") == "ok"]
        if not ok_locals:
            continue

        tx_m = np.full(L, np.nan, dtype=np.float64)
        ty_m = np.full(L, np.nan, dtype=np.float64)
        th_m = np.full(L, np.nan, dtype=np.float64)
        ls_m = np.full(L, np.nan, dtype=np.float64)
        std_xy = np.full(L, np.nan, dtype=np.float64)
        std_ang = np.full(L, np.nan, dtype=np.float64)
        std_scl = np.full(L, np.nan, dtype=np.float64)
        adv_mask = np.ones(L, dtype=bool)

        for i in range(L):
            h_item = out[s_idx + i]
            st = h_item.get("status")
            if st == "duplicate":
                adv_mask[i] = False
                continue
            if st != "ok":
                continue
            tx, ty, th, ls = _decompose_similarity(h_item["H"])
            conf = max(0.20, float(h_item.get("stab_conf", 0.5)))
            tx_m[i] = tx
            ty_m[i] = ty
            th_m[i] = th
            ls_m[i] = ls
            std_xy[i] = base_meas / conf
            std_ang[i] = 0.015 / conf
            std_scl[i] = 0.010 / conf

        # 标出可安全桥接的短缺测段（必须两端均有 ok 观测且非重复缺测帧数 <= max_gap）
        bridge_bounds: dict[int, tuple[int, int]] = {}
        for idx_pair in range(len(ok_locals) - 1):
            l_ok = ok_locals[idx_pair]
            r_ok = ok_locals[idx_pair + 1]
            if r_ok - l_ok <= 1:
                continue
            deg_indices = [j for j in range(l_ok + 1, r_ok) if out[s_idx + j].get("status") == "degraded"]
            if deg_indices and len(deg_indices) <= max_gap:
                for j in deg_indices:
                    bridge_bounds[j] = (l_ok, r_ok)

        tx_s = _kalman_rts_cv_1d(tx_m, std_xy, process_std=proc_std, dt=1.0, gate_sigma=gate_sig, advance_mask=adv_mask)
        ty_s = _kalman_rts_cv_1d(ty_m, std_xy, process_std=proc_std, dt=1.0, gate_sigma=gate_sig, advance_mask=adv_mask)
        th_s = _kalman_rts_cv_1d(th_m, std_ang, process_std=0.008, dt=1.0, gate_sigma=gate_sig, advance_mask=adv_mask)
        ls_s = _kalman_rts_cv_1d(ls_m, std_scl, process_std=0.004, dt=1.0, gate_sigma=gate_sig, advance_mask=adv_mask)

        for i in range(L):
            k = s_idx + i
            st = out[k].get("status")
            if st in ("static", "duplicate", "scene_cut"):
                out[k]["H"] = np.eye(3, dtype=np.float64)
                continue
            if st == "ok":
                out[k]["H"] = _compose_similarity(tx_s[i], ty_s[i], th_s[i], ls_s[i])
            elif st == "degraded":
                if i in bridge_bounds:
                    l_ok, r_ok = bridge_bounds[i]
                    # 严格包络约束：桥接值不得超出两端真实观测的合理范围（杜绝线性外推飞线）
                    lo_x = min(tx_s[l_ok], tx_s[r_ok])
                    hi_x = max(tx_s[l_ok], tx_s[r_ok])
                    mx = max(12.0, 0.25 * (hi_x - lo_x))
                    lo_y = min(ty_s[l_ok], ty_s[r_ok])
                    hi_y = max(ty_s[l_ok], ty_s[r_ok])
                    my = max(12.0, 0.25 * (hi_y - lo_y))
                    bx = float(np.clip(tx_s[i], lo_x - mx, hi_x + mx))
                    by = float(np.clip(ty_s[i], lo_y - my, hi_y + my))
                    out[k]["H"] = _compose_similarity(bx, by, th_s[i], ls_s[i])
                    out[k]["status"] = "kalman_bridged"
                else:
                    out[k]["H"] = np.eye(3, dtype=np.float64)
                    out[k]["status"] = "degraded"
    return out


def kalman_rts_smooth_walkline_events(
    hip_ground: list[dict[str, Any]],
    homographies: list[dict[str, Any]],
    events: list[dict[str, Any]],
    fps: float,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """对雪面垂足高度 y_snow 做 1D 恒速卡尔曼-RTS 平滑，同时保持 ground_2d.x 严格垂直对齐髋中心。

    保证当前帧黄色髋垂线始终 100% 竖直落下、绝不因过度平滑而偏离髋中心。
    """
    if not events or not cfg.get("enabled", True):
        return hip_ground

    proc_y = float(cfg.get("snow_y_process_std_px", 6.0))
    meas_y = float(cfg.get("snow_y_meas_std_px", 8.0))
    out = [dict(h) for h in hip_ground]

    for ev in events:
        s = max(0, int(ev["approach_start_frame"]))
        e = min(len(out) - 1, int(ev["takeoff_frame"]))
        L = e - s + 1
        if L < 4:
            continue

        ys = np.full(L, np.nan, dtype=np.float64)
        ystd = np.full(L, np.nan, dtype=np.float64)
        adv = np.ones(L, dtype=bool)
        for i in range(L):
            k = s + i
            if i > 0 and k < len(homographies) and homographies[k].get("status") == "duplicate":
                adv[i] = False
                continue
            gnd = out[k].get("ground_2d")
            if gnd is not None:
                ys[i] = float(gnd[1])
                ystd[i] = meas_y

        if np.isfinite(ys).sum() < 3:
            continue

        ys_sm = _kalman_rts_cv_1d(ys, ystd, process_std=proc_y, dt=1.0, gate_sigma=3.0, advance_mask=adv)
        for i in range(L):
            k = s + i
            hip_pt = out[k].get("hip_2d")
            gnd = out[k].get("ground_2d")
            if hip_pt is None or gnd is None:
                continue
            gx = float(hip_pt[0]) if out[k].get("ground_source") != "3d_gravity" else float(gnd[0])
            gy = max(float(hip_pt[1]), float(ys_sm[i]))
            out[k]["ground_2d"] = [round(gx, 2), round(gy, 2)]
            out[k]["plumb_px"] = round(float(math.hypot(gx - float(hip_pt[0]), gy - float(hip_pt[1]))), 2)

    return out


def kalman_rts_smooth_polyline_2d(
    pts: list[tuple[float, float]],
    process_std: float = 4.0,
    meas_std: float = 8.0,
) -> list[tuple[float, float]]:
    """对渲染中的 2D 雪面走线点列做端点锁定的恒速卡尔曼-RTS 平滑，消除抖动与折角。"""
    n = len(pts)
    if n < 4:
        return list(pts)
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    std = np.full(n, max(float(meas_std), 0.5), dtype=np.float64)
    # 锁定首尾端点（尤其是末端当前髋垂足点），确保与当前帧垂线严丝合缝
    std[0] = 0.05
    std[-1] = 0.05
    sx = _kalman_rts_cv_1d(xs, std, process_std=process_std, dt=1.0, gate_sigma=4.0)
    sy = _kalman_rts_cv_1d(ys, std, process_std=process_std, dt=1.0, gate_sigma=4.0)
    res = [(float(sx[i]), float(sy[i])) for i in range(n)]
    res[0] = pts[0]
    res[-1] = pts[-1]
    return res


# ============================================================================
# 3. 髋中心到地面垂足点（3D 重力投影 + 2D 回退）
# ============================================================================


def _infer_world_up_axis(
    j3d_cam: np.ndarray,
    R_w2c: np.ndarray,
    idx_map: dict[str, int],
) -> np.ndarray:
    """自动识别 3D 世界坐标系的重力向上单位基轴（避免 Y-up / Z-up 符号歧义）。"""
    i_hip = idx_map["Hips"]
    i_head = idx_map["Head"]
    vecs: list[np.ndarray] = []
    for k in range(len(j3d_cam)):
        hp = j3d_cam[k, i_hip]
        hd = j3d_cam[k, i_head]
        rk = R_w2c[k]
        if not (np.isfinite(hp).all() and np.isfinite(hd).all() and np.isfinite(rk).all()):
            continue
        v_cam = hd - hp
        nv = float(np.linalg.norm(v_cam))
        if nv < 1e-4:
            continue
        v_world = rk.T @ (v_cam / nv)
        vecs.append(v_world)

    if not vecs:
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)

    med = np.median(np.asarray(vecs, dtype=np.float64), axis=0)
    axis = int(np.argmax(np.abs(med)))
    sign = 1.0 if med[axis] >= 0.0 else -1.0
    e_up = np.zeros(3, dtype=np.float64)
    e_up[axis] = sign
    return e_up


def _project_3d_point(K: np.ndarray, pt3d: np.ndarray) -> np.ndarray | None:
    uvw = K @ pt3d
    if not np.isfinite(uvw).all() or float(uvw[2]) <= 1e-5:
        return None
    return np.array([float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2])], dtype=np.float64)


def compute_hip_ground_points(
    gem_3d: dict[str, np.ndarray] | None,
    skel_frames: list[dict[str, Any]],
    tracking: list[dict[str, Any]],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """逐帧计算髋中心 2D 点与髋中心到地面的垂足 2D 投影点。

    髋中心优先采用 2D 融合后的左右髋关节中点 ``(LeftLeg + RightLeg) / 2``
    （SOMA 的 ``Hips`` 位于骨盆后侧骶骨且未参与 2D 融合）；默认沿画面真竖直方向
    垂落到双脚雪面高度，避免 GEM-X ``R_w2c`` 在长段手持跟拍中的横滚漂移。
    """
    n_frames = len(skel_frames)
    idx_map = _soma_indices()
    prefer_3d = bool(cfg.get("prefer_3d_gravity", False))
    max_3d_roll_deg = float(cfg.get("max_3d_gravity_roll_deg", 18.0))
    smooth_w = int(cfg.get("ground_smooth_frames", 3))

    j3d_cam = gem_3d["j3d_cam"] if gem_3d is not None else None
    R_w2c = gem_3d["R_w2c"] if gem_3d is not None else None
    K_arr = gem_3d["K"] if gem_3d is not None else None
    e_up = (
        _infer_world_up_axis(j3d_cam, R_w2c, idx_map)
        if (j3d_cam is not None and R_w2c is not None)
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )

    foot_idxs = [idx_map[nm] for nm in FOOT_JOINTS if nm in idx_map]
    i_lleg = idx_map["LeftLeg"]
    i_rleg = idx_map["RightLeg"]
    i_hip = idx_map["Hips"]

    raw_hip = np.full((n_frames, 2), np.nan, dtype=np.float64)
    raw_gnd = np.full((n_frames, 2), np.nan, dtype=np.float64)
    sources: list[str] = ["none"] * n_frames
    lat_ratios: list[float | None] = [None] * n_frames

    for k in range(n_frames):
        fd = skel_frames[k]
        trk = tracking[k] if k < len(tracking) else {}
        bbox = trk.get("bbox")
        bh = float(trk.get("box_h") or 0.0)
        if bh <= 1.0 and bbox and len(bbox) >= 4:
            bh = max(float(bbox[3]) - float(bbox[1]), 1.0)

        joints = fd.get("joints") if fd.get("status") == "skeleton" else None
        hip_2d: np.ndarray | None = None
        if isinstance(joints, dict):
            # 髋中心 = 左右髋关节中点（真解剖学髋中心 + 经过 2D 融合校正）
            if joints.get("LeftLeg") is not None and joints.get("RightLeg") is not None:
                hip_2d = 0.5 * (
                    np.asarray(joints["LeftLeg"], dtype=np.float64)
                    + np.asarray(joints["RightLeg"], dtype=np.float64)
                )
            elif joints.get("Hips") is not None:
                hip_2d = np.asarray(joints["Hips"], dtype=np.float64)

        if hip_2d is None or not np.isfinite(hip_2d).all():
            continue

        # 提取双脚 2D 触雪高度（左右脚各自取最底端，再取双脚均值，稳健反映雪面高度）
        left_ys: list[float] = []
        right_ys: list[float] = []
        feet_2d: list[np.ndarray] = []
        if isinstance(joints, dict):
            for fnm in ("LeftFoot", "LeftToeBase", "LeftToeEnd"):
                fp2 = joints.get(fnm)
                if fp2 is not None and np.isfinite(fp2).all():
                    p = np.asarray(fp2, dtype=np.float64)
                    feet_2d.append(p)
                    left_ys.append(float(p[1]))
            for fnm in ("RightFoot", "RightToeBase", "RightToeEnd"):
                fp2 = joints.get(fnm)
                if fp2 is not None and np.isfinite(fp2).all():
                    p = np.asarray(fp2, dtype=np.float64)
                    feet_2d.append(p)
                    right_ys.append(float(p[1]))

        side_bottoms: list[float] = []
        if left_ys:
            side_bottoms.append(max(left_ys))
        if right_ys:
            side_bottoms.append(max(right_ys))

        if side_bottoms:
            y_snow = float(np.mean(side_bottoms))
        elif bbox and len(bbox) >= 4:
            y_snow = float(bbox[3])
        else:
            y_snow = float(hip_2d[1])

        ground_2d: np.ndarray | None = None
        ground_source = "none"

        # 可选 3D 重力垂足（严格受横滚角门限与脚面高度一致性约束，防 R_w2c 漂移飞线）
        if (
            prefer_3d
            and j3d_cam is not None
            and R_w2c is not None
            and K_arr is not None
            and k < len(j3d_cam)
        ):
            lh3 = j3d_cam[k, i_lleg].astype(np.float64)
            rh3 = j3d_cam[k, i_rleg].astype(np.float64)
            if np.isfinite(lh3).all() and np.isfinite(rh3).all():
                hip3 = 0.5 * (lh3 + rh3)
            else:
                hip3 = j3d_cam[k, i_hip].astype(np.float64)
            rk = R_w2c[k].astype(np.float64)
            kk = K_arr[k].astype(np.float64)
            if np.isfinite(hip3).all() and np.isfinite(rk).all() and np.isfinite(kk).all():
                u_cam = rk @ e_up
                nu = float(np.linalg.norm(u_cam))
                if nu > 1e-6:
                    u_cam = u_cam / nu
                    roll_deg = math.degrees(math.atan2(abs(float(u_cam[0])), max(abs(float(u_cam[1])), 1e-6)))
                    if roll_deg <= max_3d_roll_deg:
                        foot_hs = []
                        for fi in foot_idxs:
                            fp = j3d_cam[k, fi].astype(np.float64)
                            if np.isfinite(fp).all():
                                foot_hs.append(float(np.dot(fp, u_cam)))
                        if foot_hs:
                            foot_hs.sort()
                            h_snow = float(np.mean(foot_hs[: min(2, len(foot_hs))]))
                            drop_m = max(0.0, float(np.dot(hip3, u_cam)) - h_snow)
                            gnd3 = hip3 - drop_m * u_cam
                            p_hip_proj = _project_3d_point(kk, hip3)
                            p_gnd_proj = _project_3d_point(kk, gnd3)
                            if p_hip_proj is not None and p_gnd_proj is not None:
                                delta_2d = p_gnd_proj - p_hip_proj
                                cand_gnd = hip_2d + delta_2d
                                plumb_len = float(np.linalg.norm(delta_2d))
                                max_plumb = 1.2 * bh if bh > 1.0 else 1e6
                                y_consistent = (
                                    not side_bottoms
                                    or abs(float(cand_gnd[1]) - y_snow) <= 0.18 * max(bh, 1.0)
                                )
                                if (
                                    plumb_len <= max_plumb
                                    and delta_2d[1] >= 0.0
                                    and y_consistent
                                ):
                                    ground_2d = cand_gnd
                                    ground_source = "3d_gravity"

        # 默认稳健路径：髋中心沿画面真竖直方向垂落到双脚雪面高度
        if ground_2d is None:
            ground_2d = np.array([float(hip_2d[0]), max(float(hip_2d[1]), y_snow)], dtype=np.float64)
            ground_source = "hip_vertical_snow"

        raw_hip[k] = hip_2d
        raw_gnd[k] = ground_2d
        sources[k] = ground_source

        if feet_2d and bh > 1.0:
            foot_cx = float(np.mean([p[0] for p in feet_2d]))
            lat_ratios[k] = round(float((ground_2d[0] - foot_cx) / bh), 4)

    # 对地面垂足点做轻量时序平滑，抑制单帧脚部关键点微抖
    if smooth_w >= 3:
        raw_gnd[:, 0] = _binomial_smooth_1d(raw_gnd[:, 0], window=smooth_w)
        raw_gnd[:, 1] = _binomial_smooth_1d(raw_gnd[:, 1], window=smooth_w)

    results: list[dict[str, Any]] = []
    for k in range(n_frames):
        if not (np.isfinite(raw_hip[k]).all() and np.isfinite(raw_gnd[k]).all()):
            results.append(
                {
                    "i": k,
                    "hip_2d": None,
                    "ground_2d": None,
                    "plumb_px": None,
                    "ground_source": "none",
                    "hip_foot_lateral_offset_ratio": None,
                }
            )
            continue
        plumb_px = round(float(np.linalg.norm(raw_gnd[k] - raw_hip[k])), 2)
        results.append(
            {
                "i": k,
                "hip_2d": [round(float(raw_hip[k, 0]), 2), round(float(raw_hip[k, 1]), 2)],
                "ground_2d": [round(float(raw_gnd[k, 0]), 2), round(float(raw_gnd[k, 1]), 2)],
                "plumb_px": plumb_px,
                "ground_source": sources[k],
                "hip_foot_lateral_offset_ratio": lat_ratios[k],
            }
        )

    return results


# ============================================================================
# 4. 多段起跳/离台事件自动检测
# ============================================================================


def _compute_bg_vertical_kinematics(
    skel_frames: list[dict[str, Any]],
    tracking: list[dict[str, Any]],
    homographies: list[dict[str, Any]],
    fps: float,
) -> tuple[np.ndarray, np.ndarray]:
    """计算背景补偿后的髋/质心向上速度与加速度（单位：box_h/s、box_h/s^2）。"""
    n = len(skel_frames)
    pts = np.full((n, 2), np.nan, dtype=np.float64)
    bhs = np.full(n, np.nan, dtype=np.float64)

    for k in range(n):
        trk = tracking[k] if k < len(tracking) else {}
        bbox = trk.get("bbox")
        bh = float(trk.get("box_h") or 0.0)
        if bh <= 1.0 and bbox and len(bbox) >= 4:
            bh = max(float(bbox[3]) - float(bbox[1]), 1.0)
        if bh > 1.0:
            bhs[k] = bh

        fd = skel_frames[k]
        joints = fd.get("joints") if fd.get("status") == "skeleton" else None
        if isinstance(joints, dict) and joints.get("Hips") is not None:
            pts[k] = np.asarray(joints["Hips"], dtype=np.float64)
        elif bbox and len(bbox) >= 4:
            pts[k] = [0.5 * (float(bbox[0]) + float(bbox[2])), 0.5 * (float(bbox[1]) + float(bbox[3]))]

    med_bh = float(np.nanmedian(bhs)) if np.isfinite(bhs).any() else 200.0
    vy_up = np.full(n, np.nan, dtype=np.float64)

    for k in range(1, n):
        if not (np.isfinite(pts[k - 1]).all() and np.isfinite(pts[k]).all()):
            continue
        H = homographies[k]["H"] if k < len(homographies) else np.eye(3, dtype=np.float64)
        prev_w = warp_point_2d(H, pts[k - 1])
        if prev_w is None:
            continue
        scale = float(bhs[k]) if np.isfinite(bhs[k]) else med_bh
        # 图像 y 向下为正，故 -(y_curr - y_prev_warped) 为相对雪面向上的位移
        dy_up = -(pts[k, 1] - prev_w[1])
        vy_up[k] = (dy_up / max(scale, 1.0)) * float(fps)

    vy_sm = _binomial_smooth_1d(vy_up, window=3)
    times = np.arange(n, dtype=np.float64) / max(float(fps), 1e-6)
    ay_up = _central_derivative(vy_sm, times)
    return vy_sm, ay_up


def _detect_contact_air_runs(
    foot_contact: np.ndarray,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """从 GEM-X foot_contact 序列提取连续离地腾空段（施密特滞回 + 空中短暂触地抖动合并）。"""
    n = len(foot_contact)
    if n == 0 or not np.isfinite(foot_contact).any():
        return []

    c_on = float(cfg.get("contact_on_thr", 0.55))
    c_off = float(cfg.get("contact_off_thr", 0.30))
    sm_w = int(cfg.get("contact_smooth_frames", 3))
    min_air = int(cfg.get("min_air_frames", 4))
    min_ground_gap = max(0, int(cfg.get("min_ground_between_events_frames", 6)))

    c_sm = _binomial_smooth_1d(foot_contact, window=sm_w)
    # 1. 施密特滞回提取滞空段：c_sm <= c_off 进入空中，持续到 c_sm >= c_on 才判为落地
    raw_segs: list[tuple[int, int, int | None]] = []
    k = 0
    while k < n:
        if np.isfinite(c_sm[k]) and c_sm[k] <= c_off:
            s = k
            while k < n and (not np.isfinite(c_sm[k]) or c_sm[k] < c_on):
                k += 1
            ld = k if (k < n and np.isfinite(c_sm[k]) and c_sm[k] >= c_on) else None
            e = k - 1
            raw_segs.append((s, e, ld))
        else:
            k += 1

    # 2. 合并被空中短暂误触地抖动（地面间隔 <= min_ground_gap 帧）拆开的同一跳
    merged_segs: list[tuple[int, int, int | None]] = []
    for s, e, ld in raw_segs:
        if merged_segs and (s - merged_segs[-1][1] - 1) <= min_ground_gap:
            ps, _, _ = merged_segs[-1]
            merged_segs[-1] = (ps, e, ld)
        else:
            merged_segs.append((s, e, ld))

    runs: list[dict[str, Any]] = []
    for s, e, ld in merged_segs:
        if e - s + 1 < min_air:
            continue
        # 确认离地前近期存在明确触地（避免一开片已在空中误判为起跳）
        look_s = max(0, s - 20)
        pre = c_sm[look_s:s]
        pre_valid = pre[np.isfinite(pre)]
        if len(pre_valid) == 0 or float(np.max(pre_valid)) < c_on:
            continue

        # 精修起跳帧：从 s 往前找触地跌落最陡点
        to_frame = s
        best_drop = 0.0
        for m in range(max(1, s - 3), min(n, s + 2)):
            if np.isfinite(c_sm[m - 1]) and np.isfinite(c_sm[m]):
                drop = float(c_sm[m - 1] - c_sm[m])
                if drop > best_drop:
                    best_drop = drop
                    to_frame = m

        runs.append(
            {
                "takeoff_frame": int(to_frame),
                "landing_frame": int(ld) if ld is not None else None,
                "air_end_frame": int(ld if ld is not None else e),
                "cue": "gem_contact",
                "strength": float(np.clip(best_drop / max(c_on - c_off, 0.1), 0.5, 1.0)),
            }
        )

    return runs


def _detect_kinematics_air_runs(
    vy_up: np.ndarray,
    ay_up: np.ndarray,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """基于背景补偿后的垂向速度/重力抛物减速弧线检测腾空起跳段。"""
    n = len(vy_up)
    min_air = int(cfg.get("min_air_frames", 4))
    vy_thr = float(cfg.get("kinematics_vy_thr_body_per_s", 0.45))
    ay_min = float(cfg.get("kinematics_ay_min_body_per_s2", 1.2))

    # 寻找满足「先向上起跳 (vy > vy_thr) + 随后进入自由落体减速 (ay < -ay_min)」的弧段
    runs: list[dict[str, Any]] = []
    k = 1
    while k < n - min_air:
        if not (np.isfinite(vy_up[k]) and vy_up[k] >= vy_thr):
            k += 1
            continue
        # 找这一段向上速度的局部极大值作为起跳离台时刻
        peak_k = k
        while peak_k + 1 < n and np.isfinite(vy_up[peak_k + 1]) and vy_up[peak_k + 1] >= vy_up[peak_k]:
            peak_k += 1

        # 检查 peak_k 之后是否存在连续重力减速段（ay_up < -ay_min）
        m = peak_k + 1
        decel_count = 0
        while m < n and np.isfinite(ay_up[m]) and ay_up[m] <= -0.5 * ay_min:
            decel_count += 1
            m += 1

        if decel_count >= min_air:
            # 必须满足抛物减速特征：过顶点转入下落（普通跳台），或强向上冲量减速至高台顶点落管（上道具）
            arc_vy = vy_up[peak_k : min(n, m + 4)]
            arc_valid = arc_vy[np.isfinite(arc_vy)]
            min_arc_vy = float(np.min(arc_valid)) if len(arc_valid) else 0.0
            peak_vy = float(vy_up[peak_k])
            vel_drop = peak_vy - min_arc_vy
            crossed_down = min_arc_vy <= -0.10 * vy_thr and vel_drop >= 0.80 * vy_thr
            elevated_land = peak_vy >= 1.5 * vy_thr and vel_drop >= 0.75 * peak_vy
            if not (crossed_down or elevated_land):
                k = peak_k + 1
                continue

            # 继续追踪至下落结束（ay_up 转为强正冲击或速度回到 >= -0.1*vy_thr）
            ld = m
            while ld < n and np.isfinite(vy_up[ld]) and vy_up[ld] < -0.15 * vy_thr:
                if np.isfinite(ay_up[ld]) and ay_up[ld] > 1.5 * ay_min:
                    break
                ld += 1
            ld_frame = int(ld) if ld < n else None
            runs.append(
                {
                    "takeoff_frame": int(peak_k),
                    "landing_frame": ld_frame,
                    "air_end_frame": int(ld_frame if ld_frame is not None else min(n - 1, m)),
                    "cue": "vertical_kinematics",
                    "strength": float(np.clip(vy_up[peak_k] / max(vy_thr * 2.0, 0.5), 0.5, 1.0)),
                }
            )
            k = max(peak_k + min_air, (ld_frame or m) + 1)
        else:
            k = peak_k + 1

    return runs


def detect_takeoff_events(
    gem_3d: dict[str, np.ndarray] | None,
    skel_frames: list[dict[str, Any]],
    tracking: list[dict[str, Any]],
    homographies: list[dict[str, Any]],
    time_contract: dict[str, Any] | None,
    fps: float,
    cfg: dict[str, Any],
    manual_events: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """自动检测整段视频中的所有起跳/离台事件，并划定各自走线起点。"""
    n_frames = len(skel_frames)
    if n_frames == 0:
        return []

    play_t, real_t, real_confirmed, _ = _extract_time_axes(n_frames, fps, time_contract)
    valid_idxs = [
        k for k, f in enumerate(skel_frames) if f.get("status") == "skeleton" and f.get("joints")
    ]
    first_valid = valid_idxs[0] if valid_idxs else 0

    max_app_frames = max(1, int(round(float(cfg.get("max_approach_sec", 2.5)) * fps)))
    post_ld_margin = int(cfg.get("post_landing_margin_frames", 3))
    min_gap = int(cfg.get("min_event_gap_frames", 10))
    refine_w = int(cfg.get("refine_window_frames", 3))

    # 若显式提供人工覆盖事件，直接使用
    if manual_events:
        raw_events = []
        for idx, me in enumerate(sorted(manual_events, key=lambda x: int(x["takeoff_frame"])), start=1):
            to_f = max(0, min(n_frames - 1, int(me["takeoff_frame"])))
            ld_raw = me.get("landing_frame")
            ld_f = max(to_f, min(n_frames - 1, int(ld_raw))) if ld_raw is not None else None
            app_raw = me.get("approach_start_frame")
            if app_raw is not None:
                app_f = max(0, min(to_f, int(app_raw)))
            else:
                prev_ld = raw_events[-1]["landing_frame"] if raw_events else None
                prev_bound = (prev_ld + post_ld_margin) if prev_ld is not None else first_valid
                app_f = max(first_valid, prev_bound, to_f - max_app_frames)
                app_f = min(app_f, to_f)

            air_frames = (ld_f - to_f) if ld_f is not None else None
            play_air = round(float(play_t[ld_f] - play_t[to_f]), 4) if ld_f is not None else None
            real_air = (
                round(float(real_t[ld_f] - real_t[to_f]), 4)
                if (ld_f is not None and real_confirmed and real_t is not None)
                else None
            )
            raw_events.append(
                {
                    "event_id": idx,
                    "approach_start_frame": int(app_f),
                    "takeoff_frame": int(to_f),
                    "landing_frame": int(ld_f) if ld_f is not None else None,
                    "airtime_frames": int(air_frames) if air_frames is not None else None,
                    "playback_airtime_s": play_air,
                    "real_airtime_s": real_air,
                    "detect_confidence": 1.0,
                    "detect_cues": ["manual_override"],
                }
            )
        return raw_events

    vy_up, ay_up = _compute_bg_vertical_kinematics(skel_frames, tracking, homographies, fps)
    contact_runs = (
        _detect_contact_air_runs(gem_3d["foot_contact"], cfg)
        if (gem_3d is not None and "foot_contact" in gem_3d)
        else []
    )
    kin_runs = _detect_kinematics_air_runs(vy_up, ay_up, cfg)

    # 融合两类候选
    merged: list[dict[str, Any]] = []
    used_kin: set[int] = set()

    for cr in contact_runs:
        to_c = cr["takeoff_frame"]
        best_ki: int | None = None
        best_dist = min_gap + 1
        for ki, kr in enumerate(kin_runs):
            if ki in used_kin:
                continue
            dist = abs(kr["takeoff_frame"] - to_c)
            if dist <= min_gap and dist < best_dist:
                best_dist = dist
                best_ki = ki

        cues = ["gem_contact"]
        conf = 0.68 + 0.14 * cr["strength"]
        to_final = to_c
        ld_final = cr["landing_frame"]

        if best_ki is not None:
            used_kin.add(best_ki)
            kr = kin_runs[best_ki]
            cues.append("vertical_kinematics")
            conf = min(0.98, 0.84 + 0.08 * cr["strength"] + 0.06 * kr["strength"])
            # 若两线索接近，优先保持 contact 精修点，必要时向垂向速度峰值微调
            if abs(kr["takeoff_frame"] - to_c) <= refine_w:
                to_final = int(round(0.65 * to_c + 0.35 * kr["takeoff_frame"]))
            if ld_final is None and kr["landing_frame"] is not None:
                ld_final = kr["landing_frame"]

        merged.append(
            {
                "takeoff_frame": int(to_final),
                "landing_frame": int(ld_final) if ld_final is not None else None,
                "detect_confidence": round(float(conf), 3),
                "detect_cues": cues,
            }
        )

    fc_arr = gem_3d["foot_contact"] if (gem_3d is not None and "foot_contact" in gem_3d) else None
    c_on_thr = float(cfg.get("contact_on_thr", 0.55))
    strong_c_thr = float(cfg.get("kinematics_strong_contact_suppress_thr", 0.82))

    for ki, kr in enumerate(kin_runs):
        if ki in used_kin:
            continue
        # 若 GEM-X 足部触地信号在整个候选窗口内仍强力触地，说明只是沿雪坡/弧管起伏，未真正离地
        if fc_arr is not None:
            s_fc = max(0, int(kr["takeoff_frame"]))
            e_fc = min(len(fc_arr), int(kr["air_end_frame"]) + 1)
            seg_fc = fc_arr[s_fc:e_fc]
            seg_fc = seg_fc[np.isfinite(seg_fc)]
            if len(seg_fc) > 0:
                min_fc = float(np.min(seg_fc))
                if (contact_runs and min_fc >= c_on_thr) or min_fc >= strong_c_thr:
                    continue
        merged.append(
            {
                "takeoff_frame": int(kr["takeoff_frame"]),
                "landing_frame": int(kr["landing_frame"]) if kr["landing_frame"] is not None else None,
                "detect_confidence": round(float(0.58 + 0.16 * kr["strength"]), 3),
                "detect_cues": ["vertical_kinematics"],
            }
        )

    # 按时间排序并去重：
    # (1) 间隔 < min_gap 时保留置信度更高者；
    # (2) 物理滞空互斥：前一次高置信跳跃尚未落地（cand.TO <= prev.LD）期间禁止插入空中伪起跳。
    merged.sort(key=lambda x: x["takeoff_frame"])
    dedup: list[dict[str, Any]] = []
    for cand in merged:
        if dedup:
            prev = dedup[-1]
            prev_ld = prev.get("landing_frame")
            too_close = (cand["takeoff_frame"] - prev["takeoff_frame"]) < min_gap
            inside_prev_air = prev_ld is not None and cand["takeoff_frame"] <= int(prev_ld)
            if too_close or inside_prev_air:
                if cand["detect_confidence"] > prev["detect_confidence"]:
                    dedup[-1] = cand
                continue
        dedup.append(cand)

    scene_cuts = [k for k, h in enumerate(homographies) if h.get("status") == "scene_cut"]
    min_approach = max(0, int(cfg.get("min_approach_frames", 4)))

    # 分配 event_id、approach_start_frame 与滞空时间（过滤无助滑的边缘/硬切伪事件）
    events: list[dict[str, Any]] = []
    for raw_idx, ev in enumerate(dedup):
        to_f = max(0, min(n_frames - 1, int(ev["takeoff_frame"])))
        ld_f = ev["landing_frame"]
        if ld_f is not None:
            ld_f = max(to_f, min(n_frames - 1, int(ld_f)))
            # 确保不会越过下一次起跳
            if raw_idx + 1 < len(dedup):
                next_to = int(dedup[raw_idx + 1]["takeoff_frame"])
                if ld_f >= next_to:
                    ld_f = max(to_f, next_to - 1)

        prev_bound = first_valid
        if events:
            prev_ld = events[-1]["landing_frame"]
            if prev_ld is not None:
                prev_bound = prev_ld + post_ld_margin
            else:
                prev_bound = events[-1]["takeoff_frame"] + post_ld_margin

        # 走线起点不得跨越硬切镜头
        for sc in scene_cuts:
            if prev_bound < sc <= to_f:
                prev_bound = sc

        app_f = max(first_valid, prev_bound, to_f - max_app_frames)
        app_f = max(0, min(app_f, to_f))
        if to_f < min_approach or (to_f - app_f) < min_approach:
            continue

        air_frames = (ld_f - to_f) if ld_f is not None else None
        play_air = round(float(play_t[ld_f] - play_t[to_f]), 4) if ld_f is not None else None
        real_air = (
            round(float(real_t[ld_f] - real_t[to_f]), 4)
            if (ld_f is not None and real_confirmed and real_t is not None)
            else None
        )

        events.append(
            {
                "event_id": len(events) + 1,
                "approach_start_frame": int(app_f),
                "takeoff_frame": int(to_f),
                "landing_frame": int(ld_f) if ld_f is not None else None,
                "airtime_frames": int(air_frames) if air_frames is not None else None,
                "playback_airtime_s": play_air,
                "real_airtime_s": real_air,
                "detect_confidence": ev["detect_confidence"],
                "detect_cues": ev["detect_cues"],
            }
        )

    return events


# ============================================================================
# 5. 膝关节夹角变化、充分度分级与爆发/持续发力曲线模型
# ============================================================================


def compute_knee_angle_series(
    gem_3d: dict[str, np.ndarray] | None,
    skel_frames: list[dict[str, Any]],
    time_contract: dict[str, Any] | None,
    fps: float,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """计算逐帧左右膝内角、综合角及角速度序列（3D 主路线 + 2D 回退）。"""
    n = len(skel_frames)
    idx_map = _soma_indices()
    prefer_3d = bool(cfg.get("prefer_3d", True))
    smooth_w = int(cfg.get("smooth_window_frames", 5))

    j3d_cam = gem_3d["j3d_cam"] if gem_3d is not None else None
    play_t, real_t, real_confirmed, slowmo = _extract_time_axes(n, fps, time_contract)

    left_raw = np.full(n, np.nan, dtype=np.float64)
    right_raw = np.full(n, np.nan, dtype=np.float64)
    sources: list[str] = ["none"] * n

    for k in range(n):
        fd = skel_frames[k]
        if fd.get("status") != "skeleton":
            continue

        l_ang: float | None = None
        r_ang: float | None = None
        src = "none"

        if prefer_3d and j3d_cam is not None and k < len(j3d_cam):
            l_ang = compute_interior_angle_deg(
                j3d_cam[k, idx_map["LeftLeg"]],
                j3d_cam[k, idx_map["LeftShin"]],
                j3d_cam[k, idx_map["LeftFoot"]],
            )
            r_ang = compute_interior_angle_deg(
                j3d_cam[k, idx_map["RightLeg"]],
                j3d_cam[k, idx_map["RightShin"]],
                j3d_cam[k, idx_map["RightFoot"]],
            )
            if l_ang is not None or r_ang is not None:
                src = "3d"

        if src == "none":
            joints = fd.get("joints")
            if isinstance(joints, dict):
                if all(joints.get(nm) is not None for nm in ("LeftLeg", "LeftShin", "LeftFoot")):
                    l_ang = compute_interior_angle_deg(
                        joints["LeftLeg"], joints["LeftShin"], joints["LeftFoot"]
                    )
                if all(joints.get(nm) is not None for nm in ("RightLeg", "RightShin", "RightFoot")):
                    r_ang = compute_interior_angle_deg(
                        joints["RightLeg"], joints["RightShin"], joints["RightFoot"]
                    )
                if l_ang is not None or r_ang is not None:
                    src = "2d_fallback"

        if l_ang is not None:
            left_raw[k] = l_ang
        if r_ang is not None:
            right_raw[k] = r_ang
        sources[k] = src

    left_deg = _binomial_smooth_1d(left_raw, window=smooth_w)
    right_deg = _binomial_smooth_1d(right_raw, window=smooth_w)

    mean_deg = np.full(n, np.nan, dtype=np.float64)
    lr_diff_deg = np.full(n, np.nan, dtype=np.float64)
    for k in range(n):
        lv, rv = left_deg[k], right_deg[k]
        if np.isfinite(lv) and np.isfinite(rv):
            mean_deg[k] = 0.5 * (lv + rv)
            lr_diff_deg[k] = lv - rv
        elif np.isfinite(lv):
            mean_deg[k] = lv
        elif np.isfinite(rv):
            mean_deg[k] = rv

    vel_play = {
        "left": _central_derivative(left_deg, play_t),
        "right": _central_derivative(right_deg, play_t),
        "mean": _central_derivative(mean_deg, play_t),
    }
    vel_real = (
        {
            "left": _central_derivative(left_deg, real_t),
            "right": _central_derivative(right_deg, real_t),
            "mean": _central_derivative(mean_deg, real_t),
        }
        if (real_confirmed and real_t is not None)
        else None
    )

    return {
        "play_t": play_t,
        "real_t": real_t,
        "real_time_confirmed": real_confirmed,
        "slowmo_factor": slowmo,
        "left_deg": left_deg,
        "right_deg": right_deg,
        "mean_deg": mean_deg,
        "lr_diff_deg": lr_diff_deg,
        "sources": sources,
        "vel_play": vel_play,
        "vel_real": vel_real,
    }


def _interp_crossing_time(
    times: np.ndarray,
    values: np.ndarray,
    s_idx: int,
    e_idx: int,
    target: float,
    from_end: bool = False,
) -> float:
    """在单调/准单调区段 [s_idx, e_idx] 线性插值穿越 target 的亚帧时刻。"""
    if e_idx <= s_idx:
        return float(times[s_idx])
    rng = range(e_idx - 1, s_idx - 1, -1) if from_end else range(s_idx, e_idx)
    for k in rng:
        v0, v1 = float(values[k]), float(values[k + 1])
        if not (math.isfinite(v0) and math.isfinite(v1)):
            continue
        if v0 <= target <= v1:
            if abs(v1 - v0) < 1e-9:
                return float(times[k])
            alpha = (target - v0) / (v1 - v0)
            return float(times[k] + alpha * (times[k + 1] - times[k]))
    return float(times[s_idx] if from_end else times[e_idx])


def _interp_value_at_time(times: np.ndarray, values: np.ndarray, t_query: float) -> float:
    finite = np.isfinite(values)
    if not finite.any():
        return float("nan")
    return float(np.interp(t_query, times[finite], values[finite]))


def _analyze_single_track(
    angles: np.ndarray,
    vel_play: np.ndarray,
    vel_real: np.ndarray | None,
    play_t: np.ndarray,
    real_t: np.ndarray | None,
    search_s: int,
    peak_s: int,
    peak_e: int,
) -> dict[str, Any] | None:
    """分析单条膝角序列（left / right / mean）在起跳窗内的蹬伸与下压特征。"""
    peak_slice = angles[peak_s : peak_e + 1]
    if not np.isfinite(peak_slice).any():
        return None

    rel_max = int(np.nanargmax(peak_slice))
    peak_frame = peak_s + rel_max
    max_angle = float(angles[peak_frame])

    pre_slice = angles[search_s : peak_frame + 1]
    if not np.isfinite(pre_slice).any():
        return None

    rel_min = int(np.nanargmin(pre_slice))
    crouch_frame = search_s + rel_min
    min_angle = float(angles[crouch_frame])
    delta_deg = max(0.0, max_angle - min_angle)

    # 检测临台下压吸收幅度：在 [search_s, peak_e] 中寻找最大向下屈膝幅值
    win_slice = angles[search_s : peak_e + 1]
    absorb_drop = 0.0
    if np.isfinite(win_slice).sum() >= 2:
        running_max = -1e9
        for val in win_slice:
            if not np.isfinite(val):
                continue
            running_max = max(running_max, float(val))
            absorb_drop = max(absorb_drop, running_max - float(val))

    # 角速度峰值与有效蹬伸区段 [crouch_frame, peak_frame]
    ext_play_dur = float(play_t[peak_frame] - play_t[crouch_frame])
    ext_real_dur = (
        float(real_t[peak_frame] - real_t[crouch_frame]) if real_t is not None else None
    )

    seg_vp = vel_play[crouch_frame : peak_frame + 1]
    if np.isfinite(seg_vp).any() and peak_frame > crouch_frame:
        rel_vp = int(np.nanargmax(seg_vp))
        vel_peak_frame = crouch_frame + rel_vp
        peak_vel_play = max(0.0, float(seg_vp[rel_vp]))
    else:
        vel_peak_frame = peak_frame
        peak_vel_play = 0.0

    peak_vel_real: float | None = None
    if vel_real is not None:
        seg_vr = vel_real[crouch_frame : peak_frame + 1]
        if np.isfinite(seg_vr).any() and peak_frame > crouch_frame:
            peak_vel_real = max(0.0, float(np.nanmax(seg_vr)))
        else:
            peak_vel_real = 0.0

    # 亚帧有效蹬伸时长 t_10_90（慢放与真实时间均精确计算）
    if delta_deg > 1e-3 and peak_frame > crouch_frame:
        y10 = min_angle + 0.10 * delta_deg
        y90 = min_angle + 0.90 * delta_deg
        t10_play = _interp_crossing_time(play_t, angles, crouch_frame, peak_frame, y10, from_end=True)
        # 确保 t90 在 t10 之后
        k10 = int(np.searchsorted(play_t, t10_play, side="left"))
        k10 = max(crouch_frame, min(peak_frame, k10))
        t90_play = _interp_crossing_time(play_t, angles, k10, peak_frame, y90, from_end=False)
        t10_90_play = max(0.0, t90_play - t10_play)
        if real_t is not None:
            t10_real = _interp_crossing_time(real_t, angles, crouch_frame, peak_frame, y10, from_end=True)
            t90_real = _interp_crossing_time(real_t, angles, k10, peak_frame, y90, from_end=False)
            t10_90_real: float | None = max(0.0, t90_real - t10_real)
        else:
            t10_90_real = None
    else:
        t10_90_play = 0.0
        t10_90_real = 0.0 if real_t is not None else None

    mean_vel_play = (delta_deg / ext_play_dur) if ext_play_dur > 1e-6 else 0.0
    mean_vel_real = (
        (delta_deg / ext_real_dur) if (ext_real_dur is not None and ext_real_dur > 1e-6) else (0.0 if real_t is not None else None)
    )

    # 无量纲峰均角速度比（与慢放倍率完全无关）
    burstiness = (peak_vel_play / mean_vel_play) if mean_vel_play > 1e-6 else 0.0

    # 30% 峰值角速度窗内完成的 Δθ 占比（与慢放倍率完全无关）
    if delta_deg > 1e-3 and ext_play_dur > 1e-6:
        half_w = 0.15 * ext_play_dur
        t_center = float(play_t[vel_peak_frame])
        t_lo = max(float(play_t[crouch_frame]), t_center - half_w)
        t_hi = min(float(play_t[peak_frame]), t_center + half_w)
        # 若贴边被截断，向另一侧补齐 30% 窗宽
        if (t_hi - t_lo) < 0.30 * ext_play_dur:
            if t_lo <= float(play_t[crouch_frame]) + 1e-9:
                t_hi = min(float(play_t[peak_frame]), t_lo + 0.30 * ext_play_dur)
            else:
                t_lo = max(float(play_t[crouch_frame]), t_hi - 0.30 * ext_play_dur)
        v_lo = _interp_value_at_time(play_t, angles, t_lo)
        v_hi = _interp_value_at_time(play_t, angles, t_hi)
        conc30 = float(np.clip((v_hi - v_lo) / delta_deg, 0.0, 1.0)) if (math.isfinite(v_lo) and math.isfinite(v_hi)) else 0.0
    else:
        conc30 = 0.0

    return {
        "crouch_frame": int(crouch_frame),
        "peak_frame": int(peak_frame),
        "vel_peak_frame": int(vel_peak_frame),
        "min_angle_deg": round(min_angle, 2),
        "max_angle_deg": round(max_angle, 2),
        "delta_angle_deg": round(delta_deg, 2),
        "absorb_drop_deg": round(absorb_drop, 2),
        "playback_duration_s": round(ext_play_dur, 4),
        "real_duration_s": round(ext_real_dur, 4) if ext_real_dur is not None else None,
        "playback_t_10_90_s": round(t10_90_play, 4),
        "real_t_10_90_s": round(t10_90_real, 4) if t10_90_real is not None else None,
        "playback_peak_vel_deg_s": round(peak_vel_play, 2),
        "real_peak_vel_deg_s": round(peak_vel_real, 2) if peak_vel_real is not None else None,
        "playback_mean_vel_deg_s": round(mean_vel_play, 2),
        "real_mean_vel_deg_s": round(mean_vel_real, 2) if mean_vel_real is not None else None,
        "burstiness_ratio": round(float(burstiness), 3),
        "concentration_30pct": round(float(conc30), 3),
    }


def _classify_pop_grade(track: dict[str, Any], cfg: dict[str, Any]) -> str:
    no_pop_max = float(cfg.get("no_pop_max_deg", 10.0))
    full_pop_min = float(cfg.get("full_pop_min_deg", 25.0))
    absorb_min = float(cfg.get("absorb_min_deg", 10.0))

    delta = float(track["delta_angle_deg"])
    absorb = float(track["absorb_drop_deg"])
    if delta >= full_pop_min:
        return "full_pop"
    if delta >= no_pop_max:
        return "partial_pop"
    if absorb >= absorb_min:
        return "absorb"
    return "no_pop"


def _classify_power_type(
    pop_grade: str,
    track: dict[str, Any],
    real_time_confirmed: bool,
    cfg: dict[str, Any],
) -> tuple[str, str]:
    if pop_grade in ("no_pop", "absorb", "unknown"):
        return "none", ("real_time" if real_time_confirmed else "shape_only_unconfirmed_slowmo")

    pp = cfg.get("power_profile", {})
    burst = float(track["burstiness_ratio"])
    conc30 = float(track["concentration_30pct"])

    if real_time_confirmed and track["real_t_10_90_s"] is not None and track["real_peak_vel_deg_s"] is not None:
        t1090 = float(track["real_t_10_90_s"])
        pvel = float(track["real_peak_vel_deg_s"])
        exp_t = float(pp.get("explosive_max_t10_90_s", 0.18))
        exp_v = float(pp.get("explosive_min_peak_vel_deg_s", 180.0))
        exp_b = float(pp.get("explosive_burstiness_min", 2.2))
        exp_bt = float(pp.get("explosive_burstiness_max_t10_90_s", 0.25))
        sus_t = float(pp.get("sustained_min_t10_90_s", 0.26))
        sus_b = float(pp.get("sustained_burstiness_max", 1.7))

        if (t1090 <= exp_t and pvel >= exp_v) or (burst >= exp_b and t1090 <= exp_bt):
            return "explosive", "real_time"
        if t1090 >= sus_t and burst <= sus_b:
            return "sustained", "real_time"
        return "progressive", "real_time"

    # 慢放倍率未确认：严格采用无量纲波形尖峰度与集中度分类
    sh_exp_b = float(pp.get("shape_only_explosive_burstiness_min", 2.0))
    sh_exp_c = float(pp.get("shape_only_explosive_conc30_min", 0.55))
    sh_sus_b = float(pp.get("shape_only_sustained_burstiness_max", 1.55))
    sh_sus_c = float(pp.get("shape_only_sustained_conc30_max", 0.42))

    if burst >= sh_exp_b or conc30 >= sh_exp_c:
        return "explosive", "shape_only_unconfirmed_slowmo"
    if burst <= sh_sus_b and conc30 <= sh_sus_c:
        return "sustained", "shape_only_unconfirmed_slowmo"
    return "progressive", "shape_only_unconfirmed_slowmo"


def analyze_event_knee_takeoff(
    event: dict[str, Any],
    knee_series: dict[str, Any],
    fps: float,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """对单个起跳事件执行双腿/综合膝角变化、充分度分级与发力模式分析。"""
    n = len(knee_series["mean_deg"])
    to_f = int(event["takeoff_frame"])
    app_f = int(event["approach_start_frame"])
    ld_f = event.get("landing_frame")

    pre_frames = max(2, int(round(float(cfg.get("pre_search_sec", 0.8)) * fps)))
    post_frames = max(0, int(round(float(cfg.get("post_margin_sec", 0.10)) * fps)))
    peak_pre_frames = max(1, int(round(float(cfg.get("peak_pre_window_sec", 0.15)) * fps)))

    search_s = max(app_f, to_f - pre_frames)
    peak_s = max(search_s, to_f - peak_pre_frames)
    peak_e = min(n - 1, to_f + post_frames)
    if ld_f is not None:
        peak_e = min(peak_e, int(ld_f))
    if peak_e < peak_s:
        peak_e = peak_s

    play_t = knee_series["play_t"]
    real_t = knee_series["real_t"]
    real_confirmed = bool(knee_series["real_time_confirmed"])
    vr_map = knee_series["vel_real"]

    tracks: dict[str, dict[str, Any] | None] = {}
    for name in ("left", "right", "mean"):
        tracks[name] = _analyze_single_track(
            knee_series[f"{name}_deg"],
            knee_series["vel_play"][name],
            vr_map[name] if vr_map is not None else None,
            play_t,
            real_t,
            search_s,
            peak_s,
            peak_e,
        )

    # 判定角度来源（窗口内是否以 3D 为主）
    win_srcs = [s for s in knee_series["sources"][search_s : peak_e + 1] if s != "none"]
    if not win_srcs:
        angle_source = "none"
    else:
        n_3d = sum(1 for s in win_srcs if s == "3d")
        angle_source = "3d" if n_3d >= len(win_srcs) / 2.0 else "2d_fallback"

    t_left, t_right, t_mean = tracks["left"], tracks["right"], tracks["mean"]
    if t_mean is None and t_left is None and t_right is None:
        zh_g, en_g = POP_GRADE_LABELS["unknown"]
        zh_p, en_p = POWER_TYPE_LABELS["none"]
        return {
            "angle_source": angle_source,
            "search_window_frames": [search_s, peak_e],
            "leg_sync_mode": "unknown",
            "primary_track": "mean",
            "pop_grade": "unknown",
            "pop_grade_zh": zh_g,
            "pop_grade_en": en_g,
            "power_type": "none",
            "power_type_zh": zh_p,
            "power_type_en": en_p,
            "power_time_basis": "real_time" if real_confirmed else "shape_only_unconfirmed_slowmo",
            "tracks": tracks,
        }

    # 计算左右腿相位差与对称度，兼顾双板同步蹬伸与单板错峰 Ollie/Nollie
    lr_phase_lag_play_s: float | None = None
    lr_phase_lag_real_s: float | None = None
    lr_asym_deg: float | None = None
    if t_left is not None and t_right is not None:
        lr_phase_lag_play_s = round(
            abs(float(play_t[t_left["vel_peak_frame"]] - play_t[t_right["vel_peak_frame"]])),
            4,
        )
        if real_t is not None:
            lr_phase_lag_real_s = round(
                abs(float(real_t[t_left["vel_peak_frame"]] - real_t[t_right["vel_peak_frame"]])),
                4,
            )
        lr_asym_deg = round(abs(t_left["delta_angle_deg"] - t_right["delta_angle_deg"]), 2)

    full_min = float(cfg.get("full_pop_min_deg", 25.0))
    stagger_diff = float(cfg.get("ollie_stagger_diff_deg", 8.0))
    phase_thr = float(cfg.get("ollie_phase_lag_sec", 0.10))

    primary_name = "mean"
    leg_sync_mode = "bilateral"
    mean_delta = t_mean["delta_angle_deg"] if t_mean is not None else 0.0

    best_single_name: str | None = None
    best_single: dict[str, Any] | None = None
    for cand_nm in ("left", "right"):
        cand = tracks[cand_nm]
        if cand is not None and (best_single is None or cand["delta_angle_deg"] > best_single["delta_angle_deg"]):
            best_single_name = cand_nm
            best_single = cand

    if t_mean is None and best_single_name is not None:
        primary_name = best_single_name
        leg_sync_mode = f"single_{best_single_name}"
    elif best_single is not None and best_single_name is not None:
        lag_check = lr_phase_lag_real_s if lr_phase_lag_real_s is not None else lr_phase_lag_play_s
        if (
            best_single["delta_angle_deg"] >= full_min
            and (best_single["delta_angle_deg"] - mean_delta) >= stagger_diff
            and (lag_check is None or lag_check >= phase_thr or (lr_asym_deg is not None and lr_asym_deg >= stagger_diff * 1.5))
        ):
            primary_name = best_single_name
            leg_sync_mode = f"staggered_{best_single_name}"

    primary = tracks[primary_name]
    assert primary is not None
    pop_grade = _classify_pop_grade(primary, cfg)
    power_type, power_basis = _classify_power_type(pop_grade, primary, real_confirmed, cfg)
    zh_g, en_g = POP_GRADE_LABELS[pop_grade]
    zh_p, en_p = POWER_TYPE_LABELS[power_type]

    return {
        "angle_source": angle_source,
        "search_window_frames": [int(search_s), int(peak_e)],
        "leg_sync_mode": leg_sync_mode,
        "primary_track": primary_name,
        "pop_grade": pop_grade,
        "pop_grade_zh": zh_g,
        "pop_grade_en": en_g,
        "power_type": power_type,
        "power_type_zh": zh_p,
        "power_type_en": en_p,
        "power_time_basis": power_basis,
        "crouch_frame": primary["crouch_frame"],
        "peak_frame": primary["peak_frame"],
        "vel_peak_frame": primary["vel_peak_frame"],
        "min_angle_deg": primary["min_angle_deg"],
        "max_angle_deg": primary["max_angle_deg"],
        "delta_angle_deg": primary["delta_angle_deg"],
        "absorb_drop_deg": primary["absorb_drop_deg"],
        "playback_duration_s": primary["playback_duration_s"],
        "real_duration_s": primary["real_duration_s"],
        "playback_t_10_90_s": primary["playback_t_10_90_s"],
        "real_t_10_90_s": primary["real_t_10_90_s"],
        "playback_peak_vel_deg_s": primary["playback_peak_vel_deg_s"],
        "real_peak_vel_deg_s": primary["real_peak_vel_deg_s"],
        "playback_mean_vel_deg_s": primary["playback_mean_vel_deg_s"],
        "real_mean_vel_deg_s": primary["real_mean_vel_deg_s"],
        "burstiness_ratio": primary["burstiness_ratio"],
        "concentration_30pct": primary["concentration_30pct"],
        "lr_phase_lag_playback_s": lr_phase_lag_play_s,
        "lr_phase_lag_real_s": lr_phase_lag_real_s,
        "lr_delta_asymmetry_deg": lr_asym_deg,
        "tracks": tracks,
    }


# ============================================================================
# 6. 单视频端到端分析主入口
# ============================================================================


def _round_or_none(val: float, ndigits: int = 2) -> float | None:
    return round(float(val), ndigits) if np.isfinite(val) else None


def analyze_video_takeoff(
    video_id: str,
    skel_doc: dict[str, Any],
    tracking: list[dict[str, Any]],
    *,
    gem_3d: dict[str, np.ndarray] | None = None,
    video_path: Path | None = None,
    time_contract: dict[str, Any] | None = None,
    static_cam: bool = False,
    cfg: dict[str, Any] | None = None,
    manual_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """对单条视频执行完整 M7 走线 + 起跳膝关节分析，返回结构化文档。"""
    m7_cfg = cfg if cfg is not None else default_takeoff_config()
    ev_cfg = m7_cfg.get("event_detect", {})
    wl_cfg = m7_cfg.get("walkline", {})
    ka_cfg = m7_cfg.get("knee_angle", {})

    skel_frames = skel_doc.get("frames_data") or []
    n_frames = len(skel_frames)
    fps = float(skel_doc.get("fps") or 30.0)

    # 1. 提取人的整体走向先验 + 严格脚底支撑面双层 RANSAC + 卡尔曼-RTS 运动滤波
    travel_priors = compute_athlete_travel_priors(skel_frames, tracking)
    raw_homographies = estimate_frame_homographies(
        video_path=video_path,
        tracking=tracking,
        static_cam=static_cam,
        cfg=wl_cfg.get("homography", {}),
        travel_priors=travel_priors,
    )
    kalman_cfg = wl_cfg.get("kalman", {})
    homographies = kalman_rts_smooth_camera_motion(raw_homographies, kalman_cfg)

    # 2. 髋中心到地面垂足点
    hip_ground = compute_hip_ground_points(gem_3d, skel_frames, tracking, wl_cfg)

    # 3. 多段起跳/离台事件自动检测
    events = detect_takeoff_events(
        gem_3d=gem_3d,
        skel_frames=skel_frames,
        tracking=tracking,
        homographies=homographies,
        time_contract=time_contract,
        fps=fps,
        cfg=ev_cfg,
        manual_events=manual_events,
    )

    # 3b. 第二层卡尔曼-RTS：在统一雪面坐标系内平滑每段进台走线（消除毛刺与回钩）
    hip_ground = kalman_rts_smooth_walkline_events(
        hip_ground,
        homographies,
        events,
        fps=fps,
        cfg=kalman_cfg,
    )

    # 4. 膝关节内角与角速度序列
    knee_series = compute_knee_angle_series(
        gem_3d=gem_3d,
        skel_frames=skel_frames,
        time_contract=time_contract,
        fps=fps,
        cfg=ka_cfg,
    )

    # 5. 逐事件汇总走线与膝角起跳分析
    for ev in events:
        s = int(ev["approach_start_frame"])
        e = int(ev["takeoff_frame"])
        valid_wl = [hg for hg in hip_ground[s : e + 1] if hg["ground_2d"] is not None]
        n_3d_gnd = sum(1 for hg in valid_wl if hg["ground_source"] == "3d_gravity")
        lat_vals = [
            float(hg["hip_foot_lateral_offset_ratio"])
            for hg in valid_wl
            if hg["hip_foot_lateral_offset_ratio"] is not None
        ]
        ev["walkline"] = {
            "n_points": len(valid_wl),
            "ground_source_3d_ratio": round(n_3d_gnd / len(valid_wl), 3) if valid_wl else 0.0,
            "mean_lateral_offset_ratio": round(float(np.mean(lat_vals)), 4) if lat_vals else None,
            "max_abs_lateral_offset_ratio": (
                round(float(np.max(np.abs(lat_vals))), 4) if lat_vals else None
            ),
        }
        ev["knee_takeoff"] = analyze_event_knee_takeoff(ev, knee_series, fps, ka_cfg)

    # 6. 稳定度汇总与逐帧记录（同时统计原始退化帧与卡尔曼桥接帧）
    confs = [float(h["stab_conf"]) for h in raw_homographies]
    degraded = sum(1 for h in raw_homographies if h["status"] == "degraded")
    bridged = sum(1 for h in homographies if h["status"] == "kalman_bridged")
    stab_summary = {
        "static_cam": bool(static_cam),
        "mean_conf": round(float(np.mean(confs)), 4) if confs else 0.0,
        "degraded_frames": int(degraded),
        "kalman_bridged_frames": int(bridged),
        "degraded_ratio_pct": round(degraded / n_frames * 100.0, 2) if n_frames > 0 else 0.0,
    }

    play_t = knee_series["play_t"]
    real_t = knee_series["real_t"]
    vp_mean = knee_series["vel_play"]["mean"]
    vr_mean = knee_series["vel_real"]["mean"] if knee_series["vel_real"] is not None else None
    foot_contact = gem_3d["foot_contact"] if (gem_3d is not None and "foot_contact" in gem_3d) else None

    frames_out: list[dict[str, Any]] = []
    for k in range(n_frames):
        hg = hip_ground[k]
        h_rec = homographies[k] if k < len(homographies) else None
        H_list = (
            [[round(float(x), 6) for x in row] for row in h_rec["H"]]
            if h_rec is not None
            else [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        frames_out.append(
            {
                "i": k,
                "t": round(float(play_t[k]), 4),
                "real_t": round(float(real_t[k]), 4) if real_t is not None else None,
                "hip_2d": hg["hip_2d"],
                "ground_2d": hg["ground_2d"],
                "plumb_px": hg["plumb_px"],
                "ground_source": hg["ground_source"],
                "hip_foot_lateral_offset_ratio": hg["hip_foot_lateral_offset_ratio"],
                "knee_left_deg": _round_or_none(knee_series["left_deg"][k], 2),
                "knee_right_deg": _round_or_none(knee_series["right_deg"][k], 2),
                "knee_mean_deg": _round_or_none(knee_series["mean_deg"][k], 2),
                "knee_vel_playback_deg_s": _round_or_none(vp_mean[k], 2),
                "knee_vel_real_deg_s": (
                    _round_or_none(vr_mean[k], 2) if vr_mean is not None else None
                ),
                "angle_source": knee_series["sources"][k],
                "foot_contact": (
                    _round_or_none(foot_contact[k], 4)
                    if (foot_contact is not None and k < len(foot_contact))
                    else None
                ),
                "H_prev_to_curr": H_list,
                "stab_conf": float(h_rec["stab_conf"]) if h_rec is not None else 0.0,
                "stab_status": str(h_rec["status"]) if h_rec is not None else "degraded",
            }
        )

    tc_summary = (
        time_contract.get("summary")
        if isinstance(time_contract, dict) and isinstance(time_contract.get("summary"), dict)
        else {
            "real_time_confirmed": bool(knee_series["real_time_confirmed"]),
            "slowmo_factor": knee_series["slowmo_factor"],
            "clip_fps": fps,
        }
    )

    return {
        "schema": SCHEMA_VERSION,
        "video": video_id,
        "fps": fps,
        "frames": n_frames,
        "static_cam": bool(static_cam),
        "time_contract": tc_summary,
        "stabilization_summary": stab_summary,
        "config": m7_cfg,
        "events": events,
        "frames_data": frames_out,
    }
