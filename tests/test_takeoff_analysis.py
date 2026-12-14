"""Airtime M7 滑雪走线与起跳膝关节发力曲线分析的确定性单元测试与端到端冒烟测试。"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from airtime import takeoff_analysis as ta
from airtime import takeoff_viz as tv
from airtime import time_contract as tc
from airtime.pipeline import m7_takeoff


def _make_knee_3d_pose(angle_deg: float, thigh_len: float = 0.45, shin_len: float = 0.45) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造指定膝关节内角（度，伸直=180°）的 3D 髋/膝/踝点（OpenCV 相机系：Y 向下，Z 向前）。"""
    hip = np.array([0.0, 0.0, 6.5], dtype=np.float64)
    knee = np.array([0.0, thigh_len, 6.5], dtype=np.float64)
    # 向量 u = hip - knee = (0, -thigh_len, 0)（向上）
    # 令向量 v = ankle - knee 与 u 夹角为 angle_deg（180° 时指向 +Y 向下伸直）
    rad = math.radians(angle_deg)
    v = np.array([0.0, -math.cos(rad) * shin_len, math.sin(rad) * shin_len], dtype=np.float64)
    ankle = knee + v
    return hip, knee, ankle


def _make_dummy_skel_frames(
    n: int,
    fps: float = 30.0,
    hip_y_seq: np.ndarray | None = None,
    hip_x_seq: np.ndarray | None = None,
    box_h: float = 200.0,
    knee_deg_2d: float | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """生成合成 skeleton.json 与 tracking.json。"""
    frames_data: list[dict[str, Any]] = []
    tracking: list[dict[str, Any]] = []
    for k in range(n):
        hx = float(hip_x_seq[k]) if hip_x_seq is not None else 320.0
        hy = float(hip_y_seq[k]) if hip_y_seq is not None else 240.0
        foot_y = hy + box_h * 0.45

        if knee_deg_2d is not None:
            rad = math.radians(knee_deg_2d)
            l_leg = [hx - 10.0, hy]
            l_shin = [hx - 10.0, hy + 45.0]
            # u = (0, -45), 令 v 与 u 夹角为 knee_deg_2d
            vx = math.sin(rad) * 45.0
            vy = -math.cos(rad) * 45.0
            l_foot = [l_shin[0] + vx, l_shin[1] + vy]
            r_leg = [hx + 10.0, hy]
            r_shin = [hx + 10.0, hy + 45.0]
            r_foot = [r_shin[0] + vx, r_shin[1] + vy]
        else:
            l_leg = [hx - 10.0, hy]
            l_shin = [hx - 12.0, hy + box_h * 0.22]
            l_foot = [hx - 12.0, foot_y]
            r_leg = [hx + 10.0, hy]
            r_shin = [hx + 12.0, hy + box_h * 0.22]
            r_foot = [hx + 12.0, foot_y]

        joints = {
            "Hips": [hx, hy],
            "Spine1": [hx, hy - box_h * 0.15],
            "Spine2": [hx, hy - box_h * 0.28],
            "Chest": [hx, hy - box_h * 0.38],
            "Neck1": [hx, hy - box_h * 0.44],
            "Neck2": [hx, hy - box_h * 0.48],
            "Head": [hx, hy - box_h * 0.52],
            "HeadEnd": [hx, hy - box_h * 0.58],
            "LeftLeg": l_leg,
            "LeftShin": l_shin,
            "LeftFoot": l_foot,
            "LeftToeBase": [l_foot[0] + 6.0, l_foot[1] + 2.0],
            "LeftToeEnd": [l_foot[0] + 12.0, l_foot[1] + 2.0],
            "RightLeg": r_leg,
            "RightShin": r_shin,
            "RightFoot": r_foot,
            "RightToeBase": [r_foot[0] + 6.0, r_foot[1] + 2.0],
            "RightToeEnd": [r_foot[0] + 12.0, r_foot[1] + 2.0],
        }
        sources = {jn: "fused" for jn in joints}
        frames_data.append(
            {
                "i": k,
                "t": round(k / fps, 4),
                "status": "skeleton",
                "joints": joints,
                "sources": sources,
                "quality": "ok",
            }
        )
        tracking.append(
            {
                "i": k,
                "t": round(k / fps, 4),
                "bbox": [hx - 45.0, hy - box_h * 0.55, hx + 45.0, hy + box_h * 0.45],
                "box_h": box_h,
                "source": "detect",
                "status": "skeleton",
            }
        )
    skel_doc = {"video": "synth", "frames": n, "fps": fps, "frames_data": frames_data}
    return skel_doc, tracking


def _build_gem_3d_from_angles(
    left_angles: np.ndarray,
    right_angles: np.ndarray,
    contact: np.ndarray,
    rot_mat: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """根据逐帧左右膝目标角度构造合法的 3D SOMA77 字典。"""
    n = len(left_angles)
    j3d = np.zeros((n, 77, 3), dtype=np.float32)
    # 默认世界系 Y 向上 → OpenCV 相机系 Y 向下：R_base = diag(1, -1, -1)
    R_base = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    R_eff = (rot_mat @ R_base) if rot_mat is not None else R_base
    R_arr = np.broadcast_to(R_eff, (n, 3, 3)).copy()
    K = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    K_arr = np.broadcast_to(K, (n, 3, 3)).copy()
    R_cam_extra = rot_mat.astype(np.float64) if rot_mat is not None else np.eye(3, dtype=np.float64)

    for k in range(n):
        lh, lk, la = _make_knee_3d_pose(float(left_angles[k]))
        rh, rk, ra = _make_knee_3d_pose(float(right_angles[k]))
        lh = lh + np.array([-0.10, 0.0, 0.0])
        lk = lk + np.array([-0.10, 0.0, 0.0])
        la = la + np.array([-0.10, 0.0, 0.0])
        rh = rh + np.array([0.10, 0.0, 0.0])
        rk = rk + np.array([0.10, 0.0, 0.0])
        ra = ra + np.array([0.10, 0.0, 0.0])
        hips = 0.5 * (lh + rh)
        # OpenCV 相机系 Y 向下，故头在髋的 -Y 方向
        head = hips + np.array([0.0, -0.75, 0.0])

        pts = {
            0: hips,
            6: head,
            67: lh,
            68: lk,
            69: la,
            70: la + np.array([0.0, 0.02, 0.08]),
            71: la + np.array([0.0, 0.02, 0.14]),
            72: rh,
            73: rk,
            74: ra,
            75: ra + np.array([0.0, 0.02, 0.08]),
            76: ra + np.array([0.0, 0.02, 0.14]),
        }
        for ji, p in pts.items():
            # 围绕相机前方深度 z=6.5m 施加相机横滚/旋转
            p_rot = R_cam_extra @ (p - np.array([0.0, 0.0, 6.5])) + np.array([0.0, 0.0, 6.5])
            j3d[k, ji] = p_rot.astype(np.float32)

    return {
        "j3d_cam": j3d,
        "j3d_world": j3d.copy(),
        "R_w2c": R_arr.astype(np.float32),
        "K": K_arr,
        "foot_contact": np.asarray(contact, dtype=np.float32),
        "camera_trusted": np.ones(n, dtype=bool),
    }


def _make_time_contract(n: int, fps: float = 30.0, slowmo_factor: float | None = None) -> dict[str, Any]:
    src_tl = {
        "source_frames": n,
        "source_time_base": "1/30000",
        "source_nominal_fps": fps,
        "source_avg_fps": fps,
        "is_vfr": False,
        "pts": [k * 1000 for k in range(n)],
        "pts_time_s": [round(k / fps, 6) for k in range(n)],
    }
    return tc.build_time_contract(src_tl, clip_frames=n, clip_fps=fps, slowmo_factor=slowmo_factor)


# ============================================================================
# 1. 3D/2D 膝关节内角精度与旋转不变性
# ============================================================================


def test_3d_knee_angle_exact_and_rotation_invariant() -> None:
    # 任意 3D 正交旋转（偏航 37° + 俯仰 23° + 横滚 -18°）
    a, b, c = math.radians(37), math.radians(23), math.radians(-18)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]])
    R = Rz @ Ry @ Rx

    for target in (90.0, 135.0, 180.0):
        hip, knee, ankle = _make_knee_3d_pose(target)
        ang_raw = ta.compute_interior_angle_deg(hip, knee, ankle)
        ang_rot = ta.compute_interior_angle_deg(R @ hip, R @ knee, R @ ankle)
        assert ang_raw == pytest.approx(target, abs=1e-3)
        assert ang_rot == pytest.approx(target, abs=1e-3)

    # 2D 回退验证
    skel_doc, _ = _make_dummy_skel_frames(15, knee_deg_2d=120.0)
    series_2d = ta.compute_knee_angle_series(
        gem_3d=None,
        skel_frames=skel_doc["frames_data"],
        time_contract=None,
        fps=30.0,
        cfg={"prefer_3d": True, "smooth_window_frames": 3},
    )
    assert all(s == "2d_fallback" for s in series_2d["sources"])
    assert series_2d["mean_deg"][7] == pytest.approx(120.0, abs=0.2)


# ============================================================================
# 2. 多段连续起跳自动检测（跳台 + 道具）
# ============================================================================


def test_multi_event_takeoff_detection_consecutive_features() -> None:
    n = 150
    fps = 30.0
    # 合成两次腾空抛物弧（事件1: TO=40, LD=64；事件2: TO=105, LD=123）
    hip_y = np.full(n, 300.0, dtype=np.float64)
    contact = np.full(n, 0.90, dtype=np.float32)

    for to_f, ld_f, amp in ((40, 64, 95.0), (105, 123, 60.0)):
        dur = ld_f - to_f
        for k in range(to_f, ld_f + 1):
            u = (k - to_f) / dur
            # 抛物线向上抬升（图像 y 减小）
            hip_y[k] = 300.0 - 4.0 * amp * u * (1.0 - u)
        contact[to_f:ld_f] = 0.08

    skel_doc, tracking = _make_dummy_skel_frames(n, fps=fps, hip_y_seq=hip_y)
    angles = np.full(n, 145.0, dtype=np.float64)
    gem_3d = _build_gem_3d_from_angles(angles, angles, contact)
    homos = [{"i": k, "H": np.eye(3), "stab_conf": 1.0, "status": "static"} for k in range(n)]
    cfg = ta.default_takeoff_config()["event_detect"]

    events = ta.detect_takeoff_events(
        gem_3d=gem_3d,
        skel_frames=skel_doc["frames_data"],
        tracking=tracking,
        homographies=homos,
        time_contract=_make_time_contract(n, fps, slowmo_factor=1.0),
        fps=fps,
        cfg=cfg,
    )
    assert len(events) == 2
    assert abs(events[0]["takeoff_frame"] - 40) <= 2
    assert abs(events[1]["takeoff_frame"] - 105) <= 2
    assert "gem_contact" in events[0]["detect_cues"]
    assert "vertical_kinematics" in events[0]["detect_cues"]
    # 第 2 段走线起点不得早于第 1 段落地帧
    assert events[1]["approach_start_frame"] >= events[0]["landing_frame"]

    # 无 GEM-X contact 时自动退回垂向运动学检测
    events_kin_only = ta.detect_takeoff_events(
        gem_3d=None,
        skel_frames=skel_doc["frames_data"],
        tracking=tracking,
        homographies=homos,
        time_contract=None,
        fps=fps,
        cfg=cfg,
    )
    assert len(events_kin_only) == 2
    assert all(e["detect_cues"] == ["vertical_kinematics"] for e in events_kin_only)


# ============================================================================
# 3. 充分度分级（未起跳/不充分/充分/下压吸收）与单板错峰 Ollie 兼容
# ============================================================================


@pytest.mark.parametrize(
    ("curve_kind", "expected_grade"),
    [
        ("no_pop", "no_pop"),
        ("partial_pop", "partial_pop"),
        ("full_pop", "full_pop"),
        ("absorb", "absorb"),
    ],
)
def test_pop_grading_categories(curve_kind: str, expected_grade: str) -> None:
    n = 60
    fps = 30.0
    to_f = 38
    ang = np.full(n, 130.0, dtype=np.float64)
    if curve_kind == "no_pop":
        ang[30:40] = np.linspace(130.0, 134.0, 10)
        ang[40:] = 134.0
    elif curve_kind == "partial_pop":
        ang[30:39] = np.linspace(128.0, 146.0, 9)
        ang[39:] = 146.0
    elif curve_kind == "full_pop":
        ang[28:39] = np.linspace(115.0, 160.0, 11)
        ang[39:] = 160.0
    elif curve_kind == "absorb":
        ang[24:40] = np.linspace(158.0, 128.0, 16)
        ang[40:] = 128.0

    skel_doc, _ = _make_dummy_skel_frames(n, fps=fps)
    gem_3d = _build_gem_3d_from_angles(ang, ang, np.ones(n, dtype=np.float32))
    ka_cfg = ta.default_takeoff_config()["knee_angle"]
    series = ta.compute_knee_angle_series(gem_3d, skel_doc["frames_data"], _make_time_contract(n, fps, 1.0), fps, ka_cfg)
    ev = {"event_id": 1, "approach_start_frame": 5, "takeoff_frame": to_f, "landing_frame": 55}
    res = ta.analyze_event_knee_takeoff(ev, series, fps, ka_cfg)
    assert res["pop_grade"] == expected_grade


def test_snowboard_staggered_ollie_not_diluted() -> None:
    n = 60
    fps = 30.0
    to_f = 38
    # 左腿（后脚）在台唇强力爆发伸展 115->160°（+45°）；右腿（前脚）已提前收腿下压 155->120°
    left = np.full(n, 115.0, dtype=np.float64)
    left[31:39] = np.linspace(115.0, 160.0, 8)
    left[39:] = 158.0

    right = np.full(n, 155.0, dtype=np.float64)
    right[28:39] = np.linspace(155.0, 120.0, 11)
    right[39:] = 120.0

    skel_doc, _ = _make_dummy_skel_frames(n, fps=fps)
    gem_3d = _build_gem_3d_from_angles(left, right, np.ones(n, dtype=np.float32))
    ka_cfg = ta.default_takeoff_config()["knee_angle"]
    series = ta.compute_knee_angle_series(gem_3d, skel_doc["frames_data"], _make_time_contract(n, fps, 1.0), fps, ka_cfg)
    ev = {"event_id": 1, "approach_start_frame": 5, "takeoff_frame": to_f, "landing_frame": 55}
    res = ta.analyze_event_knee_takeoff(ev, series, fps, ka_cfg)

    assert res["leg_sync_mode"] == "staggered_left"
    assert res["primary_track"] == "left"
    assert res["pop_grade"] == "full_pop"
    assert res["delta_angle_deg"] >= 35.0


# ============================================================================
# 4. 爆发发力 vs 持续发力 & 慢放时序契约不变性
# ============================================================================


def _make_explosive_and_sustained_curves(scale_frames: int = 1) -> tuple[np.ndarray, np.ndarray, int]:
    """生成同等 Δθ=40° 的爆发型与持续型膝角曲线，支持按慢放倍率拉伸时间轴。"""
    n = 80 * scale_frames
    to_f = 50 * scale_frames

    # 爆发型：长时间保蹲 120°，离台前极短窗内快速拉升至 160°
    exp = np.full(n, 120.0, dtype=np.float64)
    burst_len = max(4, 5 * scale_frames)
    s_e = to_f - burst_len
    exp[s_e : to_f + 1] = np.linspace(120.0, 160.0, burst_len + 1)
    exp[to_f + 1 :] = 160.0

    # 持续型：从起跳前 0.65s 开始匀速缓慢站起 120° -> 160°
    sus = np.full(n, 120.0, dtype=np.float64)
    ramp_len = 20 * scale_frames
    s_s = to_f - ramp_len
    sus[s_s : to_f + 1] = np.linspace(120.0, 160.0, ramp_len + 1)
    sus[to_f + 1 :] = 160.0

    return exp, sus, to_f


def test_explosive_vs_sustained_and_slowmo_contract() -> None:
    fps = 30.0
    ka_cfg = ta.default_takeoff_config()["knee_angle"]

    # (A) 1x 实时视频（已确认）
    exp_1x, sus_1x, to_1x = _make_explosive_and_sustained_curves(scale_frames=1)
    n1 = len(exp_1x)
    skel1, _ = _make_dummy_skel_frames(n1, fps=fps)
    tc1 = _make_time_contract(n1, fps=fps, slowmo_factor=1.0)
    ev1 = {"event_id": 1, "approach_start_frame": 5, "takeoff_frame": to_1x, "landing_frame": n1 - 5}

    res_exp = ta.analyze_event_knee_takeoff(
        ev1,
        ta.compute_knee_angle_series(_build_gem_3d_from_angles(exp_1x, exp_1x, np.ones(n1)), skel1["frames_data"], tc1, fps, ka_cfg),
        fps,
        ka_cfg,
    )
    res_sus = ta.analyze_event_knee_takeoff(
        ev1,
        ta.compute_knee_angle_series(_build_gem_3d_from_angles(sus_1x, sus_1x, np.ones(n1)), skel1["frames_data"], tc1, fps, ka_cfg),
        fps,
        ka_cfg,
    )
    assert res_exp["pop_grade"] == "full_pop" and res_exp["power_type"] == "explosive"
    assert res_sus["pop_grade"] == "full_pop" and res_sus["power_type"] == "sustained"
    assert res_exp["real_t_10_90_s"] < res_sus["real_t_10_90_s"]
    assert res_exp["real_peak_vel_deg_s"] > res_sus["real_peak_vel_deg_s"]

    # (B) 4x 慢放：未确认 slowmo_factor 时，严禁编造 real_* 字段，但波形分类保持不变！
    exp_4x, sus_4x, to_4x = _make_explosive_and_sustained_curves(scale_frames=4)
    n4 = len(exp_4x)
    skel4, _ = _make_dummy_skel_frames(n4, fps=fps)
    tc4_unconf = _make_time_contract(n4, fps=fps, slowmo_factor=None)
    # 慢放 4x 时 0.8s 物理搜索窗对应 3.2s 播放窗
    ka_cfg_4x = dict(ka_cfg, pre_search_sec=3.2)
    ev4 = {"event_id": 1, "approach_start_frame": 10, "takeoff_frame": to_4x, "landing_frame": n4 - 10}

    res_exp_unconf = ta.analyze_event_knee_takeoff(
        ev4,
        ta.compute_knee_angle_series(_build_gem_3d_from_angles(exp_4x, exp_4x, np.ones(n4)), skel4["frames_data"], tc4_unconf, fps, ka_cfg_4x),
        fps,
        ka_cfg_4x,
    )
    res_sus_unconf = ta.analyze_event_knee_takeoff(
        ev4,
        ta.compute_knee_angle_series(_build_gem_3d_from_angles(sus_4x, sus_4x, np.ones(n4)), skel4["frames_data"], tc4_unconf, fps, ka_cfg_4x),
        fps,
        ka_cfg_4x,
    )
    assert res_exp_unconf["real_duration_s"] is None
    assert res_exp_unconf["real_t_10_90_s"] is None
    assert res_exp_unconf["real_peak_vel_deg_s"] is None
    assert res_exp_unconf["power_time_basis"] == "shape_only_unconfirmed_slowmo"
    assert res_exp_unconf["power_type"] == "explosive"
    assert res_sus_unconf["power_type"] == "sustained"

    # (C) 4x 慢放已确认：real_t_10_90_s 与 real_peak_vel_deg_s 精确按 4 倍还原
    tc4_conf = _make_time_contract(n4, fps=fps, slowmo_factor=4.0)
    res_exp_conf = ta.analyze_event_knee_takeoff(
        ev4,
        ta.compute_knee_angle_series(_build_gem_3d_from_angles(exp_4x, exp_4x, np.ones(n4)), skel4["frames_data"], tc4_conf, fps, ka_cfg_4x),
        fps,
        ka_cfg_4x,
    )
    assert res_exp_conf["real_t_10_90_s"] == pytest.approx(res_exp_conf["playback_t_10_90_s"] / 4.0, rel=1e-2)
    assert res_exp_conf["real_peak_vel_deg_s"] == pytest.approx(res_exp_conf["playback_peak_vel_deg_s"] * 4.0, rel=1e-2)
    assert res_exp_conf["power_type"] == "explosive"


# ============================================================================
# 5. 髋中心垂足点（3D 重力倾斜 + 2D 回退）
# ============================================================================


def test_hip_ground_hip_center_and_drift_protection() -> None:
    n = 10
    skel_doc, tracking = _make_dummy_skel_frames(n)
    # 模拟真实场景：Hips(骶骨) 偏离左右髋关节中点，验证髋中心取 (LeftLeg+RightLeg)/2
    for f in skel_doc["frames_data"]:
        f["joints"]["Hips"] = [350.0, 225.0]
        f["joints"]["LeftLeg"] = [310.0, 240.0]
        f["joints"]["RightLeg"] = [330.0, 240.0]

    # (1) 默认稳健竖直模式（即使 GEM-X R_w2c 严重横滚漂移 36°，走线也绝不斜飞到半空）
    roll_drift = math.radians(36.0)
    R_drift = np.array(
        [[math.cos(roll_drift), -math.sin(roll_drift), 0.0], [math.sin(roll_drift), math.cos(roll_drift), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    ang = np.full(n, 160.0)
    gem_drift = _build_gem_3d_from_angles(ang, ang, np.ones(n), rot_mat=R_drift)
    wl_cfg = ta.default_takeoff_config()["walkline"]

    pts_default = ta.compute_hip_ground_points(gem_drift, skel_doc["frames_data"], tracking, wl_cfg)
    assert pts_default[5]["ground_source"] == "hip_vertical_snow"
    assert pts_default[5]["hip_2d"] == pytest.approx([320.0, 240.0], abs=1e-2)
    assert pts_default[5]["ground_2d"][0] == pytest.approx(320.0, abs=1e-2)
    assert pts_default[5]["ground_2d"][1] > 320.0

    # (2) 显式开启 prefer_3d_gravity=True 时：合理横滚(12°)生效，超限漂移(36°)自动回退防飞线
    wl_3d = dict(wl_cfg, prefer_3d_gravity=True, max_3d_gravity_roll_deg=18.0)
    pts_drift_guarded = ta.compute_hip_ground_points(gem_drift, skel_doc["frames_data"], tracking, wl_3d)
    assert pts_drift_guarded[5]["ground_source"] == "hip_vertical_snow"

    roll_ok = math.radians(12.0)
    R_ok = np.array(
        [[math.cos(roll_ok), -math.sin(roll_ok), 0.0], [math.sin(roll_ok), math.cos(roll_ok), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    gem_ok = _build_gem_3d_from_angles(ang, ang, np.ones(n), rot_mat=R_ok)
    pts_3d = ta.compute_hip_ground_points(gem_ok, skel_doc["frames_data"], tracking, wl_3d)
    assert pts_3d[5]["ground_source"] == "3d_gravity"
    assert abs(pts_3d[5]["ground_2d"][0] - pts_3d[5]["hip_2d"][0]) > 10.0


# ============================================================================
# 6. 移动镜头背景单应性补偿 & 纯白雪安全降级
# ============================================================================


def _make_textured_snow_canvas(w: int = 800, h: int = 600, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = np.full((h, w, 3), 232, dtype=np.uint8)
    # 模拟雪道围栏、树影、雪面起伏纹理
    for _ in range(180):
        cx = int(rng.integers(20, w - 20))
        cy = int(rng.integers(20, h - 20))
        rad = int(rng.integers(4, 14))
        col = int(rng.integers(40, 175))
        cv2.circle(canvas, (cx, cy), rad, (col, col + 5, col + 10), -1)
    for x in range(40, w, 90):
        cv2.line(canvas, (x, 20), (x + 15, h - 20), (140, 145, 155), 2)
    return canvas


def test_background_homography_panning_and_whiteout_degradation() -> None:
    big = _make_textured_snow_canvas(800, 600)
    W, H = 480, 360
    # 镜头向右下方平移 (+8, +3)，等价于画面中背景像素向 (-8, -3) 移动
    f0 = big[60 : 60 + H, 100 : 100 + W].copy()
    f1 = big[63 : 63 + H, 108 : 108 + W].copy()

    # 前景人物在画面内反向猛跑，验证屏蔽框后不被人物带偏
    prev_box = [180.0, 110.0, 260.0, 260.0]
    curr_box = [225.0, 105.0, 305.0, 255.0]
    cv2.rectangle(f0, (185, 115), (255, 255), (20, 40, 190), -1)
    cv2.rectangle(f1, (230, 110), (300, 250), (20, 40, 190), -1)

    h_cfg = ta.default_takeoff_config()["walkline"]["homography"]
    res = ta.estimate_pair_homography(
        cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY),
        prev_box,
        curr_box,
        h_cfg,
    )
    assert res["status"] == "ok"
    assert res["stab_conf"] >= 0.7

    # 雪面参考点 (120, 280) 经 H 映射后应落在 (112, 277)（误差 < 1.5px）
    warped = ta.warp_point_2d(res["H"], (120.0, 280.0))
    assert warped is not None
    assert warped[0] == pytest.approx(112.0, abs=1.5)
    assert warped[1] == pytest.approx(277.0, abs=1.5)

    # 纯白雪无纹理画面：安全降级为单位阵，不得爆炸或产生 NaN
    white = np.full((H, W), 252, dtype=np.uint8)
    deg = ta.estimate_pair_homography(white, white, prev_box, curr_box, h_cfg)
    assert deg["status"] == "duplicate"  # 完全相同的两帧识别为重复帧

    # 两帧存在亮度微变但完全无空间纹理的纯白雪画面：必须安全降级为 degraded
    white_a = np.full((H, W), 248, dtype=np.uint8)
    white_b = np.full((H, W), 252, dtype=np.uint8)
    deg2 = ta.estimate_pair_homography(white_a, white_b, prev_box, curr_box, h_cfg)
    assert deg2["status"] == "degraded"
    assert deg2["stab_conf"] == 0.0
    assert np.allclose(deg2["H"], np.eye(3))


def test_kalman_rts_bridges_degraded_camera_gap_and_smooths_walkline() -> None:
    n = 36
    kal_cfg = ta.default_takeoff_config()["walkline"]["kalman"]

    # 模拟真实场景：匀速平移 tx=+20, ty=+4，中间 6 帧白雪 degraded，另有 1 帧毛刺野点 +95
    raw_h = []
    for k in range(n):
        if k == 0:
            raw_h.append({"i": 0, "H": np.eye(3), "stab_conf": 1.0, "status": "ok"})
        elif 14 <= k <= 19:
            raw_h.append({"i": k, "H": np.eye(3), "stab_conf": 0.0, "status": "degraded"})
        elif k == 25:
            raw_h.append({"i": k, "H": np.array([[1, 0, 95.0], [0, 1, 4.0], [0, 0, 1.0]]), "stab_conf": 0.5, "status": "ok"})
        elif k == 28:
            raw_h.append({"i": k, "H": np.eye(3), "stab_conf": 1.0, "status": "duplicate"})
        else:
            raw_h.append({"i": k, "H": np.array([[1, 0, 20.0], [0, 1, 4.0], [0, 0, 1.0]]), "stab_conf": 0.9, "status": "ok"})

    sm_h = ta.kalman_rts_smooth_camera_motion(raw_h, kal_cfg)
    # 白雪缺测段被卡尔曼-RTS 桥接回接近 +20 px（不再归零断层）
    for k in range(14, 20):
        assert sm_h[k]["status"] == "kalman_bridged"
        assert 15.0 <= sm_h[k]["H"][0, 2] <= 25.0
    # 单帧 +95 野点被显著压制
    assert sm_h[25]["H"][0, 2] < 45.0
    # 重复帧严格保持单位阵
    assert sm_h[28]["status"] == "duplicate"
    assert np.allclose(sm_h[28]["H"], np.eye(3))

    # 2D 走线折线卡尔曼-RTS（端点严格锁定 + 显著降低随机抖动）与 y_snow 垂足不偏移校验
    rng = np.random.default_rng(123)
    homos_static = [{"i": k, "H": np.eye(3), "stab_conf": 1.0, "status": "static"} for k in range(n)]
    true_x = np.linspace(100.0, 450.0, n)
    true_y = 300.0 + 30.0 * np.sin(np.linspace(0.0, math.pi, n))
    noisy_x = true_x + rng.normal(0.0, 8.0, size=n)
    noisy_y = true_y + rng.normal(0.0, 8.0, size=n)

    # (a) 雪面垂足 y_snow 滤波必须保证 ground_2d.x 严格等于 hip_2d.x（绝不拉斜垂线）
    hg = [
        {"i": k, "hip_2d": [float(true_x[k]), float(true_y[k] - 100.0)], "ground_2d": [float(true_x[k]), float(noisy_y[k])], "ground_source": "hip_vertical_snow", "plumb_px": 100.0}
        for k in range(n)
    ]
    ev = [{"event_id": 1, "approach_start_frame": 0, "takeoff_frame": n - 1}]
    sm_hg = ta.kalman_rts_smooth_walkline_events(hg, homos_static, ev, fps=30.0, cfg=kal_cfg)
    assert all(sm_hg[k]["ground_2d"][0] == pytest.approx(true_x[k], abs=1e-2) for k in range(n))
    raw_y_err = float(np.mean(np.abs(noisy_y - true_y)))
    sm_y_err = float(np.mean(np.abs(np.array([h["ground_2d"][1] for h in sm_hg]) - true_y)))
    assert sm_y_err < raw_y_err * 0.75

    # (b) 2D 渲染折线卡尔曼-RTS：端点锁定且内部抖动大幅下降
    raw_pts = [(float(noisy_x[k]), float(noisy_y[k])) for k in range(n)]
    raw_pts[0] = (float(true_x[0]), float(true_y[0]))
    raw_pts[-1] = (float(true_x[-1]), float(true_y[-1]))
    sm_pts = ta.kalman_rts_smooth_polyline_2d(raw_pts, process_std=3.0, meas_std=8.0)
    assert sm_pts[0] == raw_pts[0] and sm_pts[-1] == raw_pts[-1]
    raw_err = float(np.mean(np.hypot(noisy_x - true_x, noisy_y - true_y)))
    sm_err = float(np.mean([math.hypot(sm_pts[k][0] - true_x[k], sm_pts[k][1] - true_y[k]) for k in range(n)]))
    assert sm_err < raw_err * 0.65


def test_two_layer_support_surface_prefers_prop_over_sky_parallax() -> None:
    """模拟道具滑行视差：远景建筑慢速上飘 (+3, -10)，脚底道具快速水平向右 (+22, 0)。"""
    W, H = 480, 400
    bg_tex = _make_textured_snow_canvas(600, 500, seed=11)
    prop_tex = _make_textured_snow_canvas(600, 500, seed=99)

    # 帧 0 与帧 1：上半区远景 (+3, -10) 向上飘，脚底 y>=260 道具层 (+22, 0) 水平向右
    f0 = np.zeros((H, W, 3), dtype=np.uint8)
    f1 = np.zeros((H, W, 3), dtype=np.uint8)
    f0[:260, :] = bg_tex[50:310, 60 : 60 + W]
    f1[:260, :] = bg_tex[60:320, 57 : 57 + W]  # 图像内容移动 (+3, -10)
    f0[260:, :] = prop_tex[100:240, 80 : 80 + W]
    f1[260:, :] = prop_tex[100:240, 58 : 58 + W]  # 图像内容移动 (+22, 0)

    box = [190.0, 120.0, 270.0, 270.0]
    h_cfg = ta.default_takeoff_config()["walkline"]["homography"]
    res = ta.estimate_pair_homography(
        cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY),
        box,
        box,
        h_cfg,
        feet_y=265.0,
        expected_surface_dir=(1.0, 0.0),  # 运动员从右向左滑 → 支撑面向右流 (+1, 0)
    )
    assert res["status"] == "ok"
    assert res["H"][0, 2] == pytest.approx(22.0, abs=2.0)
    assert res["H"][1, 2] == pytest.approx(0.0, abs=2.0)


def test_parallax_contradicting_full_fallback_rejected_for_kalman_bridge() -> None:
    """脚底带白雪无纹理且远景酒店反方向摇摄时，拒绝远景冒充雪面并安全降级由卡尔曼桥接。"""
    W, H = 480, 400
    bg_tex = _make_textured_snow_canvas(600, 500, seed=29)

    f0 = np.full((H, W, 3), 240, dtype=np.uint8)
    f1 = np.full((H, W, 3), 240, dtype=np.uint8)
    # 仅上半区有锐利远景纹理，且向左反向移动 (-18, +2)；脚底带 y>=240 全白雪无特征
    f0[:210, :] = bg_tex[50:260, 80 : 80 + W]
    f1[:210, :] = bg_tex[48:258, 98 : 98 + W]

    box = [190.0, 120.0, 270.0, 270.0]
    h_cfg = ta.default_takeoff_config()["walkline"]["homography"]
    res = ta.estimate_pair_homography(
        cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY),
        cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY),
        box,
        box,
        h_cfg,
        feet_y=265.0,
        expected_surface_dir=(1.0, 0.0),
        expected_surface_speed=45.0,
    )
    assert res["status"] == "degraded"


def test_strong_contact_suppresses_ground_roller_kinematics_false_positive() -> None:
    """雪坡起伏/弧管顶导致垂向运动学波动但 GEM-X 足部强触地（>=0.55）时，不得误报离台。"""
    n = 150
    fps = 30.0
    hip_y = np.full(n, 300.0, dtype=np.float64)
    contact = np.full(n, 0.90, dtype=np.float32)

    # 帧 35..52：仅雪坡/弧管起伏（hip_y 抬升但 contact 始终 0.85 牢牢触地）
    for k in range(35, 53):
        u = (k - 35) / 17.0
        hip_y[k] = 300.0 - 55.0 * 4.0 * u * (1.0 - u)
    contact[35:53] = 0.85

    # 帧 95..115：真实起跳（hip_y 抛物弧 + contact 跌落至 0.05）
    for k in range(95, 116):
        u = (k - 95) / 20.0
        hip_y[k] = 300.0 - 80.0 * 4.0 * u * (1.0 - u)
    contact[95:115] = 0.05

    skel_doc, tracking = _make_dummy_skel_frames(n, fps=fps, hip_y_seq=hip_y)
    angles = np.full(n, 145.0, dtype=np.float64)
    gem_3d = _build_gem_3d_from_angles(angles, angles, contact)
    homos = [{"i": k, "H": np.eye(3), "stab_conf": 1.0, "status": "static"} for k in range(n)]
    cfg = ta.default_takeoff_config()["event_detect"]

    events = ta.detect_takeoff_events(
        gem_3d=gem_3d,
        skel_frames=skel_doc["frames_data"],
        tracking=tracking,
        homographies=homos,
        time_contract=_make_time_contract(n, fps, slowmo_factor=1.0),
        fps=fps,
        cfg=cfg,
    )
    assert len(events) == 1
    assert abs(events[0]["takeoff_frame"] - 95) <= 2


def test_kalman_rts_respects_scene_cut_and_long_gap_cap() -> None:
    """硬切镜头分段独立滤波，且超长缺测段不得恒速外推飞线。"""
    kal_cfg = dict(ta.default_takeoff_config()["walkline"]["kalman"])
    kal_cfg["max_bridge_gap_frames"] = 10
    n = 55
    raw_h = []
    for k in range(n):
        if k == 0:
            raw_h.append({"i": 0, "H": np.eye(3), "stab_conf": 1.0, "status": "ok"})
        elif k == 25:
            raw_h.append({"i": k, "H": np.eye(3), "stab_conf": 0.0, "status": "scene_cut"})
        elif 26 <= k <= 45:
            # 长达 20 帧的无支撑缺测段（> max_bridge_gap_frames=10）
            raw_h.append({"i": k, "H": np.eye(3), "stab_conf": 0.0, "status": "degraded"})
        elif k < 25:
            # 镜头 1 强烈加速平移
            tx = 10.0 + 3.0 * k
            raw_h.append({"i": k, "H": np.array([[1, 0, tx], [0, 1, -1.0 * k], [0, 0, 1.0]]), "stab_conf": 0.9, "status": "ok"})
        else:
            raw_h.append({"i": k, "H": np.array([[1, 0, 2.0], [0, 1, 0.0], [0, 0, 1.0]]), "stab_conf": 0.9, "status": "ok"})

    sm_h = ta.kalman_rts_smooth_camera_motion(raw_h, kal_cfg)
    assert sm_h[25]["status"] == "scene_cut"
    assert np.allclose(sm_h[25]["H"], np.eye(3))
    # 镜头 2 的 20 帧超长缺测段必须安全保持 degraded 单位阵，绝不继承镜头 1 的 +80 px 外推飞线
    for k in range(26, 46):
        assert sm_h[k]["status"] == "degraded"
        assert np.allclose(sm_h[k]["H"], np.eye(3))


def test_event_detect_merges_midair_flicker_and_blocks_airborne_overlap() -> None:
    """空中短暂触地抖动（施密特滞回 + <=6 帧误触）与空中二次运动学尖峰不得将同一大跳切碎。"""
    n = 130
    fps = 30.0
    hip_y = np.full(n, 300.0, dtype=np.float64)
    contact = np.full(n, 0.90, dtype=np.float32)

    # 帧 40..80 为一次大跳后空翻，但在空中第 56..60 帧存在 5 帧误触地抖动，且第 62 帧有二次垂向尖峰
    for k in range(40, 81):
        u = (k - 40) / 40.0
        hip_y[k] = 300.0 - 110.0 * 4.0 * u * (1.0 - u)
    hip_y[55:68] -= 25.0 * np.sin(np.linspace(0.0, math.pi, 13))
    contact[40:80] = 0.04
    contact[56:60] = 0.72  # 4 帧短暂空中误触地

    skel_doc, tracking = _make_dummy_skel_frames(n, fps=fps, hip_y_seq=hip_y)
    angles = np.full(n, 145.0, dtype=np.float64)
    gem_3d = _build_gem_3d_from_angles(angles, angles, contact)
    homos = [{"i": k, "H": np.eye(3), "stab_conf": 1.0, "status": "static"} for k in range(n)]
    cfg = ta.default_takeoff_config()["event_detect"]

    events = ta.detect_takeoff_events(
        gem_3d=gem_3d,
        skel_frames=skel_doc["frames_data"],
        tracking=tracking,
        homographies=homos,
        time_contract=_make_time_contract(n, fps, slowmo_factor=1.0),
        fps=fps,
        cfg=cfg,
    )
    assert len(events) == 1
    assert abs(events[0]["takeoff_frame"] - 40) <= 2
    assert abs(events[0]["landing_frame"] - 80) <= 2


# ============================================================================
# 7. 端到端 M7 阶段 + M8 视频叠加集成测试（含 --no-analysis 向后兼容）
# ============================================================================


def test_end_to_end_m7_and_m8_overlay(tmp_path: Path) -> None:
    run_dir = tmp_path / "demo_run"
    vid = "park_line"
    n = 75
    fps = 30.0
    W, H = 640, 360

    (run_dir / "clips").mkdir(parents=True)
    (run_dir / "tracking").mkdir(parents=True)
    (run_dir / "skeleton").mkdir(parents=True)
    (run_dir / "gem" / vid).mkdir(parents=True)
    (run_dir / "frames").mkdir(parents=True)

    # 1. 生成带背景摇摄的合成视频
    big = _make_textured_snow_canvas(1100, 600, seed=7)
    hip_x = np.linspace(220.0, 400.0, n)
    hip_y = np.full(n, 210.0)
    contact = np.full(n, 0.90, dtype=np.float32)
    # TO=42, LD=60
    for k in range(42, 61):
        u = (k - 42) / 18.0
        hip_y[k] = 210.0 - 70.0 * 4.0 * u * (1.0 - u)
    contact[42:60] = 0.08

    clip_path = run_dir / "clips" / f"{vid}.mp4"
    vw = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for k in range(n):
        ox = 40 + int(k * 3)
        oy = 80
        frame = big[oy : oy + H, ox : ox + W].copy()
        cx, cy = int(hip_x[k]), int(hip_y[k])
        cv2.circle(frame, (cx, cy), 18, (30, 60, 200), -1)
        vw.write(frame)
    vw.release()

    # 2. 写入 index / tracking / skeleton / gem / frames
    skel_doc, tracking = _make_dummy_skel_frames(n, fps=fps, hip_y_seq=hip_y, hip_x_seq=hip_x, box_h=140.0)
    skel_doc["video"] = vid

    ang = np.full(n, 122.0, dtype=np.float64)
    ang[35:43] = np.linspace(122.0, 162.0, 8)
    ang[43:] = 160.0
    gem_3d = _build_gem_3d_from_angles(ang, ang, contact)

    (run_dir / "index.json").write_text(
        json.dumps({vid: {"video": vid, "frames": n, "fps": fps, "output_size": [W, H], "static_cam": False}}),
        encoding="utf-8",
    )
    (run_dir / "tracking" / f"{vid}.json").write_text(json.dumps(tracking), encoding="utf-8")
    (run_dir / "skeleton" / f"{vid}.json").write_text(json.dumps(skel_doc), encoding="utf-8")
    (run_dir / "frames" / f"{vid}.json").write_text(
        json.dumps(_make_time_contract(n, fps=fps, slowmo_factor=1.0)),
        encoding="utf-8",
    )
    np.savez_compressed(
        run_dir / "gem" / vid / "seg0.npz",
        j3d_cam=gem_3d["j3d_cam"],
        j3d_world=gem_3d["j3d_world"],
        R_w2c=gem_3d["R_w2c"],
        K=gem_3d["K"],
        contact=np.repeat(gem_3d["foot_contact"][:, None], 4, axis=1),
        frame_offset=np.array(0, dtype=np.int32),
        camera_trusted=np.array(True),
    )

    # 3. 跑 M7
    stats = m7_takeoff.run_takeoff_stage(pkg=run_dir, out=run_dir)
    assert vid in stats
    assert stats[vid]["n_events"] == 1
    assert stats[vid]["events"][0]["pop_grade"] == "full_pop"

    ana_json = run_dir / "analysis" / f"{vid}.json"
    chart_png = run_dir / "analysis" / f"{vid}_event1_curve.png"
    assert ana_json.is_file()
    assert chart_png.is_file()
    img_chart = cv2.imdecode(np.frombuffer(chart_png.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img_chart is not None and img_chart.shape == (820, 1400, 3)

    # 验证纯 OpenCV ASCII 模式同样能正常渲染，且走线点数有效
    ascii_png = tmp_path / "ascii_curve.png"
    doc = json.loads(ana_json.read_text(encoding="utf-8"))
    assert doc["events"][0]["walkline"]["n_points"] >= 10
    tv.render_takeoff_chart_png(doc, 0, ascii_png, text_renderer=tv.TextRenderer(force_ascii=True))
    assert ascii_png.is_file()

    # 4. 跑 M8（开启分析叠加 vs --no-analysis）
    r_on = subprocess.run(
        [sys.executable, "-m", "airtime.pipeline.m8_overlay", "--pkg", str(run_dir), "--out", str(run_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_on.returncode == 0, r_on.stderr
    ov_on = run_dir / "render" / vid / "overlay.mp4"
    assert ov_on.is_file() and ov_on.stat().st_size > 1000
    rstats_on = json.loads((run_dir / "render_stats.json").read_text(encoding="utf-8"))
    assert rstats_on[vid]["analysis_overlay"] is True

    # 读取叠加后第 40 帧（处于进台段，应含走线 + 画中画）
    cap = cv2.VideoCapture(str(ov_on))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 40)
    ok_on, frame_on = cap.read()
    cap.release()
    assert ok_on and frame_on is not None

    # 关闭分析叠加重跑对比
    r_off = subprocess.run(
        [
            sys.executable,
            "-m",
            "airtime.pipeline.m8_overlay",
            "--pkg",
            str(run_dir),
            "--out",
            str(run_dir),
            "--no-analysis",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_off.returncode == 0, r_off.stderr
    rstats_off = json.loads((run_dir / "render_stats.json").read_text(encoding="utf-8"))
    assert rstats_off[vid]["analysis_overlay"] is False

    cap = cv2.VideoCapture(str(ov_on))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 40)
    ok_off, frame_off = cap.read()
    cap.release()
    assert ok_off and frame_off is not None
    # 开启与关闭分析叠加的画面必须存在显著像素差异（走线 + 垂线 + 画中画卡片）
    assert float(np.mean(np.abs(frame_on.astype(np.float32) - frame_off.astype(np.float32)))) > 1.5
