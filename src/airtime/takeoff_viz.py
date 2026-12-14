"""Airtime M7/M8 滑雪走线与起跳曲线可视化渲染库。

纯 NumPy + OpenCV 渲染（不依赖 matplotlib），具备以下特性：
1. 可选 Pillow + 系统/环境变量中文字体渲染，无中文字体时自动优雅降级为规范英文标签，
   永不出现 OpenCV 问号乱码；
2. 独立高清双子图 PNG（上：左/右/综合膝关节内角 θ(t)，下：角速度 dθ/dt 爆发面积图）；
3. 多事件整片时间轴概览图 PNG；
4. 供 M8 视频叠加调用的雪面走线状态机（WalklineTracker）、当前帧髋→地面虚线垂线，
   以及右下角同步播放头画中画曲线与分级徽章卡片。
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import cfg as CFG
from .takeoff_analysis import kalman_rts_smooth_polyline_2d, warp_point_2d

# 默认备选 CJK 字体搜索表（跨 Windows / macOS / Linux）
_CJK_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\Deng.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
)


def hex_to_bgr(hex_str: str, fallback: tuple[int, int, int] = (255, 255, 255)) -> tuple[int, int, int]:
    """将 #RRGGBB 转换为 OpenCV BGR 元组。"""
    s = (hex_str or "").strip().lstrip("#")
    if len(s) != 6:
        return fallback
    try:
        r = int(s[0:2], 16)
        g = int(s[2:4], 16)
        b = int(s[4:6], 16)
        return (b, g, r)
    except ValueError:
        return fallback


def load_style_config() -> dict[str, Any]:
    """加载 configs/style.json 视觉规范，异常时返回安全默认。"""
    try:
        return CFG.load_config("style.json")
    except Exception:
        return {}


def _takeoff_palette(style_cfg: dict[str, Any] | None) -> dict[str, tuple[int, int, int]]:
    st = style_cfg or {}
    tk = st.get("takeoff", {})
    ch = st.get("chart", {})
    sc = st.get("scene3d", {})
    return {
        "bg": hex_to_bgr(sc.get("background", "#0B0C0E"), (14, 12, 11)),
        "card": (29, 23, 20),
        "grid": hex_to_bgr(ch.get("grid", "#23272E"), (46, 39, 35)),
        "text": (245, 247, 250),
        "sub": (178, 170, 162),
        "mark": hex_to_bgr(ch.get("mark", "#FF3B30"), (48, 59, 255)),
        "walkline": hex_to_bgr(tk.get("walkline", "#30D158"), (88, 209, 48)),
        "walkline_lip": hex_to_bgr(tk.get("walkline_lip", "#FF9F0A"), (10, 159, 255)),
        "plumb_line": hex_to_bgr(tk.get("plumb_line", "#FFD60A"), (10, 214, 255)),
        "knee_left": hex_to_bgr(tk.get("knee_left", "#0A84FF"), (255, 132, 10)),
        "knee_right": hex_to_bgr(tk.get("knee_right", "#FF9F0A"), (10, 159, 255)),
        "knee_mean": hex_to_bgr(tk.get("knee_mean", "#FFFFFF"), (255, 255, 255)),
        "velocity_fill": hex_to_bgr(tk.get("velocity_fill", "#0A84FF"), (255, 132, 10)),
        "grade_full": hex_to_bgr(tk.get("grade_full", "#30D158"), (88, 209, 48)),
        "grade_partial": hex_to_bgr(tk.get("grade_partial", "#FFD60A"), (10, 214, 255)),
        "grade_none": hex_to_bgr(tk.get("grade_none", "#FF453A"), (58, 69, 255)),
        "grade_absorb": hex_to_bgr(tk.get("grade_absorb", "#BF5AF2"), (242, 90, 191)),
    }


def _grade_color(pop_grade: str, pal: dict[str, tuple[int, int, int]]) -> tuple[int, int, int]:
    return {
        "full_pop": pal["grade_full"],
        "partial_pop": pal["grade_partial"],
        "no_pop": pal["grade_none"],
        "absorb": pal["grade_absorb"],
    }.get(pop_grade, pal["sub"])


# ============================================================================
# 可选 Pillow 中文字体渲染引擎（带位图缓存 + 纯 OpenCV 英文兜底）
# ============================================================================


def _discover_cjk_font() -> str | None:
    env_font = os.environ.get("AIRTIME_FONT", "").strip()
    if env_font and Path(env_font).is_file():
        return env_font
    for cand in _CJK_FONT_CANDIDATES:
        if Path(cand).is_file():
            return cand
    return None


class TextRenderer:
    """轻量文字绘制器：有 Pillow + CJK 字体时画高清中文，否则自动降级 OpenCV 英文。"""

    def __init__(self, force_ascii: bool = False) -> None:
        self._pil_ok = False
        self._font_path: str | None = None
        self._pil_image: Any = None
        self._pil_draw: Any = None
        self._pil_font: Any = None

        if not force_ascii:
            font_p = _discover_cjk_font()
            if font_p is not None:
                try:
                    from PIL import Image, ImageDraw, ImageFont

                    # 验证字体确实可加载
                    ImageFont.truetype(font_p, 16)
                    self._pil_image = Image
                    self._pil_draw = ImageDraw
                    self._pil_font = ImageFont
                    self._font_path = font_p
                    self._pil_ok = True
                except Exception:
                    self._pil_ok = False

        self._render_glyph = lru_cache(maxsize=256)(self._render_pil_patch)

    @property
    def has_cjk(self) -> bool:
        return self._pil_ok

    def pick(self, zh: str, en: str) -> str:
        return zh if self._pil_ok else en

    def _render_pil_patch(
        self,
        text: str,
        size: int,
        bgr: tuple[int, int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        font = self._pil_font.truetype(self._font_path, max(10, int(size)))
        dummy = self._pil_image.new("RGBA", (1, 1), (0, 0, 0, 0))
        dd = self._pil_draw.Draw(dummy)
        l_box, t_box, r_box, b_box = dd.textbbox((0, 0), text, font=font)
        w = max(1, int(r_box - l_box) + 4)
        h = max(1, int(b_box - t_box) + 4)

        patch = self._pil_image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = self._pil_draw.Draw(patch)
        rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]), 255)
        draw.text((2 - l_box, 2 - t_box), text, font=font, fill=rgb)
        arr = np.asarray(patch, dtype=np.uint8)
        bgr_patch = arr[:, :, [2, 1, 0]].astype(np.float32)
        alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
        return bgr_patch, alpha

    def measure(self, text: str, size: int = 16) -> tuple[int, int]:
        if self._pil_ok:
            bgr_patch, _ = self._render_glyph(text, int(size), (255, 255, 255))
            return int(bgr_patch.shape[1]), int(bgr_patch.shape[0])
        scale = max(0.35, float(size) / 30.0)
        thickness = max(1, int(round(scale * 2.0)))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        return int(tw), int(th + 4)

    def draw(
        self,
        img: np.ndarray,
        text: str,
        x: int,
        y: int,
        *,
        size: int = 16,
        color: tuple[int, int, int] = (255, 255, 255),
        shadow: bool = False,
    ) -> tuple[int, int]:
        """在 (x, y) 左上角锚点绘制文字，返回 (width, height)。"""
        if not text:
            return (0, 0)
        H, W = img.shape[:2]
        if self._pil_ok:
            if shadow:
                self._blit_pil(img, text, x + 1, y + 1, size, (0, 0, 0))
            return self._blit_pil(img, text, x, y, size, color)

        scale = max(0.35, float(size) / 30.0)
        thickness = max(1, int(round(scale * 1.9)))
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        org = (int(x), int(y + th))
        if org[0] < W and org[1] >= 0:
            if shadow:
                cv2.putText(
                    img,
                    text,
                    org,
                    cv2.FONT_HERSHEY_SIMPLEX,
                    scale,
                    (0, 0, 0),
                    thickness + 2,
                    cv2.LINE_AA,
                )
            cv2.putText(
                img,
                text,
                org,
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
                cv2.LINE_AA,
            )
        return int(tw), int(th + 4)

    def _blit_pil(
        self,
        img: np.ndarray,
        text: str,
        x: int,
        y: int,
        size: int,
        color: tuple[int, int, int],
    ) -> tuple[int, int]:
        H, W = img.shape[:2]
        bgr_patch, alpha = self._render_glyph(text, int(size), color)
        ph, pw = bgr_patch.shape[:2]

        x0 = max(0, int(x))
        y0 = max(0, int(y))
        x1 = min(W, int(x) + pw)
        y1 = min(H, int(y) + ph)
        if x1 <= x0 or y1 <= y0:
            return pw, ph

        sx0 = x0 - int(x)
        sy0 = y0 - int(y)
        sx1 = sx0 + (x1 - x0)
        sy1 = sy0 + (y1 - y0)

        roi = img[y0:y1, x0:x1].astype(np.float32)
        a = alpha[sy0:sy1, sx0:sx1]
        p = bgr_patch[sy0:sy1, sx0:sx1]
        blended = p * a + roi * (1.0 - a)
        img[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
        return pw, ph


# ============================================================================
# 基础绘图图元（虚线 / 圆角徽章 / 折线）
# ============================================================================


def _draw_rounded_rect(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    radius: int,
    color: tuple[int, int, int],
    *,
    alpha: float = 1.0,
    border_color: tuple[int, int, int] | None = None,
    border_thickness: int = 1,
) -> None:
    H, W = img.shape[:2]
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(W - 1, int(x1)), min(H - 1, int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    r = max(1, min(int(radius), (x1 - x0) // 2, (y1 - y0) // 2))

    roi = img[y0 : y1 + 1, x0 : x1 + 1]
    overlay = roi.copy()
    w, h = x1 - x0, y1 - y0
    cv2.rectangle(overlay, (r, 0), (w - r, h), color, -1)
    cv2.rectangle(overlay, (0, r), (w, h - r), color, -1)
    for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)):
        cv2.circle(overlay, (cx, cy), r, color, -1, cv2.LINE_AA)

    if alpha < 0.999:
        cv2.addWeighted(overlay, float(alpha), roi, 1.0 - float(alpha), 0.0, roi)
    else:
        roi[:] = overlay

    if border_color is not None and border_thickness > 0:
        cv2.line(roi, (r, 0), (w - r, 0), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(roi, (r, h), (w - r, h), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(roi, (0, r), (0, h - r), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(roi, (w, r), (w, h - r), border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(roi, (r, r), (r, r), 180, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(roi, (w - r, r), (r, r), 270, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(roi, (w - r, h - r), (r, r), 0, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(roi, (r, h - r), (r, r), 90, 0, 90, border_color, border_thickness, cv2.LINE_AA)


def _draw_dashed_line(
    img: np.ndarray,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_px: float = 8.0,
    gap_px: float = 5.0,
) -> None:
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    step = max(2.0, dash_px + gap_px)
    while pos < dist:
        end = min(dist, pos + dash_px)
        a = (int(round(p1[0] + ux * pos)), int(round(p1[1] + uy * pos)))
        b = (int(round(p1[0] + ux * end)), int(round(p1[1] + uy * end)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        pos += step


def _draw_polyline_series(
    img: np.ndarray,
    xs: list[int],
    ys: list[int | None],
    color: tuple[int, int, int],
    thickness: int = 2,
    dashed: bool = False,
) -> None:
    prev: tuple[int, int] | None = None
    for x, y in zip(xs, ys):
        if y is None:
            prev = None
            continue
        cur = (int(x), int(y))
        if prev is not None:
            if dashed:
                _draw_dashed_line(img, prev, cur, color, thickness, dash_px=7.0, gap_px=5.0)
            else:
                cv2.line(img, prev, cur, color, thickness, cv2.LINE_AA)
        prev = cur


def _draw_pill(
    img: np.ndarray,
    tr: TextRenderer,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    *,
    size: int = 16,
    pad_x: int = 12,
    pad_y: int = 6,
) -> tuple[int, int]:
    tw, th = tr.measure(text, size=size)
    w = tw + pad_x * 2
    h = th + pad_y * 2
    _draw_rounded_rect(img, x, y, x + w, y + h, radius=h // 2, color=bg_color, alpha=0.22, border_color=bg_color, border_thickness=1)
    tr.draw(img, text, x + pad_x, y + pad_y, size=size, color=bg_color)
    return w, h


def _save_png(path: Path, img: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {path}")
    path.write_bytes(buf.tobytes())
    return path


# ============================================================================
# 1. 独立高清起跳双曲线分析图 PNG
# ============================================================================


def render_takeoff_chart_png(
    analysis_doc: dict[str, Any],
    event_idx: int,
    out_path: Path,
    style_cfg: dict[str, Any] | None = None,
    text_renderer: TextRenderer | None = None,
) -> Path:
    """绘制单个起跳事件的高清双子图 PNG（膝关节内角 θ(t) + 角速度 dθ/dt）。"""
    events = analysis_doc.get("events") or []
    if event_idx < 0 or event_idx >= len(events):
        raise IndexError(f"无效事件索引 {event_idx}（总数 {len(events)}）")

    ev = events[event_idx]
    kt = ev.get("knee_takeoff") or {}
    frames = analysis_doc.get("frames_data") or []
    n_total = len(frames)
    fps = float(analysis_doc.get("fps") or 30.0)
    tc = analysis_doc.get("time_contract") or {}
    real_confirmed = bool(tc.get("real_time_confirmed", False))
    slowmo = tc.get("slowmo_factor")

    r_cfg = (analysis_doc.get("config") or {}).get("render", {})
    W = int(r_cfg.get("chart_width_px", 1400))
    H = int(r_cfg.get("chart_height_px", 820))
    pal = _takeoff_palette(style_cfg if style_cfg is not None else load_style_config())
    tr = text_renderer if text_renderer is not None else TextRenderer()

    canvas = np.full((H, W, 3), pal["bg"], dtype=np.uint8)

    # 窗口范围：从进台起点（至少 TO 前 1.0s）到落地后/TO 后 0.35s
    to_f = int(ev["takeoff_frame"])
    app_f = int(ev["approach_start_frame"])
    ld_f = ev.get("landing_frame")
    w_s = max(0, min(app_f, to_f - int(round(fps * 1.0))))
    w_e = min(n_total - 1, max(to_f + int(round(fps * 0.35)), int(ld_f) if ld_f is not None else to_f + 10))
    if w_e <= w_s:
        w_s, w_e = 0, max(0, n_total - 1)

    sub = frames[w_s : w_e + 1]
    t_vals = [
        float(f["real_t"]) if (real_confirmed and f.get("real_t") is not None) else float(f["t"])
        for f in sub
    ]
    t_min = t_vals[0] if t_vals else 0.0
    t_max = t_vals[-1] if t_vals else 1.0
    if t_max - t_min < 1e-6:
        t_max = t_min + 1.0

    # ---- 顶部标题卡片 ----
    _draw_rounded_rect(canvas, 24, 18, W - 24, 122, radius=14, color=pal["card"], border_color=pal["grid"])

    vid = analysis_doc.get("video", "video")
    ev_id = ev.get("event_id", event_idx + 1)
    title = tr.pick(
        f"{vid}  ·  第 {ev_id} 次起跳分析（TO F{to_f}）",
        f"{vid}  |  Takeoff Event #{ev_id} (TO F{to_f})",
    )
    tr.draw(canvas, title, 42, 30, size=22, color=pal["text"])

    # 右上角徽章（充分度 + 发力类型）
    pop_grade = str(kt.get("pop_grade", "unknown"))
    power_type = str(kt.get("power_type", "none"))
    g_label = tr.pick(kt.get("pop_grade_zh", pop_grade), kt.get("pop_grade_en", pop_grade.upper()))
    p_label = tr.pick(kt.get("power_type_zh", power_type), kt.get("power_type_en", power_type.upper()))
    g_col = _grade_color(pop_grade, pal)
    p_col = pal["knee_left"] if power_type == "explosive" else (pal["walkline_lip"] if power_type == "sustained" else pal["sub"])

    pw_p, _ = tr.measure(p_label, size=16)
    pw_g, _ = tr.measure(g_label, size=16)
    badge_x2 = W - 42 - (pw_p + 24)
    badge_x1 = badge_x2 - 12 - (pw_g + 24)
    _draw_pill(canvas, tr, g_label, badge_x1, 28, g_col, size=16)
    _draw_pill(canvas, tr, p_label, badge_x2, 28, p_col, size=16)

    # 第二行关键数值条
    delta_deg = kt.get("delta_angle_deg")
    min_deg = kt.get("min_angle_deg")
    max_deg = kt.get("max_angle_deg")
    t1090 = kt.get("real_t_10_90_s") if real_confirmed else kt.get("playback_t_10_90_s")
    pvel = kt.get("real_peak_vel_deg_s") if real_confirmed else kt.get("playback_peak_vel_deg_s")
    burst = kt.get("burstiness_ratio")
    time_tag = (
        tr.pick(f"真实物理时间({slowmo:g}x)", f"Real Time ({slowmo:g}x)")
        if (real_confirmed and slowmo)
        else tr.pick("播放时间[慢放未确认]", "Playback Time [Slowmo Unconfirmed]")
    )
    src_tag = "3D (GEM-X)" if kt.get("angle_source") == "3d" else "2D Fallback"
    sync_tag = str(kt.get("leg_sync_mode", "bilateral"))

    delta_s = f"+{delta_deg:.1f}° ({min_deg:.0f}°->{max_deg:.0f}°)" if delta_deg is not None else "N/A"
    t1090_s = f"{t1090:.3f}s" if t1090 is not None else "N/A"
    pvel_s = f"{pvel:.0f} deg/s" if pvel is not None else "N/A"
    burst_s = f"{burst:.2f}x" if burst is not None else "N/A"

    metrics_line = tr.pick(
        f"角度变化 Δθ: {delta_s}   |   有效蹬伸 t10-90: {t1090_s}   |   峰值角速度: {pvel_s}   |   爆发峰均比: {burst_s}   |   {src_tag} · {sync_tag} · {time_tag}",
        f"dTheta: {delta_s}  |  t10-90: {t1090_s}  |  Peak Vel: {pvel_s}  |  Burst: {burst_s}  |  {src_tag} | {sync_tag} | {time_tag}",
    )
    tr.draw(canvas, metrics_line, 42, 82, size=14, color=pal["sub"])

    # ---- 子图公共坐标映射 ----
    plot_l, plot_r = 96, W - 44
    top_t, top_b = 148, 456
    bot_t, bot_b = 500, 748

    def tx(tv: float) -> int:
        return int(round(plot_l + (tv - t_min) / (t_max - t_min) * (plot_r - plot_l)))

    xs = [tx(tv) for tv in t_vals]

    # 关键帧在窗口内的时间位置
    def frame_x(fidx: int | None) -> int | None:
        if fidx is None or fidx < w_s or fidx > w_e:
            return None
        return xs[fidx - w_s]

    x_to = frame_x(to_f)
    x_crouch = frame_x(kt.get("crouch_frame"))
    x_peak = frame_x(kt.get("peak_frame"))

    # ==================== 上子图：膝关节内角 θ(t) ====================
    _draw_rounded_rect(canvas, 24, top_t - 12, W - 24, top_b + 14, radius=12, color=pal["card"], border_color=pal["grid"])
    tr.draw(canvas, tr.pick("大腿-小腿夹角（膝内角，伸直=180°）", "Knee Interior Angle (Straight = 180 deg)"), plot_l, top_t - 6, size=15, color=pal["text"])

    y_min_a, y_max_a = 50.0, 190.0

    def ty_ang(deg: float | None) -> int | None:
        if deg is None or not math.isfinite(deg):
            return None
        clamped = max(y_min_a, min(y_max_a, float(deg)))
        return int(round(top_b - (clamped - y_min_a) / (y_max_a - y_min_a) * (top_b - (top_t + 22))))

    # 蹬伸区间阴影
    if x_crouch is not None and x_peak is not None and x_peak > x_crouch:
        band = canvas[top_t + 22 : top_b, x_crouch : x_peak + 1]
        tint = np.full_like(band, g_col)
        cv2.addWeighted(tint, 0.14, band, 0.86, 0.0, band)

    # 水平网格与刻度
    for deg_tick in (60, 90, 120, 150, 180):
        yy = ty_ang(float(deg_tick))
        if yy is not None:
            cv2.line(canvas, (plot_l, yy), (plot_r, yy), pal["grid"], 1, cv2.LINE_AA)
            tr.draw(canvas, f"{deg_tick}°" if tr.has_cjk else f"{deg_tick}", 42, yy - 8, size=13, color=pal["sub"])

    ys_l = [ty_ang(f.get("knee_left_deg")) for f in sub]
    ys_r = [ty_ang(f.get("knee_right_deg")) for f in sub]
    ys_m = [ty_ang(f.get("knee_mean_deg")) for f in sub]

    _draw_polyline_series(canvas, xs, ys_l, pal["knee_left"], thickness=2, dashed=True)
    _draw_polyline_series(canvas, xs, ys_r, pal["knee_right"], thickness=2, dashed=True)
    _draw_polyline_series(canvas, xs, ys_m, pal["knee_mean"], thickness=3, dashed=False)

    # 标注起跳离台 TO 虚线
    if x_to is not None:
        _draw_dashed_line(canvas, (x_to, top_t + 20), (x_to, top_b), pal["mark"], thickness=2, dash_px=6, gap_px=4)
        tr.draw(canvas, tr.pick("离台 TO", "TAKEOFF"), min(plot_r - 70, x_to + 6), top_t + 24, size=13, color=pal["mark"])

    # 标注最低蹲位与最高伸展点（自动避让红色 TO 虚线）
    if x_crouch is not None and min_deg is not None:
        yc = ty_ang(float(min_deg))
        if yc is not None:
            cv2.circle(canvas, (x_crouch, yc), 6, pal["walkline_lip"], -1, cv2.LINE_AA)
            lbl_min = f"{min_deg:.1f}"
            lw_min, _ = tr.measure(lbl_min, size=12)
            tr.draw(canvas, lbl_min, max(plot_l + 4, x_crouch - lw_min // 2), min(top_b - 18, yc + 10), size=12, color=pal["walkline_lip"])
    if x_peak is not None and max_deg is not None:
        yp = ty_ang(float(max_deg))
        if yp is not None:
            cv2.circle(canvas, (x_peak, yp), 6, g_col, -1, cv2.LINE_AA)
            lbl_max = f"{max_deg:.1f}"
            lw_max, _ = tr.measure(lbl_max, size=12)
            if x_to is not None and x_peak <= x_to and (x_to - x_peak) < lw_max + 18:
                px_lbl = x_peak - lw_max - 10
            else:
                px_lbl = x_peak + 10
            tr.draw(canvas, lbl_max, max(plot_l + 4, min(plot_r - lw_max - 4, px_lbl)), max(top_t + 24, yp - 18), size=12, color=g_col)

    # 上子图图例
    leg_x = plot_r - 290
    for idx_l, (col_l, txt_zh, txt_en) in enumerate(
        (
            (pal["knee_mean"], "综合均值", "Mean"),
            (pal["knee_left"], "左膝", "Left"),
            (pal["knee_right"], "右膝", "Right"),
        )
    ):
        lx = leg_x + idx_l * 96
        cv2.line(canvas, (lx, top_t + 4), (lx + 18, top_t + 4), col_l, 3 if idx_l == 0 else 2, cv2.LINE_AA)
        tr.draw(canvas, tr.pick(txt_zh, txt_en), lx + 22, top_t - 4, size=13, color=pal["sub"])

    # ==================== 下子图：膝关节伸展角速度 dθ/dt ====================
    _draw_rounded_rect(canvas, 24, bot_t - 12, W - 24, bot_b + 30, radius=12, color=pal["card"], border_color=pal["grid"])
    vel_title = tr.pick(
        "膝关节蹬伸角速度 dθ/dt（尖峰=爆发发力，宽平=持续发力）",
        "Knee Extension Velocity dTheta/dt (Sharp Spike = Explosive, Broad Plateau = Sustained)",
    )
    tr.draw(canvas, vel_title, plot_l, bot_t - 6, size=15, color=pal["text"])

    vel_key = "knee_vel_real_deg_s" if real_confirmed else "knee_vel_playback_deg_s"
    vels = [f.get(vel_key) for f in sub]
    finite_v = [float(v) for v in vels if v is not None and math.isfinite(float(v))]
    raw_vmax = max(180.0, max(finite_v) * 1.18) if finite_v else 200.0
    raw_vmin = min(-60.0, min(finite_v) * 1.18) if finite_v else -100.0
    raw_span = max(raw_vmax - raw_vmin, 100.0)
    tick_step = 50.0 if raw_span <= 300 else (100.0 if raw_span <= 650 else 200.0)
    vmax = math.ceil(raw_vmax / tick_step) * tick_step
    vmin = math.floor(raw_vmin / tick_step) * tick_step
    if vmax - vmin < tick_step:
        vmax = vmin + tick_step

    def ty_vel(v: float | None) -> int | None:
        if v is None or not math.isfinite(v):
            return None
        clamped = max(vmin, min(vmax, float(v)))
        return int(round(bot_b - (clamped - vmin) / (vmax - vmin) * (bot_b - (bot_t + 24))))

    y_zero = ty_vel(0.0) or ((bot_t + bot_b) // 2)
    # 整齐的整数倍网格刻度（必含 0 基线）
    val_tick = vmin
    while val_tick <= vmax + 1e-6:
        yy = ty_vel(val_tick)
        if yy is not None:
            cv2.line(canvas, (plot_l, yy), (plot_r, yy), pal["grid"], 1, cv2.LINE_AA)
            tr.draw(canvas, f"{val_tick:.0f}", 38, yy - 8, size=12, color=pal["sub"])
        val_tick += tick_step
    cv2.line(canvas, (plot_l, y_zero), (plot_r, y_zero), (125, 133, 145), 1, cv2.LINE_AA)

    ys_v = [ty_vel(v) for v in vels]

    # 正向蹬伸面积填充
    poly_pts: list[tuple[int, int]] = []
    overlay_area = canvas.copy()
    for x, y, v in zip(xs, ys_v, vels):
        if y is not None and v is not None and float(v) > 0:
            if not poly_pts:
                poly_pts.append((x, y_zero))
            poly_pts.append((x, y))
        else:
            if len(poly_pts) >= 2:
                poly_pts.append((poly_pts[-1][0], y_zero))
                cv2.fillPoly(overlay_area, [np.array(poly_pts, dtype=np.int32)], pal["velocity_fill"])
            poly_pts = []
    if len(poly_pts) >= 2:
        poly_pts.append((poly_pts[-1][0], y_zero))
        cv2.fillPoly(overlay_area, [np.array(poly_pts, dtype=np.int32)], pal["velocity_fill"])
    cv2.addWeighted(overlay_area, 0.25, canvas, 0.75, 0.0, canvas)

    _draw_polyline_series(canvas, xs, ys_v, pal["velocity_fill"], thickness=2, dashed=False)

    if x_to is not None:
        _draw_dashed_line(canvas, (x_to, bot_t + 22), (x_to, bot_b), pal["mark"], thickness=2, dash_px=6, gap_px=4)

    x_vpeak = frame_x(kt.get("vel_peak_frame"))
    if x_vpeak is not None and pvel is not None:
        yv = ty_vel(float(pvel))
        if yv is not None:
            cv2.circle(canvas, (x_vpeak, yv), 6, pal["knee_mean"], -1, cv2.LINE_AA)
            cv2.circle(canvas, (x_vpeak, yv), 6, pal["velocity_fill"], 2, cv2.LINE_AA)
            tr.draw(canvas, f"Peak {pvel:.0f}", min(plot_r - 95, x_vpeak + 8), max(bot_t + 24, yv - 16), size=13, color=pal["text"])

    # X 轴时间刻度
    for i_x in range(6):
        tv = t_min + (t_max - t_min) * i_x / 5.0
        xx = tx(tv)
        cv2.line(canvas, (xx, bot_b), (xx, bot_b + 5), pal["sub"], 1)
        tr.draw(canvas, f"{tv:.2f}s", xx - 18, bot_b + 8, size=12, color=pal["sub"])

    # 底部说明
    footer = tr.pick(
        "Airtime M7 起跳分析  ·  阈值来源: configs/pipeline.json (m7_takeoff)",
        "Airtime M7 Takeoff Analysis  |  Thresholds: configs/pipeline.json (m7_takeoff)",
    )
    tr.draw(canvas, footer, 28, H - 28, size=12, color=pal["sub"])

    return _save_png(out_path, canvas)


def render_overview_chart_png(
    analysis_doc: dict[str, Any],
    out_path: Path,
    style_cfg: dict[str, Any] | None = None,
    text_renderer: TextRenderer | None = None,
) -> Path:
    """绘制整条视频的多段起跳全局时间轴概览图 PNG。"""
    frames = analysis_doc.get("frames_data") or []
    events = analysis_doc.get("events") or []
    tc = analysis_doc.get("time_contract") or {}
    real_confirmed = bool(tc.get("real_time_confirmed", False))
    pal = _takeoff_palette(style_cfg if style_cfg is not None else load_style_config())
    tr = text_renderer if text_renderer is not None else TextRenderer()

    W, H = 1400, 480
    canvas = np.full((H, W, 3), pal["bg"], dtype=np.uint8)
    _draw_rounded_rect(canvas, 24, 18, W - 24, H - 24, radius=14, color=pal["card"], border_color=pal["grid"])

    vid = analysis_doc.get("video", "video")
    title = tr.pick(
        f"{vid}  ·  全片起跳事件概览（共检出 {len(events)} 次起跳）",
        f"{vid}  |  Full-Clip Takeoff Overview ({len(events)} Events Detected)",
    )
    tr.draw(canvas, title, 42, 32, size=20, color=pal["text"])

    if not frames:
        return _save_png(out_path, canvas)

    plot_l, plot_r = 92, W - 46
    plot_t, plot_b = 96, H - 72
    t_vals = [
        float(f["real_t"]) if (real_confirmed and f.get("real_t") is not None) else float(f["t"])
        for f in frames
    ]
    t_min, t_max = t_vals[0], t_vals[-1]
    if t_max - t_min < 1e-6:
        t_max = t_min + 1.0

    xs = [int(round(plot_l + (tv - t_min) / (t_max - t_min) * (plot_r - plot_l))) for tv in t_vals]

    def ty(deg: float | None) -> int | None:
        if deg is None or not math.isfinite(float(deg)):
            return None
        c = max(50.0, min(190.0, float(deg)))
        return int(round(plot_b - (c - 50.0) / 140.0 * (plot_b - plot_t)))

    for tick in (60, 90, 120, 150, 180):
        yy = ty(float(tick))
        if yy is not None:
            cv2.line(canvas, (plot_l, yy), (plot_r, yy), pal["grid"], 1, cv2.LINE_AA)
            tr.draw(canvas, f"{tick}", 46, yy - 8, size=13, color=pal["sub"])

    # 标出每个事件的助滑段与起跳线
    for ev in events:
        s = max(0, min(len(xs) - 1, int(ev["approach_start_frame"])))
        to_f = max(0, min(len(xs) - 1, int(ev["takeoff_frame"])))
        kt = ev.get("knee_takeoff") or {}
        g_col = _grade_color(str(kt.get("pop_grade", "unknown")), pal)
        if xs[to_f] > xs[s]:
            roi = canvas[plot_t:plot_b, xs[s] : xs[to_f] + 1]
            tint = np.full_like(roi, pal["walkline"])
            cv2.addWeighted(tint, 0.10, roi, 0.90, 0.0, roi)
        _draw_dashed_line(canvas, (xs[to_f], plot_t), (xs[to_f], plot_b), g_col, thickness=2)
        delta = kt.get("delta_angle_deg")
        tag = f"E{ev['event_id']} +{delta:.0f}" if delta is not None else f"E{ev['event_id']}"
        tr.draw(canvas, tag, min(plot_r - 70, xs[to_f] + 4), plot_t + 6, size=13, color=g_col)

    ys_m = [ty(f.get("knee_mean_deg")) for f in frames]
    _draw_polyline_series(canvas, xs, ys_m, pal["knee_mean"], thickness=2)

    for i_x in range(7):
        tv = t_min + (t_max - t_min) * i_x / 6.0
        xx = int(round(plot_l + (tv - t_min) / (t_max - t_min) * (plot_r - plot_l)))
        tr.draw(canvas, f"{tv:.2f}s", xx - 18, plot_b + 10, size=12, color=pal["sub"])

    return _save_png(out_path, canvas)


# ============================================================================
# 2. M8 视频叠加：雪面走线状态机 + 髋垂线 + 画中画实时曲线卡片
# ============================================================================


class WalklineTracker:
    """按帧递推每个起跳事件在当前镜头坐标系下的雪面走线点集。"""

    def __init__(self, analysis_doc: dict[str, Any]) -> None:
        self._frames = analysis_doc.get("frames_data") or []
        self._events = analysis_doc.get("events") or []
        fps = float(analysis_doc.get("fps") or 30.0)
        wl_cfg = (analysis_doc.get("config") or {}).get("walkline", {})
        self._persist_frames = max(1, int(round(float(wl_cfg.get("persist_after_takeoff_sec", 1.5)) * fps)))
        self._trail_smooth_iters = int(wl_cfg.get("trail_spatial_smooth_iters", 2))
        self._trail_kalman_cfg = dict(wl_cfg.get("kalman") or {})
        # event_id -> list[(x, y)]
        self._trails: dict[int, list[tuple[float, float]]] = {}
        self._lip_pts: dict[int, tuple[float, float]] = {}

    def step(self, frame_idx: int, img_w: int, img_h: int) -> dict[str, Any]:
        """推进到 frame_idx，返回当前帧应绘制的所有走线与当前髋垂线信息。"""
        if frame_idx < 0 or frame_idx >= len(self._frames):
            return {"trails": [], "in_approach": False, "hip_2d": None, "ground_2d": None}

        fd = self._frames[frame_idx]
        if fd.get("stab_status") == "scene_cut":
            # 硬切镜头时立刻清空上一镜头的历史走线，防止残留或错位飞线
            self._trails.clear()
            self._lip_pts.clear()
        H_raw = fd.get("H_prev_to_curr")
        H = np.asarray(H_raw, dtype=np.float64) if H_raw is not None else np.eye(3, dtype=np.float64)

        # 将所有已有历史雪面点用 H_{prev->curr} 重投影到当前帧
        margin = max(img_w, img_h) * 0.5
        for eid in list(self._trails.keys()):
            warped: list[tuple[float, float]] = []
            for pt in self._trails[eid]:
                wp = warp_point_2d(H, pt)
                if wp is not None and -margin <= wp[0] <= img_w + margin and -margin <= wp[1] <= img_h + margin:
                    warped.append(wp)
            self._trails[eid] = warped
            if eid in self._lip_pts:
                w_lip = warp_point_2d(H, self._lip_pts[eid])
                if w_lip is not None:
                    self._lip_pts[eid] = w_lip

        in_approach = False
        active_trails: list[dict[str, Any]] = []
        gnd = fd.get("ground_2d")

        for ev in self._events:
            eid = int(ev["event_id"])
            app_s = int(ev["approach_start_frame"])
            to_f = int(ev["takeoff_frame"])

            if app_s <= frame_idx <= to_f:
                in_approach = True
                pts = self._trails.setdefault(eid, [])
                if gnd is not None and fd.get("stab_status") != "duplicate":
                    pt_cur = (float(gnd[0]), float(gnd[1]))
                    if not pts or math.hypot(pt_cur[0] - pts[-1][0], pt_cur[1] - pts[-1][1]) >= 1.5:
                        pts.append(pt_cur)
                    if frame_idx == to_f:
                        self._lip_pts[eid] = pt_cur
                elif gnd is not None and frame_idx == to_f:
                    self._lip_pts[eid] = (float(gnd[0]), float(gnd[1]))
                if len(pts) >= 2:
                    active_trails.append(
                        {
                            "event_id": eid,
                            "points": list(pts),
                            "alpha": 1.0,
                            "lip_point": self._lip_pts.get(eid),
                            "completed": frame_idx == to_f,
                        }
                    )
            elif to_f < frame_idx <= to_f + self._persist_frames:
                pts = self._trails.get(eid)
                if pts and len(pts) >= 2:
                    alpha = max(0.0, 1.0 - (frame_idx - to_f) / float(self._persist_frames))
                    if alpha > 0.04:
                        active_trails.append(
                            {
                                "event_id": eid,
                                "points": list(pts),
                                "alpha": round(alpha, 3),
                                "lip_point": self._lip_pts.get(eid) or pts[-1],
                                "completed": True,
                            }
                        )
            elif frame_idx > to_f + self._persist_frames:
                self._trails.pop(eid, None)
                self._lip_pts.pop(eid, None)

        return {
            "trails": active_trails,
            "in_approach": in_approach,
            "hip_2d": tuple(fd["hip_2d"]) if fd.get("hip_2d") is not None else None,
            "ground_2d": tuple(gnd) if gnd is not None else None,
            "stab_status": fd.get("stab_status", "ok"),
            "trail_spatial_smooth_iters": self._trail_smooth_iters,
            "trail_kalman_cfg": self._trail_kalman_cfg,
        }


def _trim_projection_foldback(
    pts: list[tuple[float, float]],
    cos_thr: float = -0.35,
    spans: tuple[int, ...] = (4, 8),
) -> list[tuple[float, float]]:
    """裁剪因摄影师 180° 绕拍在 2D 投影中产生的急折回钩尾段（保留真实大弧度切弯）。"""
    n = len(pts)
    if n < 10:
        return pts
    # 从末端（当前帧）往前扫描，若跨步切向量在短距离内发生 >110° 反向回折，保留折点之后连贯段
    cut_idx = 0
    for span in spans:
        if n < span * 2 + 2:
            continue
        for i in range(n - span - 1, span - 1, -1):
            v_prev = (pts[i][0] - pts[i - span][0], pts[i][1] - pts[i - span][1])
            v_next = (pts[i + span][0] - pts[i][0], pts[i + span][1] - pts[i][1])
            n1 = math.hypot(v_prev[0], v_prev[1])
            n2 = math.hypot(v_next[0], v_next[1])
            if n1 < 18.0 or n2 < 18.0:
                continue
            cos_ang = (v_prev[0] * v_next[0] + v_prev[1] * v_next[1]) / (n1 * n2)
            if cos_ang < cos_thr:
                cut_idx = max(cut_idx, i)
                break
    return pts[cut_idx:] if (cut_idx > 0 and n - cut_idx >= 4) else pts


def _smooth_polyline_pts(
    pts: list[tuple[float, float]],
    iters: int = 2,
) -> list[tuple[float, float]]:
    """对历史走线折线做端点锁定的轻量 [0.25, 0.5, 0.25] 空间平滑，消除微锯齿。"""
    if len(pts) < 3 or iters <= 0:
        return pts
    cur = list(pts)
    for _ in range(iters):
        nxt = [cur[0]]
        for i in range(1, len(cur) - 1):
            x = 0.25 * cur[i - 1][0] + 0.5 * cur[i][0] + 0.25 * cur[i + 1][0]
            y = 0.25 * cur[i - 1][1] + 0.5 * cur[i][1] + 0.25 * cur[i + 1][1]
            nxt.append((x, y))
        nxt.append(cur[-1])
        cur = nxt
    return cur


def draw_walkline_and_plumb(
    img: np.ndarray,
    step_state: dict[str, Any],
    style_cfg: dict[str, Any] | None = None,
    render_cfg: dict[str, Any] | None = None,
) -> None:
    """在当前视频帧上绘制雪面走线（带黑描边）与当前帧髋中心→地面虚线垂线。"""
    H_img, W_img = img.shape[:2]
    pal = _takeoff_palette(style_cfg)
    rc = render_cfg or {}
    smooth_iters = int(step_state.get("trail_spatial_smooth_iters", rc.get("trail_spatial_smooth_iters", 2)))
    tk_cfg = step_state.get("trail_kalman_cfg") or {}
    kal_enabled = bool(tk_cfg.get("enabled", True))
    trail_proc_std = float(tk_cfg.get("trail_process_std_px", 4.0))
    trail_meas_std = float(tk_cfg.get("trail_meas_std_px", 8.0))

    lw = max(2, int(round(float(rc.get("walkline_px_per_720", 3.2)) * H_img / 720.0)))
    lw_halo = lw + max(2, int(round(2.4 * H_img / 720.0)))
    lw_plumb = max(1, int(round(float(rc.get("plumb_px_per_720", 1.8)) * H_img / 720.0)))

    # 1. 雪面走线（裁剪绕拍投影回折 + 端点锁定 2D 卡尔曼-RTS 平滑，离台后平缓淡出）
    for tr_item in step_state.get("trails") or []:
        pts_clean = _trim_projection_foldback(tr_item["points"])
        pts_kal = (
            kalman_rts_smooth_polyline_2d(pts_clean, process_std=trail_proc_std, meas_std=trail_meas_std)
            if kal_enabled
            else pts_clean
        )
        pts = _smooth_polyline_pts(pts_kal, iters=smooth_iters)
        if len(pts) < 2:
            continue
        alpha = float(tr_item.get("alpha", 1.0))
        arr = np.array([[int(round(p[0])), int(round(p[1]))] for p in pts], dtype=np.int32)

        if alpha >= 0.98:
            cv2.polylines(img, [arr], False, (0, 0, 0), lw_halo, cv2.LINE_AA)
            cv2.polylines(img, [arr], False, pal["walkline"], lw, cv2.LINE_AA)
        else:
            # 仅在局部外接框 ROI 内做透明混合，避免整帧拷贝拖慢视频渲染
            pad = lw_halo + 10
            rx0 = max(0, int(arr[:, 0].min()) - pad)
            ry0 = max(0, int(arr[:, 1].min()) - pad)
            rx1 = min(W_img, int(arr[:, 0].max()) + pad)
            ry1 = min(H_img, int(arr[:, 1].max()) + pad)
            if rx1 > rx0 and ry1 > ry0:
                roi = img[ry0:ry1, rx0:rx1]
                tmp = roi.copy()
                shifted = arr - np.array([rx0, ry0], dtype=np.int32)
                cv2.polylines(tmp, [shifted], False, (0, 0, 0), lw_halo, cv2.LINE_AA)
                cv2.polylines(tmp, [shifted], False, pal["walkline"], lw, cv2.LINE_AA)
                cv2.addWeighted(tmp, alpha, roi, 1.0 - alpha, 0.0, roi)

        # 离台端点标记
        lip = tr_item.get("lip_point")
        if lip is not None and tr_item.get("completed"):
            lx, ly = int(round(lip[0])), int(round(lip[1]))
            if 0 <= lx < W_img and 0 <= ly < H_img:
                rad = max(5, lw + 3)
                cv2.circle(img, (lx, ly), rad + 1, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.circle(img, (lx, ly), rad, pal["walkline_lip"], 2, cv2.LINE_AA)

    # 2. 进台阶段当前帧髋中心 → 雪面垂足虚线与着地点
    if step_state.get("in_approach"):
        hip_pt = step_state.get("hip_2d")
        gnd_pt = step_state.get("ground_2d")
        if hip_pt is not None and gnd_pt is not None:
            _draw_dashed_line(img, hip_pt, gnd_pt, (0, 0, 0), thickness=lw_plumb + 2, dash_px=8.0, gap_px=6.0)
            _draw_dashed_line(img, hip_pt, gnd_pt, pal["plumb_line"], thickness=lw_plumb, dash_px=8.0, gap_px=6.0)
            gx, gy = int(round(gnd_pt[0])), int(round(gnd_pt[1]))
            if 0 <= gx < W_img and 0 <= gy < H_img:
                r_dot = max(4, lw + 1)
                cv2.circle(img, (gx, gy), r_dot + 2, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(img, (gx, gy), r_dot, pal["walkline"], -1, cv2.LINE_AA)


def _select_active_event(
    events: list[dict[str, Any]],
    frame_idx: int,
    fps: float,
) -> dict[str, Any] | None:
    """为当前帧选择最相关的起跳事件展示在画中画曲线卡片中。"""
    if not events:
        return None
    post_show = int(round(fps * 1.8))
    pre_show = int(round(fps * 0.8))

    # 优先选当前正在助滑或正在腾空/刚落地的事件
    for ev in events:
        app_s = int(ev["approach_start_frame"])
        to_f = int(ev["takeoff_frame"])
        ld_f = ev.get("landing_frame")
        end_show = (int(ld_f) + post_show // 2) if ld_f is not None else (to_f + post_show)
        if app_s - pre_show <= frame_idx <= end_show:
            return ev

    # 否则找距离最近的事件
    return min(events, key=lambda e: abs(int(e["takeoff_frame"]) - frame_idx))


def draw_takeoff_pip_panel(
    img: np.ndarray,
    analysis_doc: dict[str, Any],
    frame_idx: int,
    text_renderer: TextRenderer,
    style_cfg: dict[str, Any] | None = None,
) -> None:
    """在视频右下角绘制同步画中画卡片（双曲线 + 播放头 + 实时膝角/起跳分级徽章）。"""
    events = analysis_doc.get("events") or []
    frames = analysis_doc.get("frames_data") or []
    if not events or not frames or frame_idx >= len(frames):
        return

    r_cfg = (analysis_doc.get("config") or {}).get("render", {})
    if not r_cfg.get("pip_enabled", True):
        return

    fps = float(analysis_doc.get("fps") or 30.0)
    ev = _select_active_event(events, frame_idx, fps)
    if ev is None:
        return

    H_img, W_img = img.shape[:2]
    pal = _takeoff_palette(style_cfg)
    tc = analysis_doc.get("time_contract") or {}
    real_confirmed = bool(tc.get("real_time_confirmed", False))

    w_ratio = float(r_cfg.get("pip_width_ratio", 0.30))
    if W_img < H_img:
        # 竖屏视频适当放宽画中画宽度，保持舒适的宽屏卡片比例与清晰字号
        w_ratio = max(w_ratio, 0.44)
    pw = max(250, min(560, int(round(W_img * w_ratio))))
    ph_cap = int(round(H_img * float(r_cfg.get("pip_height_ratio", 0.24))))
    ph = max(170, min(340, ph_cap, int(round(pw * 0.68))))
    margin = max(12, int(round(min(W_img, H_img) * 0.018)))
    if pw + margin * 2 >= W_img or ph + margin * 2 >= H_img:
        return

    x1 = W_img - margin
    y1 = H_img - margin
    x0 = x1 - pw
    y0 = y1 - ph

    _draw_rounded_rect(
        img,
        x0,
        y0,
        x1,
        y1,
        radius=12,
        color=(18, 16, 14),
        alpha=0.80,
        border_color=(104, 98, 92),
        border_thickness=1,
    )

    kt = ev.get("knee_takeoff") or {}
    to_f = int(ev["takeoff_frame"])
    app_f = int(ev["approach_start_frame"])
    crouch_f = kt.get("crouch_frame")
    pop_grade = str(kt.get("pop_grade", "unknown"))
    power_type = str(kt.get("power_type", "none"))
    g_col = _grade_color(pop_grade, pal)

    sz_title = max(14, min(22, int(round(pw * 0.044))))
    sz_sub = max(12, min(18, int(round(pw * 0.036))))
    pad_x = max(12, int(round(pw * 0.035)))
    head_h = max(30, int(round(sz_title * 1.9)))
    foot_h = max(28, int(round(sz_sub * 1.9)))

    # 顶栏标题与分级标签（到达起跳窗后高亮显示结论）
    ev_title = text_renderer.pick(f"起跳 #{ev['event_id']}", f"POP #{ev['event_id']}")
    tw_title, _ = text_renderer.draw(img, ev_title, x0 + pad_x, y0 + 8, size=sz_title, color=pal["text"])

    reached_pop = crouch_f is None or frame_idx >= int(crouch_f)
    if reached_pop:
        g_txt = text_renderer.pick(kt.get("pop_grade_zh", pop_grade), kt.get("pop_grade_en", pop_grade.upper()))
        p_txt = text_renderer.pick(kt.get("power_type_zh", power_type), kt.get("power_type_en", power_type.upper()))
        badge_str = f"{g_txt} · {p_txt}" if text_renderer.has_cjk else f"{g_txt} | {p_txt}"
        bw, _ = text_renderer.measure(badge_str, size=sz_sub)
        bx = max(x0 + pad_x + tw_title + 8, x1 - pad_x - bw)
        text_renderer.draw(img, badge_str, bx, y0 + 9, size=sz_sub, color=g_col)

    # 画中画内部迷你双曲线区
    pl = x0 + pad_x
    pr = x1 - pad_x
    a_top = y0 + head_h
    plot_h = max(40, ph - head_h - foot_h - 8)
    a_bot = a_top + int(plot_h * 0.56)
    v_top = a_bot + 8
    v_bot = y1 - foot_h

    n_total = len(frames)
    w_s = max(0, min(app_f, to_f - int(round(fps * 0.9))))
    w_e = min(n_total - 1, to_f + int(round(fps * 0.35)))
    if w_e <= w_s:
        w_s, w_e = 0, max(0, n_total - 1)
    sub = frames[w_s : w_e + 1]
    span = max(1, w_e - w_s)

    def px(fi: int) -> int:
        return int(round(pl + (fi - w_s) / span * (pr - pl)))

    # 背景基线
    cv2.rectangle(img, (pl, a_top), (pr, a_bot), (42, 38, 35), 1)
    cv2.rectangle(img, (pl, v_top), (pr, v_bot), (42, 38, 35), 1)

    xs = [px(int(f["i"])) for f in sub]

    # 上半迷你图：膝内角
    def py_a(deg: float | None) -> int | None:
        if deg is None or not math.isfinite(float(deg)):
            return None
        c = max(60.0, min(185.0, float(deg)))
        return int(round(a_bot - 2 - (c - 60.0) / 125.0 * max(1, (a_bot - a_top - 4))))

    _draw_polyline_series(img, xs, [py_a(f.get("knee_left_deg")) for f in sub], pal["knee_left"], thickness=1)
    _draw_polyline_series(img, xs, [py_a(f.get("knee_right_deg")) for f in sub], pal["knee_right"], thickness=1)
    _draw_polyline_series(img, xs, [py_a(f.get("knee_mean_deg")) for f in sub], pal["knee_mean"], thickness=2)

    # 下半迷你图：角速度
    vkey = "knee_vel_real_deg_s" if real_confirmed else "knee_vel_playback_deg_s"
    vels = [f.get(vkey) for f in sub]
    fv = [float(v) for v in vels if v is not None and math.isfinite(float(v))]
    vmax = max(180.0, max(fv) * 1.15) if fv else 200.0
    vmin = min(-80.0, min(fv) * 1.15) if fv else -80.0

    def py_v(v: float | None) -> int | None:
        if v is None or not math.isfinite(float(v)):
            return None
        c = max(vmin, min(vmax, float(v)))
        return int(round(v_bot - 2 - (c - vmin) / max(vmax - vmin, 1.0) * max(1, (v_bot - v_top - 4))))

    yz = py_v(0.0)
    if yz is not None:
        cv2.line(img, (pl, yz), (pr, yz), (85, 85, 92), 1)
    _draw_polyline_series(img, xs, [py_v(v) for v in vels], pal["velocity_fill"], thickness=2)

    # 离台 TO 红虚线 + 当前帧白播放头
    if w_s <= to_f <= w_e:
        xto = px(to_f)
        _draw_dashed_line(img, (xto, a_top), (xto, v_bot), pal["mark"], thickness=1, dash_px=4, gap_px=3)
    if w_s <= frame_idx <= w_e:
        xcur = px(frame_idx)
        cv2.line(img, (xcur, a_top), (xcur, v_bot), (240, 245, 255), 1, cv2.LINE_AA)
        cur_deg = frames[frame_idx].get("knee_mean_deg")
        yc = py_a(cur_deg)
        if yc is not None:
            cv2.circle(img, (xcur, yc), 3, pal["walkline"], -1, cv2.LINE_AA)

    # 底部实时数据条
    cur_k = frames[frame_idx].get("knee_mean_deg")
    delta = kt.get("delta_angle_deg")
    t1090 = kt.get("real_t_10_90_s") if real_confirmed else kt.get("playback_t_10_90_s")
    cur_s = f"{cur_k:.0f}" if cur_k is not None else "--"
    d_s = f"+{delta:.0f}" if delta is not None else "--"
    t_s = f"{t1090:.2f}s" if t1090 is not None else "--"
    tag_s = "" if real_confirmed else "[PLAY]"

    foot_txt = text_renderer.pick(
        f"膝角:{cur_s}°  Δθ:{d_s}°  t10-90:{t_s}{tag_s}",
        f"Knee:{cur_s}  dT:{d_s}  t:{t_s}{tag_s}",
    )
    text_renderer.draw(img, foot_txt, x0 + pad_x, y1 - foot_h + 6, size=sz_sub, color=(236, 240, 246))
