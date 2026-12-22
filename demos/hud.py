#!/usr/bin/env python3
"""
PulseCam — OpenCV tech HUD helpers for realtime rPPG demo.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

CYAN = (220, 220, 60)
CYAN_DIM = (160, 160, 40)
AMBER = (0, 180, 255)
GREEN_OK = (80, 220, 120)
RED_WARN = (60, 60, 240)
WHITE = (235, 235, 235)
PANEL = (28, 24, 18)


def clamp_box(
    box: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> Optional[Tuple[int, int, int, int]]:
    """Convert [[y1,y2],[x1,x2]] to clipped (x1,y1,x2,y2)."""
    try:
        y1, y2 = int(box[0][0]), int(box[0][1])
        x1, x2 = int(box[1][0]), int(box[1][1])
    except (TypeError, IndexError, ValueError):
        return None
    x1, x2 = sorted((max(0, x1), min(width - 1, x2)))
    y1, y2 = sorted((max(0, y1), min(height - 1, y2)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return x1, y1, x2, y2


def mirror_xyxy(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
) -> Tuple[int, int, int, int]:
    """Mirror box after horizontal flip."""
    return width - 1 - x2, y1, width - 1 - x1, y2


def draw_reticle(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int] = CYAN,
    thickness: int = 2,
) -> None:
    """Draw corner reticle instead of a full rectangle."""
    bw, bh = x2 - x1, y2 - y1
    arm = max(12, min(bw, bh) // 5)
    cv2.line(img, (x1, y1), (x1 + arm, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y1), (x1, y1 + arm), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2 - arm, y1), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y1), (x2, y1 + arm), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1 + arm, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x1, y2), (x1, y2 - arm), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2 - arm, y2), color, thickness, cv2.LINE_AA)
    cv2.line(img, (x2, y2), (x2, y2 - arm), color, thickness, cv2.LINE_AA)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    tick = max(6, arm // 3)
    cv2.line(img, (cx - tick, cy), (cx + tick, cy), color, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - tick), (cx, cy + tick), color, 1, cv2.LINE_AA)


def _put(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    scale: float = 0.55,
    color: Tuple[int, int, int] = WHITE,
    thickness: int = 1,
) -> None:
    """Light outlined text (avoid heavy ghosting)."""
    cv2.putText(
        img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA
    )
    cv2.putText(
        img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA
    )


def draw_panel(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    alpha: float = 0.55,
) -> None:
    """Semi-transparent panel."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), PANEL, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x, y), (x + w, y + h), CYAN_DIM, 1, cv2.LINE_AA)


def draw_sqi_bar(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    sqi: Optional[float],
) -> None:
    """Signal quality bar."""
    cv2.rectangle(img, (x, y), (x + w, y + h), CYAN_DIM, 1, cv2.LINE_AA)
    if sqi is None:
        return
    fill = int(max(0.0, min(1.0, float(sqi))) * (w - 2))
    color = GREEN_OK if sqi >= 0.5 else (AMBER if sqi >= 0.25 else RED_WARN)
    if fill > 0:
        cv2.rectangle(img, (x + 1, y + 1), (x + 1 + fill, y + h - 1), color, -1)


def draw_waveform(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    samples: Iterable[float],
    color: Tuple[int, int, int] = CYAN,
) -> None:
    """Draw BVP polyline."""
    values = list(samples)
    cv2.rectangle(img, (x, y), (x + w, y + h), CYAN_DIM, 1, cv2.LINE_AA)
    if len(values) < 2:
        _put(img, "BVP: waiting...", (x + 8, y + h // 2 + 4), 0.45, CYAN_DIM)
        return
    arr = np.asarray(values, dtype=np.float64)
    arr = arr - np.mean(arr)
    span = np.max(np.abs(arr))
    if span < 1e-8:
        span = 1.0
    arr = arr / span
    pts = []
    n = len(arr)
    for i, v in enumerate(arr):
        px = x + int(i * (w - 1) / max(1, n - 1))
        py = y + h // 2 - int(v * (h * 0.38))
        pts.append((px, py))
    cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, color, 1, cv2.LINE_AA)


def status_label(
    has_face: bool, sqi: Optional[float], hr: Optional[float]
) -> Tuple[str, Tuple[int, int, int]]:
    """Status text + color."""
    if not has_face:
        return "NO FACE", RED_WARN
    if hr is None:
        return "CALIBRATING", AMBER
    if sqi is not None and sqi < 0.25:
        return "LOW SIGNAL", RED_WARN
    if sqi is not None and sqi < 0.5:
        return "TRACKING", AMBER
    return "LOCKED", GREEN_OK


def render_hud(
    frame_bgr: np.ndarray,
    *,
    xyxy: Optional[Tuple[int, int, int, int]],
    hr: Optional[float],
    sqi: Optional[float],
    fps: float,
    model_name: str,
    bvp_samples: Sequence[float],
    latency_ms: Optional[float] = None,
    hrv_bpm: Optional[float] = None,
) -> np.ndarray:
    """Compose full HUD overlays onto frame_bgr."""
    h, w = frame_bgr.shape[:2]
    has_face = xyxy is not None
    status_txt, status_color = status_label(has_face, sqi, hr)

    vignette = np.zeros_like(frame_bgr)
    cv2.rectangle(vignette, (0, 0), (w, 36), (0, 0, 0), -1)
    cv2.rectangle(vignette, (0, h - 28), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(vignette, 0.35, frame_bgr, 1.0, 0, frame_bgr)

    if xyxy is not None:
        x1, y1, x2, y2 = xyxy
        draw_reticle(frame_bgr, x1, y1, x2, y2, CYAN, 2)
        roi_label = "FACE ROI"
        (tw, _th), _ = cv2.getTextSize(roi_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        lx = max(4, (x1 + x2 - tw) // 2)
        ly = max(18, y1 - 10)
        _put(frame_bgr, roi_label, (lx, ly), 0.5, CYAN)

    draw_panel(frame_bgr, 12, 44, 210, 118, 0.58)
    _put(frame_bgr, "HEART RATE", (24, 68), 0.5, CYAN)
    hr_txt = f"{hr:.1f}" if hr is not None else "--.-"
    _put(frame_bgr, hr_txt, (24, 118), 1.6, WHITE, 2)
    _put(frame_bgr, "BPM", (150, 118), 0.7, AMBER)
    _put(frame_bgr, f"STATUS  {status_txt}", (24, 148), 0.5, status_color)

    px = w - 222
    draw_panel(frame_bgr, px, 44, 210, 118, 0.58)
    _put(frame_bgr, "SIGNAL QUALITY", (px + 12, 68), 0.5, CYAN)
    draw_sqi_bar(frame_bgr, px + 12, 78, 186, 14, sqi)
    sqi_txt = f"{sqi:.2f}" if sqi is not None else "n/a"
    _put(frame_bgr, f"SQI {sqi_txt}", (px + 12, 112), 0.5, WHITE)
    meta = f"FPS {fps:.1f}"
    if latency_ms is not None:
        meta += f"  LAT {latency_ms:.0f}ms"
    _put(frame_bgr, meta, (px + 12, 136), 0.45, CYAN_DIM)
    if hrv_bpm is not None:
        _put(frame_bgr, f"HRV-BPM {hrv_bpm:.1f}", (px + 12, 154), 0.45, AMBER)

    wave_h = 72
    draw_panel(frame_bgr, 12, h - wave_h - 36, w - 24, wave_h, 0.5)
    _put(frame_bgr, "BVP WAVEFORM", (24, h - wave_h - 16), 0.45, CYAN)
    draw_waveform(frame_bgr, 20, h - wave_h - 28, w - 40, wave_h - 16, bvp_samples)

    _put(frame_bgr, f"PULSECAM  |  rPPG  |  {model_name}", (12, 24), 0.55, CYAN)
    _put(
        frame_bgr,
        "DEMO ONLY - NOT FOR MEDICAL USE    [Q] quit",
        (12, h - 10),
        0.45,
        CYAN_DIM,
    )
    return frame_bgr
