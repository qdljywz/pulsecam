"""
Display-only face beautify (does NOT feed rPPG).

Phone-style polish that stays sharp:
- edge-aware skin smooth (bilateral / guided) — never face-wide Gaussian mush
- midtone lift + chroma evening (brighter, more even)
- high-frequency detail mostly kept so eyes / glasses / hair edges survive
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

Xyxy = Tuple[int, int, int, int]


def _skin_mask_bgr(roi_bgr: np.ndarray) -> np.ndarray:
    """Wide YCrCb band — Asian / mixed lighting often fails the narrow classic band."""
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 125, 70), (255, 180, 135))
    # Also pick up warmer highlights that YCrCb alone drops
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mask2 = cv2.inRange(hsv, (0, 15, 50), (35, 180, 255))
    mask = cv2.bitwise_or(mask, mask2)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.dilate(mask, k, iterations=1)
    mask = cv2.GaussianBlur(mask, (15, 15), 0)
    return mask


def _ellipse_mask(rh: int, rw: int) -> np.ndarray:
    ellipse = np.zeros((rh, rw), dtype=np.uint8)
    cv2.ellipse(
        ellipse,
        (rw // 2, int(rh * 0.48)),
        (max(8, int(rw * 0.44)), max(8, int(rh * 0.48))),
        0,
        0,
        360,
        255,
        -1,
    )
    return cv2.GaussianBlur(ellipse, (25, 25), 0)


def _edge_aware_smooth(bgr: np.ndarray, strength: float) -> np.ndarray:
    """Visible pore reduction without turning the face into jelly."""
    try:
        import cv2.ximgproc as xip  # type: ignore

        guide = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        radius = 6 + int(4 * strength)
        return xip.guidedFilter(guide, bgr, radius=radius, eps=5e-3)
    except Exception:
        # sigma mid-range: strong enough to see, far below the old mush (70–150)
        sigma = 32 + int(28 * strength)
        d = 7
        s = cv2.bilateralFilter(bgr, d=d, sigmaColor=sigma, sigmaSpace=sigma)
        s = cv2.bilateralFilter(s, d=5, sigmaColor=int(sigma * 0.7), sigmaSpace=int(sigma * 0.7))
        return s


def _polish_roi(roi_bgr: np.ndarray, strength: float) -> np.ndarray:
    work = roi_bgr
    smooth = _edge_aware_smooth(work, strength)

    # Re-inject high-freq so edges stay; attenuate only a little (skin looks even, not flat)
    blur_ref = cv2.GaussianBlur(work, (0, 0), sigmaX=1.4)
    detail = work.astype(np.float32) - blur_ref.astype(np.float32)
    detail_keep = 0.62 + 0.18 * (1.0 - strength)  # ~0.62–0.80
    base = np.clip(smooth.astype(np.float32) + detail * detail_keep, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(base, cv2.COLOR_BGR2LAB).astype(np.float32)
    # Chroma evening → “更匀”
    for ch in (1, 2):
        lab[:, :, ch] = cv2.GaussianBlur(lab[:, :, ch], (0, 0), sigmaX=4.0 + 2.5 * strength)
    L = lab[:, :, 0]
    t = np.clip(L / 255.0, 0.0, 1.0)
    mid = 4.0 * t * (1.0 - t)
    # Strong midtone lift → “更亮” (must be obvious on webcam)
    lift = (24.0 + 28.0 * strength) * mid
    lab[:, :, 0] = np.clip(L + lift, 0, 255)
    lab[:, :, 1] = 128.0 + (lab[:, :, 1] - 128.0) * (0.72 - 0.12 * strength)
    lab[:, :, 2] = np.clip(128.0 + (lab[:, :, 2] - 128.0) * 0.92 + (4.0 + 5.0 * strength), 0, 255)
    polished = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)

    # Soft light screen for a slight “glow” without Gaussian smear on RGB
    gray = cv2.cvtColor(np.clip(polished, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gloss = cv2.GaussianBlur(gray, (0, 0), sigmaX=6 + 4 * strength) / 255.0
    p = polished / 255.0
    g = gloss[:, :, None] * (0.22 * strength)
    p = 1.0 - (1.0 - p) * (1.0 - g)
    polished = np.clip(p * 255.0, 0, 255)

    mix = 0.62 + 0.30 * strength  # at 0.7 → ~0.83 polish
    out = work.astype(np.float32) * (1.0 - mix) + polished * mix
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Light unsharp — reclaim glasses / hairline after smooth
    soft = cv2.GaussianBlur(out, (0, 0), sigmaX=0.9)
    amount = 0.28 + 0.15 * strength
    out = np.clip(out.astype(np.float32) * (1.0 + amount) - soft.astype(np.float32) * amount, 0, 255)
    return out.astype(np.uint8)


def beautify_frame(
    frame_bgr: np.ndarray,
    face_xyxy: Optional[Xyxy] = None,
    strength: float = 0.7,
) -> np.ndarray:
    """Beautify face for MJPEG HUD. strength 0–1; default ~0.7 = clearly visible polish."""
    strength = float(np.clip(strength, 0.0, 1.0))
    if strength < 0.02:
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    if face_xyxy is None:
        face_xyxy = (int(w * 0.22), int(h * 0.12), int(w * 0.78), int(h * 0.88))

    x1, y1, x2, y2 = face_xyxy
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    pad_x, pad_y = int(bw * 0.10), int(bh * 0.08)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w - 1, x2 + pad_x)
    y2 = min(h - 1, y2 + pad_y)
    if x2 - x1 < 24 or y2 - y1 < 24:
        return frame_bgr

    roi = frame_bgr[y1:y2, x1:x2]
    polished = _polish_roi(roi, strength)

    ellipse = _ellipse_mask(*roi.shape[:2]).astype(np.float32) / 255.0
    skin = _skin_mask_bgr(roi).astype(np.float32) / 255.0
    skin_cov = float(skin.mean())
    if skin_cov < 0.10:
        alpha = ellipse
    else:
        # Skin drives center; ellipse fills gaps (forehead / jaw) so effect cannot vanish
        alpha = np.clip(np.maximum(skin, ellipse * 0.75), 0.0, 1.0)

    # Keep face polish strong; do not dilute below ~0.7 at default strength
    alpha = np.clip(alpha * (0.75 + 0.25 * strength), 0.45 * strength, 1.0)
    alpha3 = alpha[:, :, None]

    blended = roi.astype(np.float32) * (1.0 - alpha3) + polished.astype(np.float32) * alpha3
    out = frame_bgr.copy()
    out[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return out


def beauty_effect_score(frame_bgr: np.ndarray, face_xyxy: Optional[Xyxy] = None, strength: float = 0.7) -> float:
    out = beautify_frame(frame_bgr, face_xyxy=face_xyxy, strength=strength)
    return float(np.mean(np.abs(out.astype(np.float32) - frame_bgr.astype(np.float32))))


def beauty_sharpness_ratio(
    frame_bgr: np.ndarray,
    face_xyxy: Optional[Xyxy] = None,
    strength: float = 0.7,
) -> float:
    h, w = frame_bgr.shape[:2]
    if face_xyxy is None:
        face_xyxy = (int(w * 0.25), int(h * 0.1), int(w * 0.75), int(h * 0.9))
    x1, y1, x2, y2 = face_xyxy
    src = frame_bgr[y1:y2, x1:x2]
    out = beautify_frame(frame_bgr, face_xyxy=face_xyxy, strength=strength)[y1:y2, x1:x2]
    vs = float(cv2.Laplacian(cv2.cvtColor(src, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) + 1e-6
    vo = float(cv2.Laplacian(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) + 1e-6
    return vo / vs
