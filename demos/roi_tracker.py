#!/usr/bin/env python3
"""
PulseCam — display-side FACE ROI tracker.

Priority:
1) OpenCV FaceDetectorYN (YuNet) if local ONNX exists
2) EMA-smoothed engine face box (rbox preferred, sticky box fallback)

No network required at runtime.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

Xyxy = Tuple[int, int, int, int]
YUNET_NAME = "face_detection_yunet_2023mar.onnx"
YUNET_URLS = (
    "https://cdn.jsdelivr.net/gh/opencv/opencv_zoo@main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://ghproxy.net/https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
)


def _default_model_path() -> Path:
    return Path(__file__).resolve().parent / "models" / YUNET_NAME


def ensure_yunet_model(path: Optional[Path] = None) -> Path:
    """Ensure YuNet ONNX exists; try jsDelivr / mirrors if missing."""
    import urllib.request

    model_path = path or _default_model_path()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.is_file() and model_path.stat().st_size > 100_000:
        return model_path

    last_err: Exception | None = None
    for url in YUNET_URLS:
        try:
            print(f"Downloading face model from {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "PulseCam/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp, open(model_path, "wb") as f:
                f.write(resp.read())
            if model_path.stat().st_size > 100_000:
                print(f"Saved -> {model_path} ({model_path.stat().st_size} bytes)", flush=True)
                return model_path
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"mirror failed: {exc}", flush=True)
    raise RuntimeError(f"YuNet download failed: {last_err}")


class DisplayRoiTracker:
    """Stable HUD ROI; decoupled from raw engine jitter."""

    def __init__(
        self,
        alpha: float = 0.22,
        hold_frames: int = 22,
        expand: float = 0.12,
        score_threshold: float = 0.65,
        model_path: Optional[Path] = None,
        auto_download: bool = True,
    ) -> None:
        self.alpha = float(alpha)
        self.hold_frames = int(hold_frames)
        self.expand = float(expand)
        self.score_threshold = float(score_threshold)
        self._smooth: Optional[np.ndarray] = None
        self.last_raw: Optional[Xyxy] = None  # unsmoothed detect — for motion metrics
        self._miss = 0
        self._detector = None
        self.backend = "ema"

        onnx = model_path or _default_model_path()
        if (not onnx.is_file() or onnx.stat().st_size <= 100_000) and auto_download:
            try:
                onnx = ensure_yunet_model(onnx)
            except Exception as exc:  # noqa: BLE001
                print(f"YuNet download skipped ({exc})", flush=True)

        if onnx.is_file() and onnx.stat().st_size > 100_000 and hasattr(cv2, "FaceDetectorYN_create"):
            try:
                self._detector = cv2.FaceDetectorYN_create(
                    str(onnx),
                    "",
                    (320, 320),
                    self.score_threshold,
                    0.3,
                    5000,
                )
                self.backend = "yunet"
            except Exception as exc:
                print(f"YuNet load failed ({exc}); using EMA engine box", flush=True)

    def _expand(self, x1: float, y1: float, x2: float, y2: float, fw: int, fh: int) -> np.ndarray:
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        pad_x = bw * self.expand
        pad_top = bh * (self.expand + 0.10)
        pad_bottom = bh * self.expand
        nx1 = max(0.0, x1 - pad_x)
        ny1 = max(0.0, y1 - pad_top)
        nx2 = min(float(fw - 1), x2 + pad_x)
        ny2 = min(float(fh - 1), y2 + pad_bottom)
        return np.array([nx1, ny1, nx2, ny2], dtype=np.float64)

    @staticmethod
    def _iou(a: np.ndarray, b: np.ndarray) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return float(inter / union) if union > 0 else 0.0

    def _blend(self, detected: np.ndarray) -> Xyxy:
        if self._smooth is None:
            self._smooth = detected.copy()
        else:
            iou = self._iou(self._smooth, detected)
            # Big jump -> snap faster; otherwise heavy smoothing against jitter
            alpha = 0.75 if iou < 0.12 else self.alpha
            self._smooth = alpha * detected + (1.0 - alpha) * self._smooth
        return tuple(int(v) for v in np.round(self._smooth))

    def _detect_yunet(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        if self._detector is None:
            return None
        h, w = frame_bgr.shape[:2]
        self._detector.setInputSize((w, h))
        _retval, faces = self._detector.detect(frame_bgr)
        if faces is None or len(faces) == 0:
            return None
        best = max(faces, key=lambda f: float(f[-1]))
        x, y, bw, bh = [float(v) for v in best[:4]]
        return self._expand(x, y, x + bw, y + bh, w, h)

    @staticmethod
    def engine_box_to_xyxy(
        box: Sequence[Sequence[float]],
        width: int,
        height: int,
    ) -> Optional[np.ndarray]:
        """Convert engine [[y1,y2],[x1,x2]] to xyxy."""
        try:
            y1, y2 = float(box[0][0]), float(box[0][1])
            x1, x2 = float(box[1][0]), float(box[1][1])
        except (TypeError, IndexError, ValueError):
            return None
        x1, x2 = sorted((max(0.0, x1), min(float(width - 1), x2)))
        y1, y2 = sorted((max(0.0, y1), min(float(height - 1), y2)))
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        return np.array([x1, y1, x2, y2], dtype=np.float64)

    def update(
        self,
        frame_bgr: np.ndarray,
        engine_box: Optional[Sequence[Sequence[float]]] = None,
        engine_rbox: Optional[Sequence[Sequence[float]]] = None,
        mirrored: bool = False,
        detect: bool = True,
    ) -> Optional[Xyxy]:
        """
        Update ROI on the display frame.

        Prefer YuNet on the shown frame; else EMA(engine rbox/box).
        Set detect=False to reuse the smoothed box (skip YuNet for speed).
        """
        h, w = frame_bgr.shape[:2]
        if not detect and self._smooth is not None:
            self._miss = 0
            return tuple(int(v) for v in np.round(self._smooth))

        detected = self._detect_yunet(frame_bgr) if detect else None

        if detected is None:
            raw = engine_rbox if engine_rbox is not None else engine_box
            # If both exist, lightly blend sticky + raw for less lag/jitter
            if engine_rbox is not None and engine_box is not None:
                a = self.engine_box_to_xyxy(engine_rbox, w, h)
                b = self.engine_box_to_xyxy(engine_box, w, h)
                if a is not None and b is not None:
                    detected = 0.65 * a + 0.35 * b
                else:
                    detected = a if a is not None else b
            elif raw is not None:
                detected = self.engine_box_to_xyxy(raw, w, h)

            if detected is not None and mirrored:
                x1, y1, x2, y2 = detected
                detected = np.array([w - 1 - x2, y1, w - 1 - x1, y2], dtype=np.float64)
            if detected is not None:
                detected = self._expand(detected[0], detected[1], detected[2], detected[3], w, h)

        if detected is None:
            self._miss += 1
            self.last_raw = None
            if self._smooth is not None and self._miss <= self.hold_frames:
                return tuple(int(v) for v in np.round(self._smooth))
            self._smooth = None
            return None

        self._miss = 0
        self.last_raw = tuple(int(v) for v in np.round(detected))
        return self._blend(detected)

    def reset(self) -> None:
        """Clear smoother state."""
        self._smooth = None
        self.last_raw = None
        self._miss = 0
