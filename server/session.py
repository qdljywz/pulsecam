"""
PulseCam rPPG capture session shared by HTTP/WebSocket endpoints.
"""

from __future__ import annotations

import collections
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Deque, Optional

import sys
from pathlib import Path

import cv2
import numpy as np
from server.beauty import beautify_frame
from server.behavior import BehaviorTracker
from server.model_loader import DEFAULT_ID, create_model, display_model_name

# Reuse display-side ROI tracker from demos/
_DEMOS = Path(__file__).resolve().parents[1] / "demos"
if str(_DEMOS) not in sys.path:
    sys.path.insert(0, str(_DEMOS))
try:
    from roi_tracker import DisplayRoiTracker
except Exception:  # noqa: BLE001
    DisplayRoiTracker = None  # type: ignore


@dataclass
class LiveState:
    hr: Optional[float] = None
    sqi: Optional[float] = None
    hrv_bpm: Optional[float] = None
    latency_ms: Optional[float] = None
    fps: float = 0.0
    bvp: list[float] = field(default_factory=list)
    has_face: bool = False
    frame_jpeg: Optional[bytes] = None
    running: bool = False
    error: Optional[str] = None
    model_name: str = DEFAULT_ID
    # Behavior / presence proxies (display-only)
    gaze_x: float = 0.0
    gaze_y: float = 0.0
    gaze_label: str = "—"
    motion: float = 0.0
    motion_label: str = "—"
    presence: float = 0.0
    attention: float = 0.0
    expression: str = "—"


class RppgSession:
    """Background thread wrapping PulseCam-HR webcam preview."""

    def __init__(
        self,
        camera: int = 0,
        model_name: str = DEFAULT_ID,
        mirror: bool = True,
        beauty: bool = True,
        beauty_strength: float = 0.7,
    ) -> None:
        self.camera = camera
        self.model_name = display_model_name(model_name)
        self.mirror = mirror
        self.beauty = beauty
        self.beauty_strength = float(beauty_strength)
        self.state = LiveState(model_name=self.model_name)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._bvp: Deque[float] = collections.deque(maxlen=160)
        self._roi = DisplayRoiTracker(auto_download=False) if DisplayRoiTracker else None
        self._behavior = BehaviorTracker()
        self._model_key = model_name  # raw env value for loader

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="pulsecam-rppg", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None
        with self._lock:
            self.state.running = False

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            s = self.state
            return {
                "hr": s.hr,
                "sqi": s.sqi,
                "hrv_bpm": s.hrv_bpm,
                "latency_ms": s.latency_ms,
                "fps": s.fps,
                "bvp": list(s.bvp),
                "has_face": s.has_face,
                "running": s.running,
                "error": s.error,
                "model": s.model_name,
                "gaze_x": s.gaze_x,
                "gaze_y": s.gaze_y,
                "gaze_label": s.gaze_label,
                "motion": s.motion,
                "motion_label": s.motion_label,
                "presence": s.presence,
                "attention": s.attention,
                "expression": s.expression,
                "ts": time.time(),
            }

    def set_expression(self, label: Optional[str]) -> None:
        """Sync mood/expression label from emotion layer into behavior snapshot."""
        self._behavior.set_expression(label)
        with self._lock:
            self.state.expression = (label or "—").strip() or "—"

    def jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self.state.frame_jpeg

    def _run(self) -> None:
        try:
            model = create_model(self._model_key)
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.state.error = f"model load failed: {exc}"
            return

        last_hr = 0.0
        last_jpeg_ts = 0.0
        frame_i = 0
        fps_ts = time.time()
        fps_n = 0
        fps = 0.0
        jpeg_interval = 1.0 / 15.0  # display stream ~15 fps
        jpeg_quality = 78

        try:
            with model.video_capture(self.camera):
                with self._lock:
                    self.state.running = True
                    self.state.error = None
                for frame, box in model.preview:
                    if self._stop.is_set():
                        break

                    fps_n += 1
                    frame_i += 1
                    now = time.time()
                    if now - fps_ts >= 0.5:
                        fps = fps_n / (now - fps_ts)
                        fps_ts = now
                        fps_n = 0

                    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    if self.mirror:
                        frame_bgr = cv2.flip(frame_bgr, 1)

                    has_face = box is not None
                    # YuNet every 3rd frame; reuse EMA box otherwise (major CPU saver)
                    xyxy = None
                    if self._roi is not None:
                        try:
                            engine_rbox = getattr(model, "rbox", None)
                            xyxy = self._roi.update(
                                frame_bgr,
                                engine_box=box,
                                engine_rbox=engine_rbox,
                                mirrored=self.mirror,
                                detect=(frame_i % 3 == 0),
                            )
                        except Exception:
                            xyxy = None
                    # Fallback engine box → xyxy for overlay / beauty
                    if xyxy is None and has_face and box is not None:
                        try:
                            h, w = frame_bgr.shape[:2]
                            y1, y2 = int(box[0][0]), int(box[0][1])
                            x1, x2 = int(box[1][0]), int(box[1][1])
                            if self.mirror:
                                x1, x2 = w - 1 - x2, w - 1 - x1
                            x1, x2 = sorted((max(0, x1), min(w - 1, x2)))
                            y1, y2 = sorted((max(0, y1), min(h - 1, y2)))
                            xyxy = (x1, y1, x2, y2)
                        except Exception:
                            xyxy = None

                    # Display-only beautify (never fed back into rPPG)
                    if self.beauty and now - last_jpeg_ts >= jpeg_interval:
                        try:
                            frame_bgr = beautify_frame(
                                frame_bgr,
                                face_xyxy=xyxy,
                                strength=self.beauty_strength,
                            )
                        except Exception as exc:  # noqa: BLE001
                            # Surface once so silent failures are visible in HUD footer
                            with self._lock:
                                if not self.state.error:
                                    self.state.error = f"beauty failed: {exc}"

                    if xyxy is not None:
                        x1, y1, x2, y2 = xyxy
                        cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (60, 220, 220), 2)
                        has_face = True

                    # Prefer unsmoothed box for MOVE/PRES so EMA HUD box does not hide motion
                    motion_box = None
                    if self._roi is not None:
                        motion_box = getattr(self._roi, "last_raw", None) or xyxy
                    else:
                        motion_box = xyxy
                    beh = self._behavior.update(frame_bgr.shape, motion_box, now)
                    with self._lock:
                        self.state.gaze_x = beh.gaze_x
                        self.state.gaze_y = beh.gaze_y
                        self.state.gaze_label = beh.gaze_label
                        self.state.motion = beh.motion
                        self.state.motion_label = beh.motion_label
                        self.state.presence = beh.presence
                        self.state.attention = beh.attention
                        self.state.expression = beh.expression

                    if now - last_hr >= 1.0:
                        result = model.hr(start=-10) or {}
                        hr = result.get("hr")
                        sqi = result.get("SQI")
                        latency = result.get("latency")
                        hrv = result.get("hrv") or {}
                        hrv_bpm = hrv.get("bpm") if isinstance(hrv, dict) else None
                        try:
                            wave, _ = model.bvp(start=-8)
                            if wave is not None and len(wave):
                                step = max(1, len(wave) // 64)
                                self._bvp.clear()
                                self._bvp.extend(float(v) for v in wave[::step][:64])
                        except Exception:
                            pass
                        with self._lock:
                            if hr is not None:
                                self.state.hr = float(hr)
                            if sqi is not None:
                                self.state.sqi = float(sqi)
                            if hrv_bpm is not None:
                                self.state.hrv_bpm = float(hrv_bpm)
                            if latency is not None:
                                self.state.latency_ms = float(latency) * 1000.0
                            self.state.bvp = list(self._bvp)
                        last_hr = now

                    # Encode MJPEG less often than the capture loop runs
                    jpeg = None
                    if now - last_jpeg_ts >= jpeg_interval:
                        ok, buf = cv2.imencode(
                            ".jpg",
                            frame_bgr,
                            [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
                        )
                        jpeg = buf.tobytes() if ok else None
                        last_jpeg_ts = now
                    with self._lock:
                        self.state.fps = fps
                        self.state.has_face = has_face
                        if jpeg is not None:
                            self.state.frame_jpeg = jpeg
                        self.state.running = True
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                self.state.error = str(exc)
                self.state.running = False
        finally:
            try:
                model.stop()
            except Exception:
                pass
            with self._lock:
                self.state.running = False
