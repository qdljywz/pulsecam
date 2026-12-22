"""
Display-side behavior proxies from face-box motion (HUD only).

Uses unsmoothed boxes when available so MOVE/PRES react quickly.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import numpy as np

Xyxy = Tuple[int, int, int, int]


@dataclass
class BehaviorSnapshot:
    gaze_x: float
    gaze_y: float
    gaze_label: str
    motion: float
    motion_label: str
    presence: float
    attention: float
    expression: str


class BehaviorTracker:
    def __init__(self) -> None:
        # Short windows → snappier HUD
        self._face_flags: Deque[int] = deque(maxlen=12)  # ~1–2s at capture rate
        self._expression = "—"
        self._base_x: Optional[float] = None
        self._base_y: Optional[float] = None
        self._base_n = 0
        self._prev_c: Optional[tuple[float, float, float]] = None  # t, cx, cy
        self._motion_ema = 0.0

    def set_expression(self, label: Optional[str]) -> None:
        self._expression = (label or "—").strip() or "—"

    def update(
        self,
        frame_shape: tuple[int, ...],
        face_xyxy: Optional[Xyxy],
        now: float,
    ) -> BehaviorSnapshot:
        h, w = int(frame_shape[0]), int(frame_shape[1])
        has = face_xyxy is not None and w > 1 and h > 1
        self._face_flags.append(1 if has else 0)

        gaze_x = gaze_y = 0.0
        instant_motion = 0.0

        if has and face_xyxy is not None:
            x1, y1, x2, y2 = face_xyxy
            cx = 0.5 * (x1 + x2) / max(w, 1)
            cy = 0.5 * (y1 + y2) / max(h, 1)

            if self._base_x is None:
                self._base_x, self._base_y = cx, cy
                self._base_n = 1
            elif self._base_n < 15:
                a = 0.4
                self._base_x = (1 - a) * self._base_x + a * cx
                self._base_y = (1 - a) * float(self._base_y) + a * cy
                self._base_n += 1
            else:
                a = 0.03
                self._base_x = (1 - a) * self._base_x + a * cx
                self._base_y = (1 - a) * float(self._base_y) + a * cy

            gaze_x = float(np.clip((cx - float(self._base_x)) * 6.0, -1.0, 1.0))
            gaze_y = float(np.clip((cy - float(self._base_y)) * 6.0, -1.0, 1.0))

            # Frame-to-frame speed (normalized face-widths per second)
            if self._prev_c is not None:
                dt = max(now - self._prev_c[0], 1e-3)
                dist = float(np.hypot(cx - self._prev_c[1], cy - self._prev_c[2]))
                # ~0.08 norm / sec ≈ clear head move; scale up for HUD
                instant_motion = float(np.clip(dist / dt / 0.08, 0.0, 1.0))
            self._prev_c = (now, cx, cy)
        else:
            self._prev_c = None
            if sum(self._face_flags) == 0:
                self._base_x = self._base_y = None
                self._base_n = 0
                self._motion_ema = 0.0

        # Fast attack, slower decay — feels live when you move, settles when still
        if instant_motion >= self._motion_ema:
            self._motion_ema = 0.55 * self._motion_ema + 0.45 * instant_motion
        else:
            self._motion_ema = 0.82 * self._motion_ema + 0.18 * instant_motion
        motion = float(np.clip(self._motion_ema, 0.0, 1.0))

        # Presence: recent hit rate (short window)
        presence = float(np.mean(self._face_flags)) if self._face_flags else 0.0
        center_pen = abs(gaze_x) * 0.35 + abs(gaze_y) * 0.35
        attention = float(
            np.clip(presence * (1.0 - 0.7 * motion) * (1.0 - center_pen), 0.0, 1.0)
        )

        return BehaviorSnapshot(
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            gaze_label=self._gaze_label(gaze_x, gaze_y, has),
            motion=motion,
            motion_label=self._motion_label(motion, has),
            presence=presence,
            attention=attention,
            expression=self._expression if has else "—",
        )

    @staticmethod
    def _gaze_label(gx: float, gy: float, has: bool) -> str:
        if not has:
            return "无脸"
        thr = 0.12
        parts: list[str] = []
        if gy < -thr:
            parts.append("上")
        elif gy > thr:
            parts.append("下")
        if gx < -thr:
            parts.append("左")
        elif gx > thr:
            parts.append("右")
        return "居中" if not parts else "偏" + "".join(parts)

    @staticmethod
    def _motion_label(motion: float, has: bool) -> str:
        if not has:
            return "—"
        if motion < 0.12:
            return "静止"
        if motion < 0.35:
            return "轻动"
        return "活跃"
