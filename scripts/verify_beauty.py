"""Forced check: beauty must be visible AND must not destroy sharpness."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server.beauty import (  # noqa: E402
    beautify_frame,
    beauty_effect_score,
    beauty_sharpness_ratio,
)

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def synthetic_face(h: int = 240, w: int = 200) -> np.ndarray:
    """Noisy skin-like patch so polish must move pixels without mush."""
    rng = np.random.default_rng(0)
    base = np.full((h, w, 3), (90, 140, 190), dtype=np.uint8)
    noise = rng.integers(-40, 40, size=(h, w, 3), dtype=np.int16)
    img = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    speck = rng.integers(0, 255, size=(h, w), dtype=np.uint8)
    speck = cv2.threshold(speck, 230, 40, cv2.THRESH_BINARY)[1]
    img = cv2.add(img, cv2.cvtColor(speck, cv2.COLOR_GRAY2BGR))
    # Sharp edge so Laplacian has something to measure
    cv2.rectangle(img, (40, 50), (160, 190), (70, 110, 160), 2)
    cv2.circle(img, (100, 100), 18, (40, 40, 40), 2)
    return img


def grab_stream_frame(url: str = "http://127.0.0.1:8787/api/stream") -> np.ndarray | None:
    import time
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=15) as resp:
            buf = b""
            t0 = time.time()
            while time.time() - t0 < 12:
                chunk = resp.read(8192)
                if not chunk:
                    break
                buf += chunk
                a, b = buf.find(b"\xff\xd8"), buf.find(b"\xff\xd9")
                if a >= 0 and b > a:
                    arr = np.frombuffer(buf[a : b + 2], dtype=np.uint8)
                    return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] stream grab failed: {exc}")
    return None


def main() -> int:
    strength = 0.7
    face = synthetic_face()
    box = (10, 10, 190, 230)
    score = beauty_effect_score(face, face_xyxy=box, strength=strength)
    check("synthetic MAE delta >= 6", score >= 6.0, f"mae={score:.2f}")
    check("synthetic MAE delta <= 35 (not mush)", score <= 35.0, f"mae={score:.2f}")

    sharp = beauty_sharpness_ratio(face, face_xyxy=box, strength=strength)
    check("synthetic sharpness retained >= 0.45", sharp >= 0.45, f"ratio={sharp:.3f}")

    out = beautify_frame(face, face_xyxy=box, strength=strength)
    center = out[80:160, 60:140].astype(np.float32)
    src = face[80:160, 60:140].astype(np.float32)
    bright_delta = float(center.mean() - src.mean())
    check("center got brighter (>= 6)", bright_delta > 6.0, f"delta={bright_delta:.2f}")

    try:
        health = httpx.get("http://127.0.0.1:8787/api/health", timeout=5).json()
        check("beauty enabled in health", bool(health.get("beauty")), str(health.get("beauty")))
        check(
            "beauty_strength in [0.55, 0.85]",
            0.55 <= float(health.get("beauty_strength") or 0) <= 0.85,
            str(health.get("beauty_strength")),
        )
    except Exception as exc:  # noqa: BLE001
        check("backend health reachable", False, str(exc))

    live = grab_stream_frame()
    if live is None:
        check("live stream frame", False, "no jpeg")
    else:
        h, w = live.shape[:2]
        box_l = (int(w * 0.25), int(h * 0.1), int(w * 0.75), int(h * 0.9))
        a = beautify_frame(live, face_xyxy=box_l, strength=0.0)
        b = beautify_frame(live, face_xyxy=box_l, strength=strength)
        live_score = float(np.mean(np.abs(a.astype(np.float32) - b.astype(np.float32))))
        check("live polish MAE >= 4", live_score >= 4.0, f"mae={live_score:.2f}")
        check("live polish MAE <= 30", live_score <= 30.0, f"mae={live_score:.2f}")
        live_sharp = beauty_sharpness_ratio(live, face_xyxy=box_l, strength=strength)
        check("live sharpness retained >= 0.4", live_sharp >= 0.4, f"ratio={live_sharp:.3f}")

        strip = np.hstack([live, b])
        # label bars
        cv2.putText(strip, "LIVE", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(
            strip,
            "LIVE+polish",
            (w + 12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )
        out_path = ROOT / ".tmp_beauty_check.jpg"
        cv2.imwrite(str(out_path), strip, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        print(f"[INFO] wrote compare strip → {out_path}")

    print("RESULT:", "PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
