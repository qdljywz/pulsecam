#!/usr/bin/env python3
"""
PulseCam ? ?????? rPPG ???????????????????

??:
    .\\.venv\\Scripts\\python.exe demos\\probe_webcam.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.model_loader import create_model, display_model_name  # noqa: E402


def main() -> int:
    """????????????????"""
    parser = argparse.ArgumentParser(description="PulseCam headless webcam rPPG probe")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=25.0)
    parser.add_argument("--model", type=str, default="PulseCam-HR-v1")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"FAIL: cannot open camera index={args.camera}", flush=True)
        return 1
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        print("FAIL: camera opened but no frame", flush=True)
        return 1
    h, w = frame.shape[:2]
    print(f"camera OK: {w}x{h}", flush=True)

    print(f"loading model {display_model_name(args.model)} ...", flush=True)
    model = create_model(args.model)
    print("model ready, capturing (face the camera)...", flush=True)

    samples = []
    last_hr_time = 0.0
    start = time.time()
    frames = 0

    with model.video_capture(args.camera):
        for frame, box in model.preview:
            frames += 1
            now = time.time()
            elapsed = now - start
            if now - last_hr_time >= 1.0:
                result = model.hr(start=-10)
                hr = None
                sqi = None
                if result and result.get("hr") is not None:
                    hr = float(result["hr"])
                    sqi = result.get("SQI")
                    samples.append(hr)
                box_txt = "face" if box is not None else "no-face"
                hr_txt = f"{hr:.1f} BPM" if hr is not None else "n/a"
                sqi_txt = f", SQI={float(sqi):.2f}" if sqi is not None else ""
                print(
                    f"t={elapsed:5.1f}s frames={frames:4d} {box_txt} HR={hr_txt}{sqi_txt}",
                    flush=True,
                )
                last_hr_time = now

            if elapsed >= args.seconds:
                break

    print("--- summary ---", flush=True)
    print(f"frames: {frames}", flush=True)
    if samples:
        print(
            f"HR samples: {len(samples)}, "
            f"last={samples[-1]:.1f}, "
            f"mean={sum(samples)/len(samples):.1f}, "
            f"range={min(samples):.1f}~{max(samples):.1f} BPM",
            flush=True,
        )
        print("RESULT: PASS", flush=True)
        return 0

    print("no valid HR (face/light/buffer?)", flush=True)
    print("RESULT: NO_HR", flush=True)
    return 2


if __name__ == "__main__":
    sys.exit(main())
