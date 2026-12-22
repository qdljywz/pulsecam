#!/usr/bin/env python3
"""
PulseCam ? ???? rPPG ?????

??:
    .\\.venv\\Scripts\\python.exe demos\\process_video.py --video path\\to\\face.mp4
    .\\.venv\\Scripts\\python.exe demos\\process_video.py --video path\\to\\face.mp4 --model PulseCam-HR-v1

????????????????????????? NOTICE.md?
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.model_loader import create_model, display_model_name  # noqa: E402


def parse_args() -> argparse.Namespace:
    """????????"""
    parser = argparse.ArgumentParser(description="PulseCam offline video rPPG heart-rate demo")
    parser.add_argument("--video", type=str, required=True, help="??????")
    parser.add_argument(
        "--model",
        type=str,
        default="PulseCam-HR-v1",
        help="Model id (default PulseCam-HR-v1)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="? JSON ???????? HRV ????????",
    )
    return parser.parse_args()


def main() -> None:
    """?????????????"""
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.is_file():
        raise FileNotFoundError(f"???????: {video_path}")

    print(f"PulseCam | model={display_model_name(args.model)}", flush=True)
    print(f"video={video_path}", flush=True)
    print("Disclaimer: demo only, not for medical use.", flush=True)

    model = create_model(args.model)
    results = model.process_video(str(video_path))

    if args.json:
        printable = {}
        for key, value in results.items():
            try:
                json.dumps(value)
                printable[key] = value
            except TypeError:
                printable[key] = str(value)
        print(json.dumps(printable, ensure_ascii=False, indent=2))
        return

    hr = results.get("hr")
    sqi = results.get("SQI")
    if hr is not None:
        print(f"Estimated HR: {float(hr):.2f} BPM")
    else:
        print("??????????????????????????")

    if sqi is not None:
        print(f"SQI: {float(sqi):.3f} (0~1, higher is better)")

    hrv = results.get("hrv")
    if isinstance(hrv, dict) and hrv:
        print("HRV summary:")
        for key in ("bpm", "sdnn", "rmssd", "breathingrate"):
            if key in hrv and hrv[key] is not None:
                print(f"  - {key}: {hrv[key]}")


if __name__ == "__main__":
    main()
