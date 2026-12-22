#!/usr/bin/env python3
"""
PulseCam — 实时摄像头 rPPG 心率演示 + 科技感 HUD。

用法:
    .\\.venv\\Scripts\\python.exe demos\\realtime_webcam.py
    .\\.venv\\Scripts\\python.exe demos\\realtime_webcam.py --camera 0 --no-mirror

按 q 退出。仅供演示，非医疗用途。第三方引擎与权属见仓库根目录 NOTICE.md。

ROI 说明:
    HUD 人脸框由显示层独立跟踪（Haar + EMA），与推理引擎内部框解耦，
    减轻「粘滞滞后」和「每帧乱跳」两种飘移。
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
from pathlib import Path

import cv2

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hud import render_hud  # noqa: E402
from roi_tracker import DisplayRoiTracker  # noqa: E402
from server.model_loader import create_model, display_model_name  # noqa: E402


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="PulseCam webcam realtime rPPG demo with HUD")
    parser.add_argument("--camera", type=int, default=0, help="摄像头索引，默认 0")
    parser.add_argument(
        "--model",
        type=str,
        default="PulseCam-HR-v1",
        help="模型 ID，默认 PulseCam-HR-v1；也可传 open-rppg 预设如 ME-flow.rlap",
    )
    parser.add_argument(
        "--hr-interval",
        type=float,
        default=0.8,
        help="心率与波形刷新间隔（秒）",
    )
    parser.add_argument(
        "--mirror",
        action="store_true",
        default=True,
        help="水平镜像预览（自拍习惯，默认开）",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="关闭镜像预览",
    )
    return parser.parse_args()


def main() -> None:
    """打开摄像头并叠加科技感 HUD。"""
    args = parse_args()
    mirror = not args.no_mirror

    model = create_model(args.model)
    roi = DisplayRoiTracker(alpha=0.28, hold_frames=20, expand=0.12)

    print(f"PulseCam | model={display_model_name(args.model)}", flush=True)
    print(f"mirror={'on' if mirror else 'off'}  (use --no-mirror to disable)", flush=True)
    print("Tip: face the camera, steady light; press q to quit.", flush=True)
    print("Disclaimer: demo only, not for medical use.", flush=True)

    current_hr = None
    current_sqi = None
    current_latency_ms = None
    current_hrv_bpm = None
    bvp_tail = collections.deque(maxlen=180)
    last_process_time = 0.0
    fps = 0.0
    fps_ts = time.time()
    fps_frames = 0

    print(f"ROI backend: {roi.backend}", flush=True)

    with model.video_capture(args.camera):
        for frame, engine_box in model.preview:
            fps_frames += 1
            now = time.time()
            if now - fps_ts >= 0.5:
                fps = fps_frames / (now - fps_ts)
                fps_ts = now
                fps_frames = 0

            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            if mirror:
                frame_bgr = cv2.flip(frame_bgr, 1)

            engine_rbox = getattr(model, "rbox", None)
            xyxy = roi.update(
                frame_bgr,
                engine_box=engine_box,
                engine_rbox=engine_rbox,
                mirrored=mirror,
            )

            if now - last_process_time >= args.hr_interval:
                result = model.hr(start=-10)
                if result:
                    if result.get("hr") is not None:
                        current_hr = float(result["hr"])
                    if result.get("SQI") is not None:
                        current_sqi = float(result["SQI"])
                    if result.get("latency") is not None:
                        current_latency_ms = float(result["latency"]) * 1000.0
                    hrv = result.get("hrv") or {}
                    if isinstance(hrv, dict) and hrv.get("bpm") is not None:
                        current_hrv_bpm = float(hrv["bpm"])
                    print(
                        f"HR={current_hr if current_hr is not None else float('nan'):.1f} "
                        f"SQI={current_sqi if current_sqi is not None else float('nan'):.2f} "
                        f"ROI={'yes' if xyxy else 'no'}",
                        flush=True,
                    )
                try:
                    wave, _ = model.bvp(start=-8)
                    if wave is not None and len(wave):
                        step = max(1, len(wave) // 160)
                        bvp_tail.clear()
                        bvp_tail.extend(float(v) for v in wave[::step])
                except Exception:
                    pass
                last_process_time = now

            render_hud(
                frame_bgr,
                xyxy=xyxy,
                hr=current_hr,
                sqi=current_sqi,
                fps=fps,
                model_name=display_model_name(args.model),
                bvp_samples=list(bvp_tail),
                latency_ms=current_latency_ms,
                hrv_bpm=current_hrv_bpm,
            )

            cv2.imshow("PulseCam Monitor", frame_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()
    try:
        model.stop()
    except Exception:
        pass


if __name__ == "__main__":
    main()
