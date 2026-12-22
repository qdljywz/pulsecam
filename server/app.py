"""
PulseCam FastAPI backend: MJPEG stream + WebSocket vitals + emotion API.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from server.emotion import EmotionEngine
from server.model_loader import DEFAULT_ID
from server.session import RppgSession

ROOT = Path(__file__).resolve().parents[1]
# override=True: Windows/Cursor often already has OPENAI_API_KEY=sk-... in the
# process env; without override, the Ark key in .env is silently ignored → 401.
load_dotenv(ROOT / ".env", override=True)
WEB_DIST = ROOT / "web" / "dist"

session = RppgSession(
    camera=int(os.getenv("PULSECAM_CAMERA", "0")),
    model_name=os.getenv("PULSECAM_MODEL", DEFAULT_ID),
    mirror=os.getenv("PULSECAM_MIRROR", "1") != "0",
    beauty=os.getenv("PULSECAM_BEAUTY", "1") != "0",
    beauty_strength=float(os.getenv("PULSECAM_BEAUTY_STRENGTH", "0.7")),
)
emotion_engine = EmotionEngine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    session.start()
    yield
    session.stop()


app = FastAPI(title="PulseCam", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class EmotionRequest(BaseModel):
    use_llm: bool = True


@app.get("/api/health")
def health():
    snap = session.snapshot()
    return {
        "ok": True,
        "project": "PulseCam",
        "running": snap["running"],
        "error": snap["error"],
        "llm_configured": bool(os.getenv("OPENAI_API_KEY")),
        "beauty": session.beauty,
        "beauty_strength": session.beauty_strength,
        **emotion_engine.status(),
    }


@app.get("/api/vitals")
def vitals():
    return session.snapshot()


@app.post("/api/emotion")
async def emotion(body: EmotionRequest):
    snap = session.snapshot()
    return await emotion_engine.infer(
        hr=snap.get("hr"),
        sqi=snap.get("sqi"),
        hrv_bpm=snap.get("hrv_bpm"),
        use_llm=body.use_llm,
    )


def _trim_bvp(snap: dict) -> dict:
    """Keep websocket payloads small so the React HUD stays responsive."""
    bvp = snap.get("bvp") or []
    if len(bvp) > 64:
        step = max(1, len(bvp) // 64)
        snap = {**snap, "bvp": bvp[::step][:64]}
    return snap


@app.get("/api/stream")
def stream():
    """MJPEG multipart stream for <img src>."""

    def gen():
        import time

        last = b""
        while True:
            jpeg = session.jpeg()
            if jpeg and jpeg is not last:
                last = jpeg
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                )
            # ~12 fps over the proxy is enough for HUD; lowers Vite/browser cost
            time.sleep(0.08)

    return StreamingResponse(
        gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/live")
async def ws_live(ws: WebSocket, use_llm: bool = Query(default=True)):
    await ws.accept()
    try:
        while True:
            snap = _trim_bvp(session.snapshot())
            # Never await LLM here — that was freezing the whole HUD.
            emo = emotion_engine.snapshot(
                hr=snap.get("hr"),
                sqi=snap.get("sqi"),
                hrv_bpm=snap.get("hrv_bpm"),
                use_llm=use_llm,
            )
            session.set_expression(emo.get("label"))
            snap = _trim_bvp(session.snapshot())
            await ws.send_json({"type": "live", "vitals": snap, "emotion": emo})
            if emotion_engine.should_refresh_llm(use_llm):
                asyncio.create_task(
                    emotion_engine.refresh_llm(
                        hr=snap.get("hr"),
                        sqi=snap.get("sqi"),
                        hrv_bpm=snap.get("hrv_bpm"),
                    )
                )
            await asyncio.sleep(0.25)  # snappier MOVE / GAZE / PRES
    except WebSocketDisconnect:
        return


if WEB_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIST), html=True), name="web")
else:

    @app.get("/")
    def index_fallback():
        return HTMLResponse(
            "<h1>PulseCam</h1><p>Frontend not built yet. Run <code>cd web && npm install && npm run build</code> "
            "or start Vite dev server on :5173.</p>"
        )


def main() -> None:
    import uvicorn

    uvicorn.run(
        "server.app:app",
        host=os.getenv("PULSECAM_HOST", "127.0.0.1"),
        port=int(os.getenv("PULSECAM_PORT", "8787")),
        reload=False,
    )


if __name__ == "__main__":
    main()
