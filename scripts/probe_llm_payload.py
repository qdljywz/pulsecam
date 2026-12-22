from __future__ import annotations

import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)

key = os.getenv("OPENAI_API_KEY", "").strip()
base = os.getenv("OPENAI_BASE_URL", "").rstrip("/")
model = os.getenv("PULSECAM_LLM_MODEL", "")
headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
msgs = [
    {
        "role": "system",
        "content": '返回 JSON：{"label":"focused","confidence":0.6,"rationale":"测试"}',
    },
    {"role": "user", "content": '{"hr":72}'},
]

with httpx.Client(timeout=30.0) as client:
    r1 = client.post(
        f"{base}/chat/completions",
        headers=headers,
        json={
            "model": model,
            "temperature": 0.4,
            "messages": msgs,
            "response_format": {"type": "json_object"},
        },
    )
    print("with_rf", r1.status_code)
    print(r1.text[:700])
    print("---")
    r2 = client.post(
        f"{base}/chat/completions",
        headers=headers,
        json={"model": model, "temperature": 0.4, "messages": msgs},
    )
    print("no_rf", r2.status_code)
    print(r2.text[:700])
