"""One-shot probe for Volcengine Ark chat auth (does not print the full key)."""
from __future__ import annotations

import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

key = os.getenv("OPENAI_API_KEY", "").strip()
base = os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/")
model = os.getenv("PULSECAM_LLM_MODEL", "").strip()
for suffix in ("/chat/completions", "/completions"):
    if base.endswith(suffix):
        base = base[: -len(suffix)].rstrip("/")

print(f"key_len={len(key)} prefix={key[:8]}… suffix=…{key[-6:]}")
print(f"base={base}")
print(f"model={model}")

url = f"{base}/chat/completions"
payload = {
    "model": model,
    "temperature": 0.2,
    "max_tokens": 64,
    "messages": [
        {"role": "user", "content": '只返回 JSON：{"ok":true}'},
    ],
}

headers = {
    "Authorization": f"Bearer {key}",
    "Content-Type": "application/json",
}
with httpx.Client(timeout=25.0) as client:
    resp = client.post(url, headers=headers, json=payload)
    print(f"status={resp.status_code}")
    print(resp.text[:800])
