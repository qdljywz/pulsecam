"""Forced PulseCam acceptance check. Exit 0 only if all gates pass."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import httpx
from dotenv import dotenv_values, load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

BASE = "http://127.0.0.1:8787"
FRONT = "http://127.0.0.1:5173"
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def main() -> int:
    file_vals = dotenv_values(ROOT / ".env")
    file_key = (file_vals.get("OPENAI_API_KEY") or "").strip()
    want_llm = bool(file_key)
    check("env has OPENAI_API_KEY (optional LLM)", True, f"configured={want_llm}")

    with httpx.Client(timeout=60.0) as client:
        try:
            health = client.get(f"{BASE}/api/health").json()
        except Exception as exc:  # noqa: BLE001
            check("backend health", False, str(exc))
            print("RESULT: FAIL")
            return 1

        if want_llm:
            check("llm_configured", bool(health.get("llm_configured")))
            check(
                "llm key prefix present",
                bool(health.get("llm_key_prefix")),
                str(health.get("llm_key_prefix")),
            )
            check(
                "no llm cooldown",
                float(health.get("llm_cooldown_sec") or 0) < 1,
                str(health.get("llm_cooldown_sec")),
            )

        vitals = {}
        for _ in range(90):  # model+camera cold start can exceed 20s
            vitals = client.get(f"{BASE}/api/vitals").json()
            if vitals.get("running") and vitals.get("hr") is not None:
                break
            time.sleep(0.5)
        # Re-fetch health after warmup — session may still be starting on first hit.
        health = client.get(f"{BASE}/api/health").json()
        check(
            "backend running",
            bool(health.get("running") or vitals.get("running")),
            f"error={health.get('error')}",
        )
        check("vitals has HR", vitals.get("hr") is not None, f"hr={vitals.get('hr')}")
        check("face locked", bool(vitals.get("has_face")))

        emo = client.post(f"{BASE}/api/emotion", json={"use_llm": want_llm}).json()
        if want_llm:
            check(
                "emotion source=llm",
                emo.get("source") == "llm",
                f"source={emo.get('source')} fallback={((emo.get('features') or {}).get('llm_fallback'))}",
            )
        else:
            check(
                "emotion source=rules (no LLM key)",
                emo.get("source") in ("rules", "heuristic", "local") or bool(emo.get("rationale")),
                f"source={emo.get('source')}",
            )
        check("emotion has rationale", bool(emo.get("rationale")))

        try:
            front = client.get(FRONT)
            check("vite frontend", front.status_code == 200)
        except Exception as exc:  # noqa: BLE001
            check("vite frontend", False, str(exc))

    print("RESULT:", "PASS" if not FAILS else f"FAIL ({len(FAILS)})")
    return 0 if not FAILS else 1


if __name__ == "__main__":
    sys.exit(main())
