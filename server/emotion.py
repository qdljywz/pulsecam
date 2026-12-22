"""
PulseCam emotion layer: rule-based features + optional LLM narration.

This is an interpretive demo layer — NOT clinical emotion recognition.
LLM calls are never on the WebSocket hot path — they refresh in the background.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Deque, Optional

import httpx


@dataclass
class EmotionResult:
    label: str
    confidence: float
    rationale: str
    source: str  # "rules" | "llm"
    features: dict[str, Any]
    disclaimer: str = (
        "演示向情绪解读，基于 rPPG 生理代理指标，不能等同真实情绪识别或医疗结论。"
    )


class EmotionEngine:
    """Maintain short HR history and produce emotion-style labels."""

    @staticmethod
    def _normalize_base_url(raw: str) -> str:
        """Accept either .../v3 or a full .../chat/completions URL."""
        url = (raw or "https://api.openai.com/v1").strip().rstrip("/")
        for suffix in ("/chat/completions", "/completions"):
            if url.endswith(suffix):
                url = url[: -len(suffix)].rstrip("/")
                break
        return url

    def __init__(self) -> None:
        self._hr_hist: Deque[tuple[float, float]] = deque(maxlen=40)
        self._last_llm_ts = 0.0
        self._last_llm: Optional[EmotionResult] = None
        self._llm_busy = False
        self._cooldown_until = 0.0
        self._fallback_hint: Optional[str] = None
        self.llm_interval_sec = float(os.getenv("PULSECAM_LLM_INTERVAL", "12"))
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = self._normalize_base_url(
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        )
        self.model = os.getenv("PULSECAM_LLM_MODEL", "gpt-4o-mini")
        self.model_alias = os.getenv("PULSECAM_LLM_ALIAS", "").strip() or self.model
        # Kimi on Ark only accepts temperature=1; keep configurable for other providers.
        self.temperature = float(os.getenv("PULSECAM_LLM_TEMPERATURE", "1"))

    def reload_env(self) -> None:
        """Pick up .env changes after user edits the key (call on process restart)."""
        self.api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = self._normalize_base_url(
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        )
        self.model = os.getenv("PULSECAM_LLM_MODEL", "gpt-4o-mini")
        self.model_alias = os.getenv("PULSECAM_LLM_ALIAS", "").strip() or self.model
        self.llm_interval_sec = float(os.getenv("PULSECAM_LLM_INTERVAL", "12"))
        self.temperature = float(os.getenv("PULSECAM_LLM_TEMPERATURE", "1"))

    def observe(self, hr: Optional[float], sqi: Optional[float]) -> None:
        """Push latest vitals into history."""
        if hr is None:
            return
        self._hr_hist.append((time.time(), float(hr)))

    def _features(self, hr: Optional[float], sqi: Optional[float], hrv_bpm: Optional[float]) -> dict[str, Any]:
        hrs = [v for _, v in self._hr_hist]
        trend = 0.0
        if len(hrs) >= 4:
            trend = sum(hrs[-3:]) / 3 - sum(hrs[:3]) / 3
        volatility = 0.0
        if len(hrs) >= 3:
            mean = sum(hrs) / len(hrs)
            volatility = (sum((x - mean) ** 2 for x in hrs) / len(hrs)) ** 0.5
        return {
            "hr": hr,
            "sqi": sqi,
            "hrv_bpm": hrv_bpm,
            "hr_trend_bpm": round(trend, 2),
            "hr_volatility": round(volatility, 2),
            "samples": len(hrs),
        }

    def rules_infer(self, features: dict[str, Any]) -> EmotionResult:
        """Map physiological proxies to a coarse affective label."""
        hr = features.get("hr")
        sqi = features.get("sqi")
        trend = float(features.get("hr_trend_bpm") or 0)
        vol = float(features.get("hr_volatility") or 0)

        if hr is None:
            return EmotionResult(
                label="unknown",
                confidence=0.2,
                rationale="等待信号",
                source="rules",
                features=features,
            )

        if sqi is not None and sqi < 0.25:
            return EmotionResult(
                label="uncertain",
                confidence=0.35,
                rationale=f"信号弱 SQI={sqi:.2f}",
                source="rules",
                features=features,
            )

        if hr >= 95 or (hr >= 85 and trend > 4):
            label, conf = "aroused", 0.62
            why = f"偏激动 HR={hr:.0f}"
        elif hr <= 58 and vol < 3 and (sqi or 0) >= 0.45:
            label, conf = "calm", 0.66
            why = f"偏平静 HR={hr:.0f}"
        elif vol >= 6 or abs(trend) >= 8:
            label, conf = "fluctuating", 0.55
            why = f"波动中 σ={vol:.0f}"
        elif 60 <= hr <= 80 and (sqi or 0) >= 0.4:
            label, conf = "focused", 0.58
            why = f"较专注 HR={hr:.0f}"
        else:
            label, conf = "neutral", 0.5
            why = f"中性 HR={hr:.0f}"

        return EmotionResult(
            label=label,
            confidence=conf,
            rationale=why,
            source="rules",
            features=features,
        )

    def snapshot(
        self,
        hr: Optional[float],
        sqi: Optional[float],
        hrv_bpm: Optional[float] = None,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """Fast path for WebSocket — never awaits the network."""
        self.observe(hr, sqi)
        features = self._features(hr, sqi, hrv_bpm)
        base = self.rules_infer(features)
        out = asdict(base)

        if use_llm and self._last_llm and self._last_llm.source == "llm":
            age = time.time() - self._last_llm_ts
            if age <= self.llm_interval_sec * 1.5:
                out["label"] = self._last_llm.label
                out["confidence"] = self._last_llm.confidence
                out["rationale"] = self._last_llm.rationale
                out["source"] = "llm"
                out["features"] = {
                    **features,
                    "llm_model": self.model_alias,
                }

        if self._fallback_hint:
            out["features"] = {
                **out.get("features", features),
                "llm_fallback": self._fallback_hint,
                "llm_model": self.model_alias,
            }
        return out

    def _has_fresh_llm(self) -> bool:
        if not self._last_llm or self._last_llm.source != "llm":
            return False
        return (time.time() - self._last_llm_ts) < self.llm_interval_sec

    def should_refresh_llm(self, use_llm: bool) -> bool:
        if not use_llm or not self.api_key:
            return False
        if self._llm_busy:
            return False
        now = time.time()
        if now < self._cooldown_until:
            return False
        # Only skip when we already have a successful LLM cache — failed
        # attempts must not block the next try for the full interval.
        if self._has_fresh_llm():
            return False
        return True

    def status(self) -> dict[str, Any]:
        """Diagnostics for /api/health forced checks."""
        return {
            "llm_configured": bool(self.api_key),
            "llm_key_prefix": (self.api_key[:8] + "…") if self.api_key else "",
            "llm_model": self.model,
            "llm_alias": self.model_alias,
            "llm_busy": self._llm_busy,
            "llm_cooldown_sec": max(0.0, round(self._cooldown_until - time.time(), 1)),
            "llm_last_source": self._last_llm.source if self._last_llm else None,
            "llm_fresh": self._has_fresh_llm(),
            "llm_fallback": self._fallback_hint,
        }

    async def refresh_llm(
        self,
        hr: Optional[float],
        sqi: Optional[float],
        hrv_bpm: Optional[float] = None,
    ) -> None:
        """Background LLM refresh; safe to fire-and-forget from the WS loop."""
        if not self.api_key or self._llm_busy:
            return
        now = time.time()
        if now < self._cooldown_until:
            return
        if self._has_fresh_llm():
            return

        self._llm_busy = True
        try:
            features = self._features(hr, sqi, hrv_bpm)
            base = self.rules_infer(features)
            await self._llm_narrate(base)
        finally:
            self._llm_busy = False

    async def _llm_narrate(self, base: EmotionResult) -> EmotionResult:
        """Call the OpenAI-compatible chat API once."""
        system = (
            "根据生理指标给一句很短的中文情绪提示（不超过20字）。"
            "不要免责声明、不要科普。返回 JSON："
            "{\"label\":\"...\",\"confidence\":0-1,\"rationale\":\"...\"}"
        )
        user = json.dumps(
            {
                "rule_label": base.label,
                "features": base.features,
                "hint": base.rationale,
            },
            ensure_ascii=False,
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload_base = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }

        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                # Skip response_format first — several Ark models reject it.
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload_base,
                )
                if resp.status_code >= 400:
                    # Include provider message in the raised error for HUD/debug.
                    detail = resp.text[:240]
                    resp.raise_for_status()
                    raise RuntimeError(detail)
                message = resp.json()["choices"][0]["message"]
                content = message.get("content") or message.get("reasoning_content") or ""
                data = self._parse_json_content(content)
                result = EmotionResult(
                    label=str(data.get("label") or base.label),
                    confidence=float(data.get("confidence") or base.confidence),
                    rationale=str(data.get("rationale") or base.rationale),
                    source="llm",
                    features={**base.features, "llm_model": self.model_alias},
                )
                self._last_llm = result
                self._last_llm_ts = time.time()
                self._fallback_hint = None
                return result
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "401" in msg:
                hint = "LLM 密钥无效或未授权（401），已回退规则引擎。"
                self._cooldown_until = time.time() + 300.0
            elif "Connect" in msg or "timeout" in msg.lower():
                hint = "LLM 网络不可达，已回退规则引擎。"
                self._cooldown_until = time.time() + 45.0
            else:
                hint = "LLM 暂不可用，已回退规则引擎。"
                self._cooldown_until = time.time() + 30.0
            self._fallback_hint = hint
            self._last_llm_ts = time.time()
            enriched = EmotionResult(
                label=base.label,
                confidence=base.confidence,
                rationale=base.rationale,
                source="rules",
                features={
                    **base.features,
                    "llm_error": msg[:180],
                    "llm_fallback": hint,
                    "llm_model": self.model_alias,
                },
            )
            self._last_llm = enriched
            return enriched

    @staticmethod
    def _parse_json_content(content: str) -> dict[str, Any]:
        """Parse model JSON; tolerate fenced markdown wrappers."""
        text = (content or "").strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            data = json.loads(text[start : end + 1])
            if isinstance(data, dict):
                return data
        raise ValueError("LLM response is not valid JSON")

    async def infer(
        self,
        hr: Optional[float],
        sqi: Optional[float],
        hrv_bpm: Optional[float] = None,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """One-shot infer (HTTP API). Waits for LLM when needed (forced check path)."""
        out = self.snapshot(hr, sqi, hrv_bpm, use_llm=use_llm)
        if not use_llm or not self.api_key:
            return out

        # Wait briefly if a WS background refresh is in flight.
        for _ in range(40):
            if not self._llm_busy:
                break
            await asyncio.sleep(0.25)
            if self._has_fresh_llm():
                return self.snapshot(hr, sqi, hrv_bpm, use_llm=True)

        if self.should_refresh_llm(True):
            await self.refresh_llm(hr, sqi, hrv_bpm)
        return self.snapshot(hr, sqi, hrv_bpm, use_llm=True)
