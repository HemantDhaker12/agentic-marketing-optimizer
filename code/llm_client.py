"""Provider-independent LLM client supporting Groq (free default), Gemini, OpenRouter, and OpenAI.

Features:
- Groq as default primary provider via GROQ_API_KEY
- Optional dedicated vision provider/model (e.g., Gemini or Groq vision)
- Paid providers (OpenAI / OpenRouter) disabled for automatic fallback & guarded unless explicitly opted in
- Rate-limit-aware pacing from x-ratelimit-* & retry-after headers
- Strict separation of BillingQuotaExhaustedError (no retry) vs TransientRateLimitError (bounded backoff)
- Adaptive fast/reasoning model tiering, token tracking, and preflight verification CLI
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError as OpenAIAuthError,
    OpenAI,
    RateLimitError,
)

# Load repo-root or cwd .env if present without overriding existing process environment variables
_REPO_ENV = Path(__file__).resolve().parents[1] / ".env"
if _REPO_ENV.exists():
    load_dotenv(dotenv_path=_REPO_ENV, override=False)
load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)

ProviderName = Literal["groq", "gemini", "openrouter", "openai"]
PAID_PROVIDERS: frozenset[str] = frozenset({"openai", "openrouter"})

DEFAULT_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # Free-tier / zero-cost defaults (usage still tracked in tokens)
    "qwen/qwen3.8-27b": (0.0, 0.0),
    "openai/gpt-oss-120b": (0.0, 0.0),
    "openai/gpt-oss-20b": (0.0, 0.0),
    "allam-2-7b": (0.0, 0.0),
    "llama-3.3-70b-versatile": (0.0, 0.0),
    "llama-3.1-8b-instant": (0.0, 0.0),
    "llama-4-scout-17b-16e-instruct": (0.0, 0.0),
    "llama-4-maverick-17b-128e-instruct": (0.0, 0.0),
    "qwen-qwq-32b": (0.0, 0.0),
    "qwen/qwen3-32b": (0.0, 0.0),
    "gemini-2.5-flash": (0.0, 0.0),
    "gemini-2.0-flash": (0.0, 0.0),
    "gemini-3.5-flash": (0.0, 0.0),
    "gemini-3.5-flash-lite": (0.0, 0.0),
    "gemini-3.1-flash-lite": (0.0, 0.0),
    "gemini-3.6-flash": (0.0, 0.0),
    "gemini-flash-latest": (0.0, 0.0),
    "gemini-flash-lite-latest": (0.0, 0.0),
    # Paid models (used only if explicitly opted in)
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


class LLMProviderError(RuntimeError):
    """Base error for provider failures (never contains secrets)."""

    def __init__(self, message: str, provider: str = "", model: str = "", status_code: int | None = None) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.status_code = status_code


class BillingQuotaExhaustedError(LLMProviderError):
    """Account/organization credits exhausted or daily quota depleted. Do not retry."""


class PaidProviderBlockedError(LLMProviderError):
    """Raised when a paid provider call or fallback is attempted without explicit opt-in."""


class ProviderAuthError(LLMProviderError):
    """Missing or invalid API credentials. Do not retry."""


class TransientRateLimitError(LLMProviderError):
    """Temporary RPM/TPM rate limit or transient upstream overload. Eligible for backoff retry."""

    def __init__(
        self,
        message: str,
        provider: str = "",
        model: str = "",
        status_code: int | None = None,
        retry_after_sec: float | None = None,
    ) -> None:
        super().__init__(message, provider=provider, model=model, status_code=status_code)
        self.retry_after_sec = retry_after_sec


@dataclass(frozen=True)
class ModelTarget:
    provider: ProviderName
    model: str


@dataclass(frozen=True)
class ToolCallRequest:
    id: str
    name: str
    arguments_json: str


@dataclass
class LLMResponse:
    provider: str
    model: str
    content: str | None
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    finish_reason: str | None = None
    rate_limit_info: dict[str, str] = field(default_factory=dict)
    raw_message: dict[str, Any] = field(default_factory=dict)


@dataclass
class UsageSummary:
    calls: int = 0
    retries: int = 0
    failures: int = 0
    pace_wait_sec: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    by_model: dict[str, dict[str, Any]] = field(default_factory=dict)


class LLMBackend(Protocol):
    """Protocol implemented by live provider adapters and test mocks."""

    def invoke(
        self,
        target: ModelTarget,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout_sec: float = 60.0,
    ) -> LLMResponse: ...


def sanitize_error_text(text: str) -> str:
    """Strip any accidental key-like substrings from logs or exception messages."""
    sanitized = re.sub(
        r"(gsk_[A-Za-z0-9_\-]{8,}|sk-[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{8,})",
        "[REDACTED_KEY]",
        text,
    )
    # Account identifiers are not secrets but have no place in traces or logs
    sanitized = re.sub(r"\b(org|proj|project)[_-][A-Za-z0-9]{8,}\b", r"\1_[REDACTED]", sanitized)
    return sanitized[:600]


def parse_duration_seconds(raw: str | None) -> float | None:
    """Parse header durations like '12.5s', '1m30s', '500ms', or '8' into seconds."""
    if not raw:
        return None
    s = raw.strip().lower()
    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", s):
        return float(s)
    total = 0.0
    matched = False
    for num, unit in re.findall(r"([0-9]+(?:\.[0-9]+)?)(ms|s|m|h)", s):
        matched = True
        val = float(num)
        if unit == "ms":
            total += val / 1000.0
        elif unit == "s":
            total += val
        elif unit == "m":
            total += val * 60.0
        elif unit == "h":
            total += val * 3600.0
    return total if matched else None


def parse_model_target(spec: str, default_provider: ProviderName) -> ModelTarget:
    spec = spec.strip()
    if ":" in spec:
        prov, mod = spec.split(":", 1)
        prov_l = prov.strip().lower()
        if prov_l in ("groq", "gemini", "openrouter", "openai"):
            return ModelTarget(provider=prov_l, model=mod.strip())  # type: ignore[arg-type]
    return ModelTarget(provider=default_provider, model=spec)


def _load_pricing_table() -> dict[str, tuple[float, float]]:
    table = dict(DEFAULT_PRICING_PER_1M)
    raw = os.environ.get("LLM_PRICING_JSON", "").strip()
    if raw:
        try:
            custom = json.loads(raw)
            for k, v in custom.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    table[str(k)] = (float(v[0]), float(v[1]))
        except Exception:
            pass
    return table


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing_table: dict[str, tuple[float, float]] | None = None,
) -> float:
    table = pricing_table or DEFAULT_PRICING_PER_1M
    clean_model = model.split("/", 1)[-1]
    rates = table.get(model) or table.get(clean_model)
    if not rates:
        for prefix, r in sorted(table.items(), key=lambda x: -len(x[0])):
            if clean_model.startswith(prefix):
                rates = r
                break
    if not rates:
        return 0.0
    in_rate, out_rate = rates
    return (input_tokens / 1_000_000.0) * in_rate + (output_tokens / 1_000_000.0) * out_rate


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# Measured 2026-12-12 (Groq response headers / Gemini 429 QuotaFailure details). Gemini free-tier RPD for the
# flash-lite models is not exposed until exhausted, so it is left unset and learned from 429 PerDay responses.
DEFAULT_QUOTA_LIMITS: dict[str, dict[str, int]] = {
    "groq:openai/gpt-oss-120b": {"rpm": 30, "tpm": 8000, "rpd": 1000, "tpd": 200000},
    "groq:openai/gpt-oss-20b": {"rpm": 30, "tpm": 8000, "rpd": 1000, "tpd": 200000},
    "groq:qwen/qwen3.8-27b": {"rpm": 30, "itpm": 7000, "tpm": 8000, "rpd": 1000},
    "gemini:gemini-3.5-flash-lite": {"rpm": 15},
    "gemini:gemini-3.1-flash-lite": {"rpm": 15},
    # gemini-3.5-flash is billed against the gemini-3.6-flash free quota (5 RPM, 20 RPD)
    "gemini:gemini-3.6-flash": {"rpm": 5, "rpd": 20},
    "gemini:gemini-3.5-flash": {"rpm": 5, "rpd": 20},
}

_PROVIDER_KEY_ENV: dict[ProviderName, tuple[str, ...]] = {
    "groq": ("GROQ_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
}


def has_provider_key(provider: ProviderName) -> bool:
    return any(bool(os.environ.get(var, "").strip()) for var in _PROVIDER_KEY_ENV[provider])


class QuotaTracker:
    """Thread-safe tracker for per-provider/model daily token limits, request limits, and reset times."""

    REPORTED_TPD_TTL_SEC = 1800.0
    ROLLING_WINDOW_BACKOFF_SEC = 900.0

    def __init__(
        self,
        limits: dict[str, dict[str, int]] | None = None,
        state_path: Path | None = None,
    ) -> None:
        self.limits = dict(DEFAULT_QUOTA_LIMITS)
        raw_lim = os.environ.get("LLM_QUOTA_LIMITS_JSON", "").strip()
        if raw_lim:
            try:
                for k, v in json.loads(raw_lim).items():
                    if isinstance(v, dict):
                        self.limits[str(k)] = {str(lk): int(lv) for lk, lv in v.items()}
            except Exception:
                pass
        if limits:
            self.limits.update(limits)
        self.state_path = state_path
        self._lock = threading.Lock()
        self._state: dict[str, dict[str, Any]] = {}
        self._load()

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _load(self) -> None:
        if self.state_path and self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._state = data
            except Exception:
                self._state = {}

    def _save_unlocked(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def _entry_unlocked(self, key: str) -> dict[str, Any]:
        today = self._today_utc()
        ent = self._state.get(key)
        if not ent or ent.get("date_utc") != today:
            ent = {
                "date_utc": today,
                "requests_used": 0,
                "tokens_used": 0,
                # Provider-reported resets (Gemini: Pacific midnight) outlive the UTC date roll
                "exhausted_until": float((ent or {}).get("exhausted_until", 0.0)),
                "reported_remaining_tpd": None,
                "reported_at": 0.0,
                "reported_remaining_rpd": None,
                "last_error": "",
            }
            self._state[key] = ent
        return ent

    def is_available(self, provider: ProviderName, model: str, min_tokens: int = 0, now: float | None = None) -> bool:
        t_now = time.time() if now is None else now
        key = f"{provider}:{model}"
        lim = self.limits.get(key, {})
        with self._lock:
            ent = self._entry_unlocked(key)
            if ent.get("exhausted_until", 0.0) > t_now:
                return False
            if "rpd" in lim and ent["requests_used"] >= lim["rpd"]:
                return False
            if "tpd" in lim:
                rem = lim["tpd"] - ent["tokens_used"]
                # Groq TPD is a rolling 24h window: a reported remainder goes stale as old usage ages out
                fresh = t_now - float(ent.get("reported_at") or 0.0) < self.REPORTED_TPD_TTL_SEC
                if ent.get("reported_remaining_tpd") is not None and fresh:
                    rem = min(rem, int(ent["reported_remaining_tpd"]))
                if rem < max(1, min_tokens):
                    return False
        return True

    def record_usage(
        self,
        provider: ProviderName,
        model: str,
        tokens: int,
        headers: dict[str, str] | None = None,
    ) -> None:
        key = f"{provider}:{model}"
        with self._lock:
            ent = self._entry_unlocked(key)
            ent["requests_used"] += 1
            ent["tokens_used"] += max(0, int(tokens))
            if headers:
                rem_rpd = headers.get("x-ratelimit-remaining-requests")
                if rem_rpd and rem_rpd.isdigit():
                    ent["reported_remaining_rpd"] = int(rem_rpd)
            self._save_unlocked()

    def mark_exhausted(
        self,
        provider: ProviderName,
        model: str,
        reset_seconds: float | None = None,
        reason: str = "",
        now: float | None = None,
    ) -> None:
        t_now = time.time() if now is None else now
        key = f"{provider}:{model}"
        # Default daily reset: seconds until next UTC midnight (or 3600s minimum fallback)
        if reset_seconds is None or reset_seconds <= 0:
            now_dt = datetime.fromtimestamp(t_now, tz=timezone.utc)
            next_day = now_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() + 86400.0
            reset_seconds = max(300.0, next_day - t_now)
        with self._lock:
            ent = self._entry_unlocked(key)
            # Parse Groq rolling-window "Limit 200000, Used 197547" if present
            m_lim = re.search(r"limit\s+(\d+),\s*used\s+(\d+)", reason.lower())
            if m_lim:
                lim_v, used_v = int(m_lim.group(1)), int(m_lim.group(2))
                ent["reported_remaining_tpd"] = max(0, lim_v - used_v)
                ent["reported_at"] = t_now
                # "try again in 36s" frees only a few tokens; back off long enough to avoid hammering
                reset_seconds = max(float(reset_seconds), self.ROLLING_WINDOW_BACKOFF_SEC)
            ent["exhausted_until"] = max(float(ent.get("exhausted_until", 0.0)), t_now + float(reset_seconds))
            ent["last_error"] = sanitize_error_text(reason)[:240]
            self._save_unlocked()

    def get_status_report(self, now: float | None = None) -> dict[str, dict[str, Any]]:
        t_now = time.time() if now is None else now
        report: dict[str, dict[str, Any]] = {}
        with self._lock:
            keys = sorted(set(self.limits.keys()) | set(self._state.keys()))
            for key in keys:
                ent = self._entry_unlocked(key)
                lim = self.limits.get(key, {})
                tpd_lim = lim.get("tpd")
                rpd_lim = lim.get("rpd")
                rem_tpd = max(0, tpd_lim - ent["tokens_used"]) if tpd_lim else None
                if rem_tpd is not None and ent.get("reported_remaining_tpd") is not None:
                    rem_tpd = min(rem_tpd, int(ent["reported_remaining_tpd"]))
                rem_rpd = max(0, rpd_lim - ent["requests_used"]) if rpd_lim else None
                exh_until = float(ent.get("exhausted_until", 0.0))
                report[key] = {
                    "available": exh_until <= t_now and (rem_tpd is None or rem_tpd > 0) and (rem_rpd is None or rem_rpd > 0),
                    "requests_used": ent["requests_used"],
                    "rpd_limit": rpd_lim,
                    "remaining_rpd": rem_rpd,
                    "tokens_used": ent["tokens_used"],
                    "tpd_limit": tpd_lim,
                    "remaining_tpd": rem_tpd,
                    "exhausted_until_utc": (
                        datetime.fromtimestamp(exh_until, tz=timezone.utc).isoformat()
                        if exh_until > t_now
                        else None
                    ),
                }
        return report


@dataclass
class LLMConfig:
    provider: ProviderName = "groq"
    model: str = "openai/gpt-oss-120b"
    fast_model: str = "gemini-3.5-flash-lite"
    fast_provider: ProviderName | None = None
    vision_provider: ProviderName = "gemini"
    vision_model: str = "gemini-3.5-flash-lite"
    fallback_targets: list[ModelTarget] = field(default_factory=list)
    auto_free_routing: bool = False
    allow_paid_calls: bool = False
    allow_paid_fallback: bool = False
    timeout_sec: float = 60.0
    max_retries: int = 4
    initial_backoff_sec: float = 2.0
    max_backoff_sec: float = 65.0
    max_pace_wait_sec: float = 65.0
    temperature: float = 0.0
    reasoning_effort: str | None = "low"
    gemini_mode: Literal["openai_compat", "native"] = "native"
    quota_state_path: Path | None = None
    pricing_table: dict[str, tuple[float, float]] = field(default_factory=_load_pricing_table)

    @classmethod
    def from_env(cls) -> "LLMConfig":
        prov_raw = os.environ.get("LLM_PROVIDER", "").strip().lower()
        if prov_raw in ("groq", "gemini", "openrouter", "openai"):
            provider: ProviderName = prov_raw  # type: ignore[assignment]
        elif has_provider_key("groq"):
            provider = "groq"
        elif has_provider_key("gemini"):
            provider = "gemini"
        else:
            provider = "groq"

        default_models: dict[ProviderName, str] = {
            "groq": "openai/gpt-oss-120b",
            "gemini": "gemini-3.5-flash-lite",
            "openrouter": "openai/gpt-4.1-mini",
            "openai": "gpt-4.1-mini",
        }
        default_vision_models: dict[ProviderName, str] = {
            "groq": "qwen/qwen3.8-27b",
            "gemini": "gemini-3.5-flash-lite",
            "openrouter": "openai/gpt-4.1-mini",
            "openai": "gpt-4.1-mini",
        }
        model = os.environ.get("LLM_MODEL", default_models[provider]).strip()

        fast_prov_raw = os.environ.get("LLM_FAST_PROVIDER", "").strip().lower()
        if fast_prov_raw in ("groq", "gemini", "openrouter", "openai"):
            fast_provider: ProviderName | None = fast_prov_raw  # type: ignore[assignment]
        elif has_provider_key("gemini"):
            fast_provider = "gemini"
        else:
            fast_provider = provider

        default_fast = (
            "gemini-3.5-flash-lite" if fast_provider == "gemini" else model
        )
        fast_model = os.environ.get("LLM_FAST_MODEL", default_fast).strip() or default_fast

        vis_prov_raw = os.environ.get("LLM_VISION_PROVIDER", "").strip().lower()
        if vis_prov_raw in ("groq", "gemini", "openrouter", "openai"):
            vision_provider: ProviderName = vis_prov_raw  # type: ignore[assignment]
        elif has_provider_key("gemini"):
            vision_provider = "gemini"
        else:
            vision_provider = provider

        vision_model = os.environ.get("LLM_VISION_MODEL", default_vision_models[vision_provider]).strip()
        fb_raw = os.environ.get("LLM_FALLBACK_MODELS", "").strip()
        fallbacks = [parse_model_target(x, provider) for x in fb_raw.split(",") if x.strip()]

        allow_paid_calls = _env_bool("LLM_ALLOW_PAID_CALLS", default=False)
        allow_paid_fallback = _env_bool("LLM_ALLOW_PAID_FALLBACK", default=False)
        auto_free_routing = _env_bool("LLM_AUTO_FREE_ROUTING", default=True)

        gemini_mode_raw = os.environ.get("LLM_GEMINI_MODE", "native").strip().lower()
        gemini_mode: Literal["openai_compat", "native"] = (
            "openai_compat" if gemini_mode_raw == "openai_compat" else "native"
        )
        qpath_raw = os.environ.get("LLM_QUOTA_STATE_PATH", "code/.cache/quota_state.json").strip()
        quota_state_path = Path(qpath_raw) if qpath_raw else None
        return cls(
            provider=provider,
            model=model,
            fast_model=fast_model,
            fast_provider=fast_provider,
            vision_provider=vision_provider,
            vision_model=vision_model,
            fallback_targets=fallbacks,
            auto_free_routing=auto_free_routing,
            allow_paid_calls=allow_paid_calls,
            allow_paid_fallback=allow_paid_fallback,
            timeout_sec=float(os.environ.get("LLM_TIMEOUT_SEC", "60")),
            max_retries=int(os.environ.get("LLM_MAX_RETRIES", "3")),
            initial_backoff_sec=float(os.environ.get("LLM_INITIAL_BACKOFF_SEC", "2.0")),
            max_backoff_sec=float(os.environ.get("LLM_MAX_BACKOFF_SEC", "65.0")),
            max_pace_wait_sec=float(os.environ.get("LLM_MAX_PACE_WAIT_SEC", "65.0")),
            temperature=float(os.environ.get("LLM_TEMPERATURE", "0.0")),
            reasoning_effort=os.environ.get("LLM_REASONING_EFFORT", "low").strip() or None,
            gemini_mode=gemini_mode,
            quota_state_path=quota_state_path,
        )


def _gemini_quota_failure(resp_obj: Any) -> tuple[str, float | None]:
    """Extract (quotaId, retryDelay seconds) from a Gemini 429 google.rpc error body, if present."""
    try:
        err = resp_obj.json().get("error", {})
    except Exception:
        return "", None
    quota_id, retry = "", None
    for det in err.get("details", []) or []:
        for v in det.get("violations", []) or []:
            quota_id = quota_id or str(v.get("quotaId", ""))
        if "retryDelay" in det:
            retry = parse_duration_seconds(str(det["retryDelay"]))
    return quota_id, retry


def _classify_http_or_sdk_error(exc: Exception, provider: str, model: str) -> LLMProviderError:
    msg = sanitize_error_text(str(exc))
    low = msg.lower()
    status_code = getattr(exc, "status_code", None)
    resp_obj = getattr(exc, "response", None)
    retry_after = None
    if resp_obj is not None and hasattr(resp_obj, "headers"):
        retry_after = parse_duration_seconds(resp_obj.headers.get("retry-after"))

    # Gemini 429 bodies say "exceeded your current quota" for both per-minute and per-day limits;
    # the structured quotaId is the only reliable discriminator.
    if provider == "gemini" and status_code == 429 and resp_obj is not None:
        quota_id, g_retry = _gemini_quota_failure(resp_obj)
        if "PerDay" in quota_id:
            return BillingQuotaExhaustedError(
                f"gemini daily quota exhausted ({quota_id}); try again in {int(g_retry or 0)}s",
                provider=provider,
                model=model,
                status_code=429,
            )
        if "PerMinute" in quota_id:
            return TransientRateLimitError(
                f"gemini per-minute rate limit ({quota_id})",
                provider=provider,
                model=model,
                status_code=429,
                retry_after_sec=g_retry if g_retry is not None else retry_after,
            )
    if retry_after is None:
        m_try = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?(?:ms|s|m|h)?)", low)
        if m_try:
            retry_after = parse_duration_seconds(m_try.group(1))

    if isinstance(exc, OpenAIAuthError) or status_code in (401, 403):
        return ProviderAuthError(f"{provider} auth error: {msg}", provider=provider, model=model, status_code=status_code)

    # Check daily quota (TPD/RPD) exhaustion BEFORE per-minute markers
    daily_markers = (
        "tokens per day", "requests per day", "(tpd)", "(rpd)",
        "perday", "per_day", "requests_per_day", "daily quota", "daily limit",
    )
    if status_code == 429 and any(m in low for m in daily_markers):
        return BillingQuotaExhaustedError(
            f"{provider} daily quota exhausted: {msg}",
            provider=provider,
            model=model,
            status_code=429,
        )

    # Per-minute rate limits (TPM/ITPM/RPM) are transient — retry after backoff even if error includes a billing URL
    is_per_minute = any(m in low for m in ("per minute", "perminute", "tpm", "itpm", "rpm", "try again in"))
    if status_code == 429 and is_per_minute:
        return TransientRateLimitError(
            f"{provider} per-minute rate limit: {msg}",
            provider=provider,
            model=model,
            status_code=429,
            retry_after_sec=retry_after,
        )

    billing_markers = (
        "insufficient_quota",
        "credit_balance_exhausted",
        "no credits remaining",
        "exceeded your current quota",
        "insufficient credits",
        "payment required",
        "billing_hard_limit_reached",
    )
    if status_code == 402 or any(m in low for m in billing_markers):
        return BillingQuotaExhaustedError(
            f"{provider} billing quota exhausted: {msg}",
            provider=provider,
            model=model,
            status_code=status_code,
        )

    if isinstance(exc, RateLimitError) or status_code == 429:
        return TransientRateLimitError(
            f"{provider} rate limit: {msg}",
            provider=provider,
            model=model,
            status_code=429,
            retry_after_sec=retry_after,
        )

    if isinstance(exc, (APITimeoutError, APIConnectionError)) or (status_code is not None and status_code >= 500):
        return TransientRateLimitError(
            f"{provider} transient error: {msg}",
            provider=provider,
            model=model,
            status_code=status_code,
            retry_after_sec=retry_after,
        )

    if status_code == 400 and ("tool_use_failed" in low or "failed to generate json" in low):
        return TransientRateLimitError(
            f"{provider} transient tool/json format glitch: {msg}",
            provider=provider,
            model=model,
            status_code=400,
            retry_after_sec=0.5,
        )

    return LLMProviderError(f"{provider} error: {msg}", provider=provider, model=model, status_code=status_code)


class RateLimitPacer:
    """Thread-safe proactive pacer using observed x-ratelimit-* response headers."""

    def __init__(self, max_wait_sec: float = 65.0) -> None:
        self.max_wait_sec = max_wait_sec
        self._lock = threading.Lock()
        self._blocked_until: dict[str, float] = {}
        self._rpm_windows: dict[str, list[float]] = {}

    def update_from_headers(self, key: str, headers: dict[str, str], now: float | None = None) -> None:
        t_now = time.monotonic() if now is None else now
        rem_req = headers.get("x-ratelimit-remaining-requests")
        rem_tok = headers.get("x-ratelimit-remaining-tokens")
        lim_tok = headers.get("x-ratelimit-limit-tokens")
        reset_req = parse_duration_seconds(headers.get("x-ratelimit-reset-requests"))
        reset_tok = parse_duration_seconds(headers.get("x-ratelimit-reset-tokens"))

        tok_threshold = 2400
        if lim_tok is not None and lim_tok.isdigit():
            lim_i = int(lim_tok)
            tok_threshold = min(3200, max(1200, int(lim_i * 0.40)))

        wait_until = 0.0
        if rem_req is not None and rem_req.isdigit() and int(rem_req) <= 1 and reset_req:
            wait_until = max(wait_until, t_now + min(self.max_wait_sec, reset_req))
        if rem_tok is not None and rem_tok.isdigit() and int(rem_tok) < tok_threshold and reset_tok:
            wait_until = max(wait_until, t_now + min(self.max_wait_sec, reset_tok + 0.5))

        if wait_until > t_now:
            with self._lock:
                self._blocked_until[key] = max(self._blocked_until.get(key, 0.0), wait_until)

    def block_for(self, key: str, seconds: float) -> None:
        with self._lock:
            self._blocked_until[key] = max(self._blocked_until.get(key, 0.0), time.monotonic() + seconds)

    def blocked_for(self, key: str) -> float:
        with self._lock:
            return max(0.0, self._blocked_until.get(key, 0.0) - time.monotonic())

    def reserve_rpm_slot(self, key: str, rpm: int | None) -> float:
        """Client-side sliding-window RPM limiter for providers that send no rate-limit headers.

        Reserves a slot and returns how long the caller must wait before sending.
        """
        if not rpm:
            return 0.0
        with self._lock:
            now = time.monotonic()
            window = [t for t in self._rpm_windows.get(key, []) if t > now - 60.0]
            wait = 0.0
            if len(window) >= rpm:
                wait = window[len(window) - rpm] + 60.0 - now + 0.25
            window.append(now + wait)
            self._rpm_windows[key] = window
            return max(0.0, wait)

    def wait_if_needed(self, key: str, sleep_fn: Any) -> float:
        with self._lock:
            until = self._blocked_until.get(key, 0.0)
        now = time.monotonic()
        if until > now:
            dur = min(self.max_wait_sec, until - now)
            sleep_fn(dur)
            return dur
        return 0.0


class OpenAICompatBackend:
    """Adapter for Groq, Gemini (compat or native), OpenRouter, and OpenAI."""

    def __init__(
        self,
        gemini_mode: Literal["openai_compat", "native"] = "openai_compat",
        reasoning_effort: str | None = "low",
    ) -> None:
        self.gemini_mode = gemini_mode
        self.reasoning_effort = reasoning_effort
        self._clients: dict[str, OpenAI] = {}
        self._http_clients: dict[float, httpx.Client] = {}
        self._lock = threading.Lock()

    def _get_http_client(self, timeout_sec: float) -> httpx.Client:
        with self._lock:
            if timeout_sec not in self._http_clients:
                self._http_clients[timeout_sec] = httpx.Client(timeout=timeout_sec)
            return self._http_clients[timeout_sec]

    def _get_api_key(self, provider: ProviderName) -> str:
        for var in _PROVIDER_KEY_ENV[provider]:
            val = os.environ.get(var, "").strip()
            if val:
                return val
        raise ProviderAuthError(f"{' / '.join(_PROVIDER_KEY_ENV[provider])} is not set.", provider=provider)

    def _get_base_url(self, provider: ProviderName) -> str | None:
        if provider == "groq":
            return os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip()
        if provider == "gemini":
            return os.environ.get(
                "GEMINI_OPENAI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            ).strip()
        if provider == "openrouter":
            return os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip()
        if provider == "openai":
            custom = os.environ.get("OPENAI_BASE_URL", "").strip()
            return custom or None
        return None

    def _get_client(self, provider: ProviderName, timeout_sec: float) -> OpenAI:
        cache_key = f"{provider}:{timeout_sec}"
        with self._lock:
            if cache_key not in self._clients:
                key = self._get_api_key(provider)
                base_url = self._get_base_url(provider)
                extra_headers = {}
                if provider == "openrouter":
                    extra_headers["X-Title"] = "HackerRank-Orchestrate-Dec26"
                self._clients[cache_key] = OpenAI(
                    api_key=key,
                    base_url=base_url,
                    timeout=timeout_sec,
                    max_retries=0,
                    default_headers=extra_headers or None,
                )
            return self._clients[cache_key]

    def list_models(self, provider: ProviderName, timeout_sec: float = 30.0) -> list[dict[str, Any]]:
        client = self._get_client(provider, timeout_sec)
        resp = client.models.list()
        out = []
        for m in sorted(resp.data, key=lambda x: x.id):
            out.append(
                {
                    "id": m.id,
                    "owned_by": getattr(m, "owned_by", ""),
                    "context_window": getattr(m, "context_window", None),
                }
            )
        return out

    def _invoke_gemini_native(
        self,
        target: ModelTarget,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        response_format: dict[str, Any] | None,
        temperature: float,
        max_tokens: int,
        timeout_sec: float,
    ) -> LLMResponse:
        key = self._get_api_key("gemini")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{target.model}:generateContent"
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []

        for m in messages:
            role = m.get("role", "user")
            content = m.get("content")
            if role == "system":
                if isinstance(content, str):
                    system_parts.append({"text": content})
                continue
            gem_role = "model" if role == "assistant" else "user"
            parts: list[dict[str, Any]] = []
            if role == "assistant" and m.get("_gemini_parts"):
                # Replay Gemini's own parts verbatim: Gemini 3 rejects functionCall turns without thoughtSignature
                contents.append({"role": "model", "parts": m["_gemini_parts"]})
                continue
            if role == "tool":
                try:
                    result_obj: Any = json.loads(content) if isinstance(content, str) else content
                except json.JSONDecodeError:
                    result_obj = content
                parts.append(
                    {
                        "functionResponse": {
                            "name": m.get("name", "tool"),
                            "response": {"result": result_obj},
                        }
                    }
                )
            elif isinstance(content, str):
                parts.append({"text": content})
            elif isinstance(content, list):
                for item in content:
                    if item.get("type") == "text":
                        parts.append({"text": item["text"]})
                    elif item.get("type") == "image_url":
                        url_str = item["image_url"]["url"]
                        if url_str.startswith("data:") and ";base64," in url_str:
                            header, b64 = url_str.split(";base64,", 1)
                            mime = header.replace("data:", "")
                            parts.append({"inlineData": {"mimeType": mime, "data": b64}})
            for tc_idx, tc in enumerate(m.get("tool_calls", []) or []):
                fn = tc.get("function", {})
                args_obj = json.loads(fn.get("arguments", "{}") or "{}")
                fc_part: dict[str, Any] = {"functionCall": {"name": fn.get("name", ""), "args": args_obj}}
                if tc_idx == 0:
                    # Tool call produced by another provider (mid-case failover): Gemini's documented bypass value
                    fc_part["thoughtSignature"] = "skip_thought_signature_validator"
                parts.append(fc_part)
            if parts:
                # Merge consecutive user/tool turns so batched functionResponse parts stay in one user turn
                if contents and contents[-1]["role"] == gem_role == "user":
                    contents[-1]["parts"].extend(parts)
                else:
                    contents.append({"role": gem_role, "parts": parts})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        # Gemini 3.x accepts thinkingLevel (verified: minimal/low); 3.5-flash-lite rejects thinkingBudget=0.
        if target.model.startswith("gemini-3"):
            level = os.environ.get("LLM_GEMINI_THINKING_LEVEL", "minimal").strip()
            if level:
                payload["generationConfig"]["thinkingConfig"] = {"thinkingLevel": level}
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        if response_format and response_format.get("type") in ("json_object", "json_schema"):
            payload["generationConfig"]["responseMimeType"] = "application/json"
            if response_format.get("type") == "json_schema":
                schema = response_format["json_schema"].get("schema")
                if schema:
                    payload["generationConfig"]["responseSchema"] = schema
        if tools:
            decls = []
            for t in tools:
                fn = t["function"]
                decls.append(
                    {
                        "name": fn["name"],
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            payload["tools"] = [{"functionDeclarations": decls}]

        t0 = time.perf_counter()
        try:
            hc = self._get_http_client(timeout_sec)
            # Key travels in a header so it never appears in URLs embedded in exception text
            resp = hc.post(url, headers={"x-goog-api-key": key}, json=payload)
            if resp.status_code >= 400:
                raise APIStatusError(sanitize_error_text(resp.text), response=resp, body=resp.text)
            data = resp.json()
        except Exception as exc:
            raise _classify_http_or_sdk_error(exc, "gemini", target.model) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        cand = (data.get("candidates") or [{}])[0]
        parts = cand.get("content", {}).get("parts", [])
        text_chunks: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        for idx, p in enumerate(parts):
            if p.get("thought"):
                continue
            if "text" in p:
                text_chunks.append(p["text"])
            elif "functionCall" in p:
                fc = p["functionCall"]
                tool_calls.append(
                    ToolCallRequest(
                        id=f"gem_call_{idx}",
                        name=fc["name"],
                        arguments_json=json.dumps(fc.get("args", {}), separators=(",", ":")),
                    )
                )
        usage_meta = data.get("usageMetadata", {})
        in_tok = int(usage_meta.get("promptTokenCount", 0))
        # Thinking tokens are billed/limited as output, so count them as output
        out_tok = int(usage_meta.get("candidatesTokenCount", 0)) + int(usage_meta.get("thoughtsTokenCount", 0))
        tot_tok = int(usage_meta.get("totalTokenCount", in_tok + out_tok))
        content_str = "\n".join(text_chunks) if text_chunks else None
        raw_msg: dict[str, Any] = {"role": "assistant", "content": content_str}
        if tool_calls:
            raw_msg["tool_calls"] = [
                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_json}}
                for tc in tool_calls
            ]
            raw_msg["_gemini_parts"] = parts
        return LLMResponse(
            provider="gemini",
            model=target.model,
            content=content_str,
            tool_calls=tool_calls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            latency_ms=round(latency_ms, 2),
            finish_reason=cand.get("finishReason"),
            raw_message=raw_msg,
        )

    def invoke(
        self,
        target: ModelTarget,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout_sec: float = 60.0,
    ) -> LLMResponse:
        if target.provider == "gemini" and self.gemini_mode == "native":
            return self._invoke_gemini_native(
                target, messages, tools, response_format, temperature, max_tokens, timeout_sec
            )

        client = self._get_client(target.provider, timeout_sec)
        clean_messages = [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
        kwargs: dict[str, Any] = {
            "model": target.model,
            "messages": clean_messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if target.provider == "groq" and "gpt-oss" in target.model and self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if response_format is not None:
            kwargs["response_format"] = response_format

        t0 = time.perf_counter()
        try:
            raw = client.chat.completions.with_raw_response.create(**kwargs)
            rate_headers = {
                k.lower(): v
                for k, v in raw.headers.items()
                if "ratelimit" in k.lower() or k.lower() in ("x-request-id", "retry-after")
            }
            parsed = raw.parse()
        except Exception as exc:
            raise _classify_http_or_sdk_error(exc, target.provider, target.model) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        choice = parsed.choices[0]
        msg = choice.message
        tcalls: list[ToolCallRequest] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                tcalls.append(
                    ToolCallRequest(
                        id=tc.id,
                        name=tc.function.name,
                        arguments_json=tc.function.arguments or "{}",
                    )
                )

        usage = parsed.usage
        in_tok = int(usage.prompt_tokens) if usage else 0
        out_tok = int(usage.completion_tokens) if usage else 0
        tot_tok = int(usage.total_tokens) if usage else (in_tok + out_tok)

        raw_msg: dict[str, Any] = {"role": "assistant", "content": msg.content}
        if tcalls:
            raw_msg["tool_calls"] = [
                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_json}}
                for tc in tcalls
            ]

        return LLMResponse(
            provider=target.provider,
            model=target.model,
            content=msg.content,
            tool_calls=tcalls,
            input_tokens=in_tok,
            output_tokens=out_tok,
            total_tokens=tot_tok,
            latency_ms=round(latency_ms, 2),
            finish_reason=choice.finish_reason,
            rate_limit_info=rate_headers,
            raw_message=raw_msg,
        )


class LLMClient:
    """High-level provider-independent client with free-tier guardrails, pacing, retries, and traces."""

    FAILOVER_WAIT_SEC = 15.0
    MIN_REQUEST_TOKENS = 4000

    def __init__(
        self,
        config: LLMConfig | None = None,
        backend: LLMBackend | None = None,
        sleep_fn: Any = None,
        quota_tracker: QuotaTracker | None = None,
    ) -> None:
        self.config = config or LLMConfig.from_env()
        self.backend: LLMBackend = backend or OpenAICompatBackend(
            gemini_mode=self.config.gemini_mode,
            reasoning_effort=self.config.reasoning_effort,
        )
        self._sleep = sleep_fn or time.sleep
        self._lock = threading.Lock()
        self.pacer = RateLimitPacer(max_wait_sec=self.config.max_pace_wait_sec)
        self.quota_tracker = quota_tracker or QuotaTracker(state_path=self.config.quota_state_path)
        self.usage = UsageSummary()
        self.request_traces: list[dict[str, Any]] = []

    def _record_usage(self, resp: LLMResponse) -> None:
        with self._lock:
            self.usage.calls += 1
            self.usage.input_tokens += resp.input_tokens
            self.usage.output_tokens += resp.output_tokens
            self.usage.total_tokens += resp.total_tokens
            self.usage.estimated_cost_usd += resp.estimated_cost_usd
            key = f"{resp.provider}:{resp.model}"
            entry = self.usage.by_model.setdefault(
                key,
                {
                    "provider": resp.provider,
                    "model": resp.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            entry["calls"] += 1
            entry["input_tokens"] += resp.input_tokens
            entry["output_tokens"] += resp.output_tokens
            entry["total_tokens"] += resp.total_tokens
            entry["estimated_cost_usd"] += resp.estimated_cost_usd

    def _is_target_allowed(self, target: ModelTarget, is_fallback: bool) -> bool:
        if target.provider in PAID_PROVIDERS:
            if is_fallback and not self.config.allow_paid_fallback:
                return False
            if not is_fallback and not self.config.allow_paid_calls:
                return False
        return True

    def _free_route_pool(self, vision: bool, tier: Literal["reasoning", "fast"]) -> list[ModelTarget]:
        """Build ordered verified free-tier fallback targets filtered by configured keys."""
        if not self.config.auto_free_routing:
            return []
        pool: list[ModelTarget] = []
        # Only models verified live on 2026-12-12 (text, native tools + signature round-trip, JSON, vision).
        # gemini-3.5/3.6-flash are excluded: 20 RPD free quota. Gemma 4 excluded: repeated 503 + no thinking config.
        if vision:
            candidates = [
                ModelTarget("gemini", "gemini-3.5-flash-lite"),
                ModelTarget("gemini", "gemini-3.1-flash-lite"),
                ModelTarget("groq", "qwen/qwen3.8-27b"),
            ]
        elif tier == "fast":
            candidates = [
                ModelTarget("gemini", "gemini-3.5-flash-lite"),
                ModelTarget("gemini", "gemini-3.1-flash-lite"),
                ModelTarget("groq", "openai/gpt-oss-120b"),
            ]
        else:
            candidates = [
                ModelTarget("groq", "openai/gpt-oss-120b"),
                ModelTarget("gemini", "gemini-3.5-flash-lite"),
                ModelTarget("gemini", "gemini-3.1-flash-lite"),
            ]
        if not vision:
            # Last resort only: weaker grounding, but every draft passes the deterministic fact audit
            candidates.append(ModelTarget("groq", "openai/gpt-oss-20b"))
        for cand in candidates:
            if has_provider_key(cand.provider):
                pool.append(cand)
        return pool

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        vision: bool = False,
        tier: Literal["reasoning", "fast"] = "reasoning",
        temperature: float | None = None,
        max_tokens: int = 2048,
        trace_tag: str = "",
    ) -> LLMResponse:
        if vision:
            primary = ModelTarget(provider=self.config.vision_provider, model=self.config.vision_model)
        elif tier == "fast":
            fast_prov = self.config.fast_provider or self.config.provider
            primary = ModelTarget(provider=fast_prov, model=self.config.fast_model)
        else:
            primary = ModelTarget(provider=self.config.provider, model=self.config.model)

        if not self._is_target_allowed(primary, is_fallback=False):
            raise PaidProviderBlockedError(
                f"Paid provider '{primary.provider}' blocked (set LLM_ALLOW_PAID_CALLS=true to enable explicitly).",
                provider=primary.provider,
                model=primary.model,
            )

        raw_candidates: list[ModelTarget] = [primary]
        for fb in self.config.fallback_targets:
            if fb not in raw_candidates and self._is_target_allowed(fb, is_fallback=True):
                raw_candidates.append(fb)
        for auto_fb in self._free_route_pool(vision=vision, tier=tier):
            if auto_fb not in raw_candidates and self._is_target_allowed(auto_fb, is_fallback=True):
                raw_candidates.append(auto_fb)

        # Prefer targets that still have daily quota remaining for a typical request (Groq TPD is a rolling
        # window, so a "try again in 36s" reset can leave far less than one request's worth of tokens)
        candidates = [
            c
            for c in raw_candidates
            if self.quota_tracker.is_available(c.provider, c.model, min_tokens=self.MIN_REQUEST_TOKENS)
        ]
        if not candidates:
            raise BillingQuotaExhaustedError(
                f"All configured models exhausted daily quota: {[(c.provider, c.model) for c in raw_candidates]}",
                provider=primary.provider,
                model=primary.model,
                status_code=429,
            )

        # Prefer targets that are not currently rate-blocked (keeps the stable order otherwise)
        if len(candidates) > 1:
            candidates.sort(key=lambda c: self.pacer.blocked_for(f"{c.provider}:{c.model}") > self.FAILOVER_WAIT_SEC)

        temp = self.config.temperature if temperature is None else temperature
        last_err: Exception | None = None
        exhausted_targets: set[str] = set()
        exhausted_auth_providers: set[str] = set()

        for cand_idx, target in enumerate(candidates):
            pace_key = f"{target.provider}:{target.model}"
            if target.provider in exhausted_auth_providers or pace_key in exhausted_targets:
                continue
            has_next_target = cand_idx < len(candidates) - 1
            rpm_limit = self.quota_tracker.limits.get(pace_key, {}).get("rpm")

            for attempt in range(self.config.max_retries + 1):
                waited = self.pacer.wait_if_needed(pace_key, self._sleep)
                rpm_wait = self.pacer.reserve_rpm_slot(pace_key, rpm_limit) if target.provider == "gemini" else 0.0
                if rpm_wait > 0:
                    self._sleep(rpm_wait)
                    waited += rpm_wait
                if waited > 0:
                    with self._lock:
                        self.usage.pace_wait_sec += waited

                try:
                    resp = self.backend.invoke(
                        target=target,
                        messages=messages,
                        tools=tools,
                        response_format=response_format,
                        temperature=temp,
                        max_tokens=max_tokens,
                        timeout_sec=self.config.timeout_sec,
                    )
                    if resp.rate_limit_info:
                        self.pacer.update_from_headers(pace_key, resp.rate_limit_info)
                    self.quota_tracker.record_usage(
                        target.provider,
                        target.model,
                        tokens=resp.total_tokens or (resp.input_tokens + resp.output_tokens),
                        headers=resp.rate_limit_info,
                    )
                    resp.estimated_cost_usd = estimate_cost_usd(
                        resp.model,
                        resp.input_tokens,
                        resp.output_tokens,
                        self.config.pricing_table,
                    )
                    self._record_usage(resp)
                    with self._lock:
                        self.request_traces.append(
                            {
                                "tag": trace_tag,
                                "provider": resp.provider,
                                "model": resp.model,
                                "attempt": attempt + 1,
                                "input_tokens": resp.input_tokens,
                                "output_tokens": resp.output_tokens,
                                "estimated_cost_usd": round(resp.estimated_cost_usd, 6),
                                "latency_ms": resp.latency_ms,
                                "tool_calls_count": len(resp.tool_calls),
                                "finish_reason": resp.finish_reason,
                            }
                        )
                    return resp

                except ProviderAuthError as exc:
                    last_err = exc
                    exhausted_auth_providers.add(target.provider)
                    with self._lock:
                        self.usage.failures += 1
                    break

                except BillingQuotaExhaustedError as exc:
                    last_err = exc
                    exhausted_targets.add(pace_key)
                    # Try parsing retry_after from message if Groq gave a daily reset hint
                    m_try = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?(?:ms|s|m|h)?)", str(exc).lower())
                    reset_sec = parse_duration_seconds(m_try.group(1)) if m_try else None
                    self.quota_tracker.mark_exhausted(
                        target.provider, target.model, reset_seconds=reset_sec, reason=str(exc)
                    )
                    with self._lock:
                        self.usage.failures += 1
                    break

                except TransientRateLimitError as exc:
                    last_err = exc
                    long_wait = exc.retry_after_sec is not None and exc.retry_after_sec > self.FAILOVER_WAIT_SEC
                    if long_wait:
                        self.pacer.block_for(pace_key, float(exc.retry_after_sec or 0.0))
                    if has_next_target and (long_wait or (exc.status_code or 0) >= 500):
                        # Fail over to the next free model instead of sleeping on an overloaded/limited one
                        with self._lock:
                            self.usage.retries += 1
                        break
                    if attempt < self.config.max_retries:
                        base = exc.retry_after_sec if exc.retry_after_sec is not None else (
                            self.config.initial_backoff_sec * (2**attempt)
                        )
                        backoff = min(self.config.max_backoff_sec, base + random.uniform(0.0, 0.35))
                        with self._lock:
                            self.usage.retries += 1
                        self._sleep(backoff)
                        continue
                    with self._lock:
                        self.usage.failures += 1
                    break

                except LLMProviderError as exc:
                    last_err = exc
                    with self._lock:
                        self.usage.failures += 1
                    break

        assert last_err is not None
        raise last_err


def encode_image_data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    b64 = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def run_preflight(
    client: LLMClient | None = None,
    sample_image_path: Path | None = None,
    quick: bool = False,
) -> dict[str, Any]:
    """Verify auth, text, tool calling, structured JSON, NL rule extraction, image vision, and rate limits.

    quick=True runs only the single auth/text call (used before batch runs to conserve free quota).
    """
    cli = client or LLMClient()
    results: dict[str, Any] = {
        "provider": cli.config.provider,
        "model": cli.config.model,
        "fast_model": cli.config.fast_model,
        "vision_provider": cli.config.vision_provider,
        "vision_model": cli.config.vision_model,
        "allow_paid_calls": cli.config.allow_paid_calls,
        "allow_paid_fallback": cli.config.allow_paid_fallback,
        "available_models": [],
        "checks": {},
        "rate_limit_info": {},
    }

    if hasattr(cli.backend, "list_models"):
        try:
            models = cli.backend.list_models(cli.config.provider)
            results["available_models"] = [m["id"] for m in models]
        except Exception as exc:
            results["available_models_error"] = sanitize_error_text(str(exc))

    # 1 & 2: Authentication + Text Generation
    try:
        r_text = cli.chat(
            messages=[{"role": "user", "content": "Reply with exactly PREFLIGHT_OK."}],
            max_tokens=16,
            trace_tag="preflight_text",
        )
        results["checks"]["auth_and_text"] = {
            "ok": bool(r_text.content),
            "content": (r_text.content or "")[:80],
            "latency_ms": r_text.latency_ms,
        }
        results["rate_limit_info"].update(r_text.rate_limit_info)
    except Exception as exc:
        results["checks"]["auth_and_text"] = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": sanitize_error_text(str(exc)),
        }
        return results
    if quick:
        return results

    # 3: Native Function Calling
    ping_tool = [
        {
            "type": "function",
            "function": {
                "name": "ping_tool",
                "description": "Echo a short token.",
                "parameters": {
                    "type": "object",
                    "properties": {"token": {"type": "string"}},
                    "required": ["token"],
                },
            },
        }
    ]
    try:
        r_tool = cli.chat(
            messages=[{"role": "user", "content": "Call ping_tool with token='hello'."}],
            tools=ping_tool,
            max_tokens=64,
            trace_tag="preflight_tool",
        )
        results["checks"]["tool_calling"] = {
            "ok": any(tc.name == "ping_tool" for tc in r_tool.tool_calls),
            "tool_calls": [tc.name for tc in r_tool.tool_calls],
            "latency_ms": r_tool.latency_ms,
        }
    except Exception as exc:
        results["checks"]["tool_calling"] = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": sanitize_error_text(str(exc)),
        }

    # 4: Structured JSON + NL Rule Extraction probe
    try:
        r_json = cli.chat(
            messages=[
                {
                    "role": "user",
                    "content": (
                        'Extract into JSON {"ad_id": str, "contribution_usd": float, "fee_usd": float}: '
                        '"Signed contribution is $22 for ad_09 with a one-time $6 setup fee."'
                    ),
                }
            ],
            response_format={"type": "json_object"},
            max_tokens=96,
            trace_tag="preflight_json",
        )
        parsed = json.loads(r_json.content or "{}")
        results["checks"]["structured_json_and_rule_extraction"] = {
            "ok": isinstance(parsed, dict) and parsed.get("contribution_usd") in (22, 22.0),
            "parsed": parsed,
            "latency_ms": r_json.latency_ms,
        }
    except Exception as exc:
        results["checks"]["structured_json_and_rule_extraction"] = {
            "ok": False,
            "error_type": type(exc).__name__,
            "error": sanitize_error_text(str(exc)),
        }

    # 5: Multimodal Image Understanding
    try:
        if sample_image_path and sample_image_path.exists():
            img_bytes = sample_image_path.read_bytes()
        else:
            from PIL import Image

            buf = BytesIO()
            Image.new("RGB", (64, 64), color=(220, 40, 40)).save(buf, format="JPEG")
            img_bytes = buf.getvalue()
        data_url = encode_image_data_url(img_bytes)
        r_vis = cli.chat(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Briefly state the dominant color or subject in this image."},
                        {"type": "image_url", "image_url": {"url": data_url, "detail": "low"}},
                    ],
                }
            ],
            vision=True,
            max_tokens=64,
            trace_tag="preflight_vision",
        )
        results["checks"]["image_understanding"] = {
            "ok": bool(r_vis.content),
            "provider": r_vis.provider,
            "model": r_vis.model,
            "content": (r_vis.content or "")[:120],
            "latency_ms": r_vis.latency_ms,
        }
    except Exception as exc:
        results["checks"]["image_understanding"] = {
            "ok": False,
            "provider": cli.config.vision_provider,
            "model": cli.config.vision_model,
            "error_type": type(exc).__name__,
            "error": sanitize_error_text(str(exc)),
        }

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify configured LLM provider capabilities.")
    parser.add_argument("--preflight", action="store_true", help="Run provider preflight checks.")
    parser.add_argument("--image", type=Path, default=None, help="Optional local image for vision check.")
    args = parser.parse_args()
    if args.preflight:
        out = run_preflight(sample_image_path=args.image)
        print(json.dumps(out, indent=2))
