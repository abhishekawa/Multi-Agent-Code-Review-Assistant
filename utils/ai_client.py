"""AI client wrapper supporting Google Gemini API and Groq API with centralized
credential loading, secret redaction, honest runtime status, and safe fallback.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ENV_PATH = PROJECT_ROOT / ".env"

PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_groq_api_key_here",
    "your_api_key_here",
    "my_configured_secret",
    "replace_me",
    "none",
    "null",
}

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
VALID_PROVIDERS = {"auto", "gemini", "groq"}


def _clean_value(value: Any) -> str:
    """Convert a config value to string, trimming whitespace and matching outer quotes."""
    if value is None:
        return ""
    text = str(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    return text


def _is_usable_key(value: str) -> bool:
    cleaned = _clean_value(value)
    return bool(cleaned) and cleaned.lower() not in PLACEHOLDER_KEYS


def _normalize_model_name(value: str, default: str) -> str:
    cleaned = _clean_value(value)
    if not cleaned:
        return default
    if cleaned.lower().startswith("models/"):
        cleaned = cleaned[len("models/") :].strip()
    return cleaned or default


def _get_streamlit_secrets() -> Tuple[Dict[str, Any], Optional[str]]:
    """Safely read Streamlit secrets as a plain dict without failing outside Streamlit."""
    try:
        import streamlit as st
    except Exception:
        return {}, None

    try:
        secrets_obj = st.secrets
        # Trigger lazy load; missing secrets file is normal during local .env runs.
        raw_dict = dict(secrets_obj.items())
        return raw_dict, None
    except FileNotFoundError:
        return {}, None
    except Exception as exc:
        exc_name = type(exc).__name__
        exc_msg = str(exc)
        if exc_name == "StreamlitSecretNotFoundError" or "no secrets files found" in exc_msg.lower():
            return {}, None
        return {}, f"Could not read Streamlit Secrets ({exc_name}). Verify TOML syntax in App Settings -> Secrets."


def _lookup_secret_value(secrets_dict: Dict[str, Any], key: str, section_hints: Tuple[str, ...] = ()) -> str:
    """Look up a secret key top-level (case-insensitive) or inside optional TOML sections."""
    if not secrets_dict:
        return ""

    # 1. Exact or case-insensitive top-level match
    if key in secrets_dict and not isinstance(secrets_dict[key], dict):
        return _clean_value(secrets_dict[key])
    key_lower = key.lower()
    for k, v in secrets_dict.items():
        if str(k).lower() == key_lower and not isinstance(v, dict):
            return _clean_value(v)

    # 2. Optional nested TOML tables (e.g., [gemini] api_key = "...", [ai] provider = "...")
    for section in section_hints:
        for k, v in secrets_dict.items():
            if str(k).lower() == section.lower() and isinstance(v, dict):
                if key in v:
                    return _clean_value(v[key])
                for sk, sv in v.items():
                    sk_low = str(sk).lower()
                    if sk_low == key_lower or (
                        key_lower.endswith("_api_key") and sk_low == "api_key"
                    ) or (
                        key_lower.endswith("_model") and sk_low == "model"
                    ) or (
                        key_lower == "ai_provider" and sk_low == "provider"
                    ):
                        return _clean_value(sv)
    return ""


@dataclass
class AIConfig:
    """Centralized, non-secret-exposing AI configuration resolved from Secrets or .env."""

    provider_preference: str = "auto"
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    groq_api_key: str = ""
    groq_model: str = DEFAULT_GROQ_MODEL
    gemini_key_source: str = "none"
    groq_key_source: str = "none"
    provider_source: str = "default"
    model_source: str = "default"
    config_warnings: List[str] = field(default_factory=list)


def load_ai_config(env_path: Optional[Path] = None) -> AIConfig:
    """Load AI configuration from Streamlit Secrets (deployment) and .env / env vars (local).

    Streamlit Secrets take precedence over empty/placeholder environment values so deployed
    apps always honor App Settings -> Secrets. Real API key values are never included in
    warnings or status metadata.
    """
    target_env = Path(env_path) if env_path else PROJECT_ENV_PATH
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)
    else:
        load_dotenv(override=False)

    warnings: List[str] = []
    secrets_dict, secrets_error = _get_streamlit_secrets()
    if secrets_error:
        warnings.append(secrets_error)

    def resolve_setting(
        name: str,
        default: str = "",
        is_secret: bool = False,
        section_hints: Tuple[str, ...] = (),
    ) -> Tuple[str, str]:
        sec_val = _lookup_secret_value(secrets_dict, name, section_hints=section_hints)
        env_val = _clean_value(os.getenv(name))

        if is_secret:
            if _is_usable_key(sec_val):
                return sec_val, "streamlit_secrets"
            if _is_usable_key(env_val):
                return env_val, "env"
            if sec_val and not _is_usable_key(sec_val):
                warnings.append(f"{name} in Streamlit Secrets looks like a placeholder value.")
            elif env_val and not _is_usable_key(env_val):
                warnings.append(f"{name} in environment/.env looks like a placeholder value.")
            return "", "none"

        if sec_val:
            return sec_val, "streamlit_secrets"
        if env_val:
            return env_val, "env"
        return default, "default"

    raw_provider, provider_source = resolve_setting(
        "AI_PROVIDER", default="auto", section_hints=("ai", "general")
    )
    provider = raw_provider.lower()
    if provider not in VALID_PROVIDERS:
        warnings.append(f"Unsupported AI_PROVIDER '{raw_provider}'. Falling back to 'auto'.")
        provider = "auto"

    gemini_key, gemini_key_source = resolve_setting(
        "GEMINI_API_KEY", is_secret=True, section_hints=("gemini", "google", "google_gemini")
    )
    raw_gemini_model, gemini_model_source = resolve_setting(
        "GEMINI_MODEL", default=DEFAULT_GEMINI_MODEL, section_hints=("gemini", "google", "google_gemini")
    )
    gemini_model = _normalize_model_name(raw_gemini_model, DEFAULT_GEMINI_MODEL)

    groq_key, groq_key_source = resolve_setting(
        "GROQ_API_KEY", is_secret=True, section_hints=("groq",)
    )
    raw_groq_model, groq_model_source = resolve_setting(
        "GROQ_MODEL", default=DEFAULT_GROQ_MODEL, section_hints=("groq",)
    )
    groq_model = _normalize_model_name(raw_groq_model, DEFAULT_GROQ_MODEL)

    if provider == "gemini" and not gemini_key:
        warnings.append("AI_PROVIDER is set to 'gemini', but no usable GEMINI_API_KEY was found.")
    elif provider == "groq" and not groq_key:
        warnings.append("AI_PROVIDER is set to 'groq', but no usable GROQ_API_KEY was found.")

    active_model_source = gemini_model_source if (gemini_key or provider == "gemini") else groq_model_source

    return AIConfig(
        provider_preference=provider,
        gemini_api_key=gemini_key,
        gemini_model=gemini_model,
        groq_api_key=groq_key,
        groq_model=groq_model,
        gemini_key_source=gemini_key_source,
        groq_key_source=groq_key_source,
        provider_source=provider_source,
        model_source=active_model_source,
        config_warnings=warnings,
    )


def redact_secrets(text: str, secrets: Optional[List[str]] = None) -> str:
    """Scrub any API key values or query-string credentials from diagnostic text."""
    safe = str(text or "")
    for secret in secrets or []:
        if secret and len(secret) >= 6:
            safe = safe.replace(secret, "[REDACTED]")
    safe = re.sub(r"([?&](?:key|api_key|token)=)[^&\s'\"]+", r"\1[REDACTED]", safe, flags=re.IGNORECASE)
    safe = re.sub(r"\bAIza[0-9A-Za-z\-_]{20,}\b", "[REDACTED]", safe)
    safe = re.sub(r"\bgsk_[0-9A-Za-z\-_]{20,}\b", "[REDACTED]", safe)
    return safe


def _extract_json_text(raw_text: str) -> str:
    """Extract a JSON object string from raw LLM output."""
    text = (raw_text or "").strip()
    if not text:
        return ""

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    if text.startswith("{") or text.startswith("["):
        return text

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]

    return text


def _classify_error(exc: Exception) -> str:
    """Classify common API failures for safe, actionable user-facing diagnostics."""
    msg = str(exc).lower()
    if any(
        k in msg
        for k in (
            "api_key_invalid",
            "api key not valid",
            "invalid api key",
            "unauthenticated",
            "permission_denied",
            "authentication",
            "401",
            "403",
            "invalid_api_key",
            "api key expired",
        )
    ):
        return "invalid_api_key"
    if any(
        k in msg
        for k in ("429", "rate limit", "rate_limit", "quota", "resource_exhausted", "too many requests")
    ):
        return "rate_limit"
    if any(k in msg for k in ("timeout", "timed out", "deadline exceeded", "deadline_exceeded")):
        return "timeout"
    if any(
        k in msg
        for k in (
            "404",
            "not_found",
            "not found",
            "unsupported model",
            "model is not found",
            "no longer available",
            "deprecated",
            "does not exist",
        )
    ):
        return "model_error"
    if any(k in msg for k in ("connection", "network", "dns", "nodename", "unreachable", "ssl", "getaddrinfo")):
        return "network_error"
    if "model" in msg and ("invalid" in msg or "unsupported" in msg):
        return "model_error"
    return "api_error"


def _extract_gemini_text(response: Any) -> Tuple[str, str]:
    """Safely extract text from a google-genai GenerateContentResponse with empty-reason hints."""
    try:
        raw = getattr(response, "text", None)
        if isinstance(raw, str) and raw.strip():
            return raw, ""
    except Exception:
        pass

    # Inspect candidates / prompt feedback when .text is empty or raises ValueError.
    detail_parts: List[str] = []
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        first = candidates[0]
        finish_reason = getattr(first, "finish_reason", None)
        if finish_reason:
            detail_parts.append(f"finish_reason={finish_reason}")
        content = getattr(first, "content", None)
        parts = getattr(content, "parts", None) or []
        collected = []
        for part in parts:
            txt = getattr(part, "text", None)
            if isinstance(txt, str) and txt.strip() and not getattr(part, "thought", False):
                collected.append(txt)
        if collected:
            return "".join(collected), ""

    feedback = getattr(response, "prompt_feedback", None)
    block_reason = getattr(feedback, "block_reason", None) if feedback else None
    if block_reason:
        detail_parts.append(f"block_reason={block_reason}")

    return "", "; ".join(detail_parts)


@dataclass
class AIResponse:
    """Structured result returned by an AI client call."""

    ok: bool
    data: Optional[Dict[str, Any]] = None
    raw_text: str = ""
    provider: str = "none"
    model: str = ""
    error: str = ""
    error_type: str = ""
    warnings: List[str] = field(default_factory=list)


class AIClient:
    """Unified AI client for Google Gemini and Groq with JSON validation and error handling."""

    def __init__(self, timeout_seconds: int = 45, config: Optional[AIConfig] = None) -> None:
        self.timeout_seconds = timeout_seconds
        self.config = config if config is not None else load_ai_config()
        self.provider_preference = self.config.provider_preference
        self.gemini_api_key = self.config.gemini_api_key
        self.gemini_model = self.config.gemini_model
        self.groq_api_key = self.config.groq_api_key
        self.groq_model = self.config.groq_model

        # Runtime telemetry so UI only claims "Active" after a real successful API call.
        self.calls_attempted: int = 0
        self.calls_succeeded: int = 0
        self.calls_failed: int = 0
        self.last_error: str = ""
        self.last_error_type: str = ""
        self.last_used_provider: str = ""
        self.last_used_model: str = ""

    def _secret_values(self) -> List[str]:
        return [s for s in (self.gemini_api_key, self.groq_api_key) if s]

    def _active_provider(self) -> Optional[str]:
        has_gemini = _is_usable_key(self.gemini_api_key)
        has_groq = _is_usable_key(self.groq_api_key)

        if self.provider_preference == "gemini":
            return "gemini" if has_gemini else None
        if self.provider_preference == "groq":
            return "groq" if has_groq else None

        # auto mode
        if has_gemini:
            return "gemini"
        if has_groq:
            return "groq"
        return None

    def _credential_source(self, provider: Optional[str]) -> str:
        if provider == "gemini":
            return self.config.gemini_key_source
        if provider == "groq":
            return self.config.groq_key_source
        return "none"

    def _record_result(self, resp: AIResponse) -> AIResponse:
        if resp.error_type == "not_configured":
            return resp
        self.calls_attempted += 1
        if resp.ok:
            self.calls_succeeded += 1
            self.last_used_provider = resp.provider
            self.last_used_model = resp.model
        else:
            self.calls_failed += 1
            self.last_error = redact_secrets(resp.error, self._secret_values())
            self.last_error_type = resp.error_type
        return resp

    def get_status(self) -> Dict[str, Any]:
        """Return safe runtime and configuration metadata without ever exposing secret keys."""
        provider = self._active_provider()
        cred_source = self._credential_source(provider)
        source_label = {
            "streamlit_secrets": "Streamlit Secrets",
            "env": ".env / Environment",
            "none": "Not Configured",
        }.get(cred_source, cred_source)

        if provider is None:
            return {
                "available": False,
                "configured": False,
                "verified": False,
                "operating_mode": "Offline Static Analysis",
                "provider": "Offline Static Analysis",
                "provider_id": "none",
                "model": "Local AST / Pylint / Flake8 / Bandit",
                "credential_source": "Not Configured",
                "calls_attempted": self.calls_attempted,
                "calls_succeeded": self.calls_succeeded,
                "calls_failed": self.calls_failed,
                "last_error": "",
                "last_error_type": "not_configured",
                "config_warnings": list(self.config.config_warnings),
                "reason": "No usable GEMINI_API_KEY or GROQ_API_KEY found in Streamlit Secrets or .env.",
            }

        provider_label = "Google Gemini" if provider == "gemini" else "Groq"
        short_label = "Gemini" if provider == "gemini" else "Groq"
        model_name = self.gemini_model if provider == "gemini" else self.groq_model

        if self.calls_succeeded > 0:
            operating_mode = f"{short_label} AI Active"
            verified = True
            reason = f"Verified: {self.calls_succeeded} API call(s) succeeded using {model_name}."
        elif self.calls_failed > 0:
            operating_mode = f"{short_label} API Error"
            verified = False
            reason = self.last_error or f"{provider_label} API call failed. Local static analysis was used as fallback."
        else:
            operating_mode = f"{short_label} Configured (Unverified)"
            verified = False
            reason = f"Credentials loaded from {source_label}; will be verified when you run a code review."

        return {
            "available": True,
            "configured": True,
            "verified": verified,
            "operating_mode": operating_mode,
            "provider": provider_label,
            "provider_id": provider,
            "model": model_name,
            "credential_source": source_label,
            "calls_attempted": self.calls_attempted,
            "calls_succeeded": self.calls_succeeded,
            "calls_failed": self.calls_failed,
            "last_error": self.last_error,
            "last_error_type": self.last_error_type,
            "config_warnings": list(self.config.config_warnings),
            "reason": reason,
        }

    def is_available(self) -> bool:
        return self._active_provider() is not None

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        required_keys: Optional[List[str]] = None,
        temperature: float = 0.2,
    ) -> AIResponse:
        """Call the configured AI provider and validate that the reply is a JSON object."""
        provider = self._active_provider()
        if provider is None:
            return AIResponse(
                ok=False,
                provider="none",
                error="AI API key not configured. Running Offline Static Analysis.",
                error_type="not_configured",
            )

        if provider == "gemini":
            resp = self._call_gemini_json(system_prompt, user_prompt, required_keys, temperature)
        else:
            resp = self._call_groq_json(system_prompt, user_prompt, required_keys, temperature)
        return self._record_result(resp)

    def _call_gemini_json(
        self,
        system_prompt: str,
        user_prompt: str,
        required_keys: Optional[List[str]],
        temperature: float,
    ) -> AIResponse:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            return AIResponse(
                ok=False,
                provider="gemini",
                model=self.gemini_model,
                error=f"google-genai SDK is not installed ({type(exc).__name__}). Check requirements.txt.",
                error_type="missing_dependency",
            )

        try:
            http_options = types.HttpOptions(timeout=self.timeout_seconds * 1000)
            client = genai.Client(api_key=self.gemini_api_key, http_options=http_options)
            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                response_mime_type="application/json",
                max_output_tokens=8192,
            )
            response = client.models.generate_content(
                model=self.gemini_model,
                contents=user_prompt,
                config=config,
            )
            raw_text, empty_hint = _extract_gemini_text(response)
            if not raw_text:
                detail = f" ({empty_hint})" if empty_hint else ""
                return AIResponse(
                    ok=False,
                    provider="gemini",
                    model=self.gemini_model,
                    error=f"Google Gemini returned an empty response{detail}. Falling back to local analysis.",
                    error_type="invalid_response",
                )
            return self._parse_and_validate(
                raw_text,
                "gemini",
                self.gemini_model,
                required_keys,
                secrets=self._secret_values(),
            )
        except Exception as exc:
            error_type = _classify_error(exc)
            friendly = self._friendly_error(
                "Google Gemini",
                error_type,
                str(exc),
                model=self.gemini_model,
                secrets=self._secret_values(),
            )
            return AIResponse(
                ok=False,
                provider="gemini",
                model=self.gemini_model,
                error=friendly,
                error_type=error_type,
            )

    def _call_groq_json(
        self,
        system_prompt: str,
        user_prompt: str,
        required_keys: Optional[List[str]],
        temperature: float,
    ) -> AIResponse:
        try:
            from groq import Groq
        except ImportError as exc:
            return AIResponse(
                ok=False,
                provider="groq",
                model=self.groq_model,
                error=f"groq SDK is not installed ({type(exc).__name__}). Check requirements.txt.",
                error_type="missing_dependency",
            )

        try:
            client = Groq(api_key=self.groq_api_key, timeout=self.timeout_seconds)
            completion = client.chat.completions.create(
                model=self.groq_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                response_format={"type": "json_object"},
            )
            raw_text = completion.choices[0].message.content or ""
            return self._parse_and_validate(
                raw_text,
                "groq",
                self.groq_model,
                required_keys,
                secrets=self._secret_values(),
            )
        except Exception as exc:
            error_type = _classify_error(exc)
            friendly = self._friendly_error(
                "Groq",
                error_type,
                str(exc),
                model=self.groq_model,
                secrets=self._secret_values(),
            )
            return AIResponse(
                ok=False,
                provider="groq",
                model=self.groq_model,
                error=friendly,
                error_type=error_type,
            )

    @staticmethod
    def _friendly_error(
        provider_label: str,
        error_type: str,
        raw_msg: str,
        model: str = "",
        secrets: Optional[List[str]] = None,
    ) -> str:
        safe_raw = redact_secrets(raw_msg, secrets)
        short_msg = safe_raw.strip().splitlines()[0][:240] if safe_raw else ""
        if error_type == "invalid_api_key":
            return (
                f"{provider_label} rejected the configured API key (invalid, revoked, or unauthorized). "
                "Verify GEMINI_API_KEY/GROQ_API_KEY in Streamlit Cloud Secrets or your local .env file."
            )
        if error_type == "rate_limit":
            return (
                f"{provider_label} API quota or rate limit exceeded. "
                "Wait briefly or check your free-tier quota; local static analysis completed as fallback."
            )
        if error_type == "timeout":
            return f"{provider_label} API request timed out. Local static analysis was used as fallback."
        if error_type == "network_error":
            return f"Could not reach {provider_label} API over the network ({short_msg}). Local analysis was used."
        if error_type == "model_error":
            model_hint = f" '{model}'" if model else ""
            return (
                f"Configured {provider_label} model{model_hint} is unavailable or unsupported "
                f"({short_msg}). Check GEMINI_MODEL/GROQ_MODEL."
            )
        return f"{provider_label} API error: {short_msg}"

    @staticmethod
    def _parse_and_validate(
        raw_text: str,
        provider: str,
        model: str,
        required_keys: Optional[List[str]],
        secrets: Optional[List[str]] = None,
    ) -> AIResponse:
        safe_raw = redact_secrets(raw_text, secrets)
        extracted = _extract_json_text(safe_raw)
        if not extracted:
            return AIResponse(
                ok=False,
                raw_text="",
                provider=provider,
                model=model,
                error="AI returned an empty response.",
                error_type="invalid_response",
            )
        try:
            parsed = json.loads(extracted)
        except json.JSONDecodeError as exc:
            return AIResponse(
                ok=False,
                raw_text=safe_raw[:500],
                provider=provider,
                model=model,
                error=f"AI returned malformed JSON ({exc.msg} at position {exc.pos}). Falling back to local rules.",
                error_type="invalid_json",
            )

        if not isinstance(parsed, dict):
            return AIResponse(
                ok=False,
                raw_text=safe_raw[:500],
                provider=provider,
                model=model,
                error="AI response JSON was not an object. Falling back to local rules.",
                error_type="invalid_schema",
            )

        warnings: List[str] = []
        if required_keys:
            missing = [key for key in required_keys if key not in parsed]
            if missing:
                warnings.append(f"AI response omitted expected keys: {', '.join(missing)}")

        return AIResponse(
            ok=True,
            data=parsed,
            raw_text=safe_raw,
            provider=provider,
            model=model,
            warnings=warnings,
        )
