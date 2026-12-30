"""AI client wrapper supporting Google Gemini API and Groq API with graceful fallback."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_groq_api_key_here",
    "your_api_key_here",
    "replace_me",
}

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


def _read_setting(name: str, default: str = "") -> str:
    """Read a config value from environment variables or Streamlit secrets."""
    env_val = os.getenv(name)
    if env_val is not None and env_val.strip():
        return env_val.strip()

    try:
        import streamlit as st

        if name in st.secrets:
            secret_val = str(st.secrets[name]).strip()
            if secret_val:
                return secret_val
    except Exception:
        # Streamlit may not be initialized (e.g., pytest or CLI mode).
        pass

    return default


def _is_usable_key(value: str) -> bool:
    return bool(value) and value.strip().lower() not in PLACEHOLDER_KEYS


def _extract_json_text(raw_text: str) -> str:
    """Extract a JSON object or array string from raw LLM output."""
    text = (raw_text or "").strip()
    if not text:
        return ""

    # Strip ```json ... ``` or ``` ... ``` fences if present.
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    if text.startswith("{") or text.startswith("["):
        return text

    # Fallback: locate the outermost JSON object.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]

    return text


def _classify_error(exc: Exception) -> str:
    """Classify common API failures for user-friendly reporting."""
    msg = str(exc).lower()
    if any(k in msg for k in ("401", "403", "api key not valid", "invalid api key", "unauthenticated", "permission_denied", "authentication")):
        return "invalid_api_key"
    if any(k in msg for k in ("429", "rate limit", "quota", "resource_exhausted", "too many requests")):
        return "rate_limit"
    if any(k in msg for k in ("timeout", "timed out", "deadline exceeded")):
        return "timeout"
    if any(k in msg for k in ("connection", "network", "dns", "nodename", "unreachable")):
        return "network_error"
    if any(k in msg for k in ("not found", "model", "deprecated")):
        return "model_error"
    return "api_error"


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

    def __init__(self, timeout_seconds: int = 45) -> None:
        self.timeout_seconds = timeout_seconds
        self.provider_preference = _read_setting("AI_PROVIDER", "auto").lower()
        self.gemini_api_key = _read_setting("GEMINI_API_KEY")
        self.gemini_model = _read_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.groq_api_key = _read_setting("GROQ_API_KEY")
        self.groq_model = _read_setting("GROQ_MODEL", DEFAULT_GROQ_MODEL)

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

    def get_status(self) -> Dict[str, Any]:
        """Return safe status metadata without ever exposing secret keys."""
        provider = self._active_provider()
        if provider == "gemini":
            return {
                "available": True,
                "provider": "Google Gemini",
                "provider_id": "gemini",
                "model": self.gemini_model,
                "reason": "Configured and ready.",
            }
        if provider == "groq":
            return {
                "available": True,
                "provider": "Groq",
                "provider_id": "groq",
                "model": self.groq_model,
                "reason": "Configured and ready.",
            }
        return {
            "available": False,
            "provider": "Offline (Static Analysis)",
            "provider_id": "none",
            "model": "Local AST / Pylint / Flake8 / Bandit",
            "reason": "No GEMINI_API_KEY or GROQ_API_KEY configured. Add a key in .env or Streamlit Secrets to enable AI-powered insights.",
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
                error="AI API key not configured. Falling back to local static analysis.",
                error_type="not_configured",
            )

        if provider == "gemini":
            return self._call_gemini_json(system_prompt, user_prompt, required_keys, temperature)
        return self._call_groq_json(system_prompt, user_prompt, required_keys, temperature)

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
                error=f"google-genai package is not installed: {exc}",
                error_type="missing_dependency",
            )

        try:
            client = genai.Client(api_key=self.gemini_api_key)
            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                response_mime_type="application/json",
            )
            response = client.models.generate_content(
                model=self.gemini_model,
                contents=user_prompt,
                config=config,
            )
            raw_text = getattr(response, "text", "") or ""
            return self._parse_and_validate(raw_text, "gemini", self.gemini_model, required_keys)
        except Exception as exc:
            error_type = _classify_error(exc)
            friendly = self._friendly_error("Google Gemini", error_type, str(exc))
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
                error=f"groq package is not installed: {exc}",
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
            return self._parse_and_validate(raw_text, "groq", self.groq_model, required_keys)
        except Exception as exc:
            error_type = _classify_error(exc)
            friendly = self._friendly_error("Groq", error_type, str(exc))
            return AIResponse(
                ok=False,
                provider="groq",
                model=self.groq_model,
                error=friendly,
                error_type=error_type,
            )

    @staticmethod
    def _friendly_error(provider_label: str, error_type: str, raw_msg: str) -> str:
        short_msg = raw_msg.strip().splitlines()[0][:240] if raw_msg else ""
        if error_type == "invalid_api_key":
            return f"{provider_label} rejected the API key. Check your .env file or Streamlit Cloud Secrets."
        if error_type == "rate_limit":
            return f"{provider_label} rate limit or quota reached. Please wait briefly and try again. Local analysis still completed."
        if error_type == "timeout":
            return f"{provider_label} request timed out. Falling back to local analysis."
        if error_type == "network_error":
            return f"Could not reach {provider_label} API over the network. Falling back to local analysis."
        if error_type == "model_error":
            return f"Configured {provider_label} model is unavailable ({short_msg}). Check GEMINI_MODEL/GROQ_MODEL."
        return f"{provider_label} API error: {short_msg}"

    @staticmethod
    def _parse_and_validate(
        raw_text: str,
        provider: str,
        model: str,
        required_keys: Optional[List[str]],
    ) -> AIResponse:
        extracted = _extract_json_text(raw_text)
        if not extracted:
            return AIResponse(
                ok=False,
                raw_text=raw_text,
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
                raw_text=raw_text,
                provider=provider,
                model=model,
                error=f"AI returned invalid JSON ({exc.msg}).",
                error_type="invalid_json",
            )

        if not isinstance(parsed, dict):
            return AIResponse(
                ok=False,
                raw_text=raw_text,
                provider=provider,
                model=model,
                error="AI response JSON was not an object.",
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
            raw_text=raw_text,
            provider=provider,
            model=model,
            warnings=warnings,
        )
