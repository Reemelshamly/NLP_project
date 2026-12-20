"""LLM client for the Contexta agent workflow.

Supports Groq, OpenAI, and OpenRouter providers.

Configure via environment variables or ``.env``::

    CTX_LLM_PROVIDER=groq          # or "openai" or "openrouter"
    CTX_LLM_FALLBACK_PROVIDER=openrouter  # optional Groq rate-limit fallback
    GROQ_API_KEY=gsk_...           # required when provider is groq
    # OPENAI_API_KEY=sk-...        # required when provider is openai
    # OPENROUTER_API_KEY=sk-or-... # required when provider is openrouter
    CTX_LLM_MODEL=openai/gpt-oss-20b
    # CTX_LLM_MODEL=gpt-4o-mini
"""

from __future__ import annotations

import os
from typing import Dict, List

# Load .env so provider API keys are available without exporting.
try:  # pragma: no cover - optional dependency
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

try:  # pragma: no cover - optional dependency
    from groq import Groq, RateLimitError as _GroqRateLimitError

    _GROQ_AVAILABLE = True
except Exception:  # pragma: no cover
    Groq = None  # type: ignore[assignment,misc]
    _GROQ_AVAILABLE = False

    class _GroqRateLimitError(Exception):
        pass

try:  # pragma: no cover - optional dependency
    from openai import OpenAI

    _OPENAI_AVAILABLE = True
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment,misc]
    _OPENAI_AVAILABLE = False


class LLMClient:
    """Thin wrapper around Groq, OpenAI, and OpenRouter chat completions.

    The public contract is a single method::

        generate(messages: List[Dict[str, str]]) -> str
    """

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        temperature: float = 0.2,
    ) -> None:
        self.provider = (
            provider or os.getenv("CTX_LLM_PROVIDER") or "groq"
        ).lower()
        configured_model = model or os.getenv("CTX_LLM_MODEL")
        self.model = configured_model or (
            "openai/gpt-oss-20b"
            if self.provider in ("groq", "openrouter")
            else "gpt-4o-mini"
        )
        self.temperature = temperature
        self.fallback_provider = (
            os.getenv("CTX_LLM_FALLBACK_PROVIDER") or ""
        ).strip().lower()
        self.fallback_model = (
            os.getenv("CTX_LLM_FALLBACK_MODEL") or self.model
        )
        self._fallback_client = None

        if self.fallback_provider and self.fallback_provider != "openrouter":
            raise ValueError(
                "Unsupported CTX_LLM_FALLBACK_PROVIDER. Use 'openrouter'."
            )

        if self.provider == "groq":
            if not _GROQ_AVAILABLE:
                raise ImportError("groq package is not installed.")
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY is not set. Add it to your environment or .env file."
                )
            self._client = Groq(api_key=api_key)
            self._backend = "groq"
        elif self.provider == "openai":
            if not _OPENAI_AVAILABLE:
                raise ImportError("openai package is not installed.")
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY is not set. Add it to your environment or .env file."
                )
            self._client = OpenAI(api_key=api_key)
            self._backend = "openai"
        elif self.provider == "openrouter":
            if not _OPENAI_AVAILABLE:
                raise ImportError(
                    "openai package is required for the OpenRouter provider."
                )
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise ValueError(
                    "OPENROUTER_API_KEY is not set. Add it to your "
                    "environment or .env file."
                )
            self._client = OpenAI(
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1",
                default_headers={"X-OpenRouter-Title": "Contexta"},
            )
            self._backend = "openrouter"
        else:
            raise ValueError(
                f"Unsupported LLM provider: {self.provider}. "
                "Use 'groq', 'openai', or 'openrouter'."
            )

    def generate(self, messages: List[Dict[str, str]]) -> str:
        """Return a text completion for the given chat messages."""
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list.")
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("Every message must be a dictionary.")
            if "role" not in message or "content" not in message:
                raise ValueError("Every message must contain 'role' and 'content'.")

        if self._backend == "groq":
            try:
                return self._generate_groq(messages)
            except _GroqRateLimitError:
                if self.fallback_provider != "openrouter":
                    raise
                return self._generate_openai_compatible(
                    messages,
                    fallback=True,
                )
        return self._generate_openai_compatible(messages)

    # ------------------------------------------------------------------
    # Providers
    # ------------------------------------------------------------------
    def _generate_groq(self, messages: List[Dict[str, str]]) -> str:
        request_arguments = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if self.model.startswith("openai/gpt-oss-"):
            request_arguments["include_reasoning"] = False
            request_arguments["reasoning_effort"] = "low"

        response = self._client.chat.completions.create(  # type: ignore[attr-defined]
            **request_arguments,
        )
        choice = response.choices[0]
        content = getattr(choice.message, "content", None)
        if not isinstance(content, str) or not content.strip():
            finish_reason = getattr(choice, "finish_reason", "unknown")
            raise ValueError(
                "Groq returned no final text "
                f"(finish_reason={finish_reason!r})."
            )
        return content.strip()

    def _generate_openai_compatible(
        self,
        messages: List[Dict[str, str]],
        *,
        fallback: bool = False,
    ) -> str:
        if fallback:
            if not _OPENAI_AVAILABLE:
                raise ImportError(
                    "openai package is required for the OpenRouter fallback."
                )
            api_key = os.getenv("OPENROUTER_API_KEY")
            if not api_key:
                raise ValueError(
                    "OPENROUTER_API_KEY is not set. Add it to your "
                    "environment or .env file to enable the fallback."
                )
            if self._fallback_client is None:
                self._fallback_client = OpenAI(
                    api_key=api_key,
                    base_url="https://openrouter.ai/api/v1",
                    default_headers={"X-OpenRouter-Title": "Contexta"},
                )
            client = self._fallback_client
            model = self.fallback_model
        else:
            client = self._client
            model = self.model

        response = client.chat.completions.create(  # type: ignore[attr-defined]
            model=model,
            messages=messages,  # type: ignore[arg-type]
            temperature=self.temperature,
        )
        choice = response.choices[0]
        content = getattr(choice.message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise ValueError(
                "OpenAI-compatible provider returned an empty completion."
            )
        return content.strip()
