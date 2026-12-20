"""LLM client for the Contexta agent workflow.

Supports Groq and OpenAI-compatible providers, including OpenRouter.

Configure via environment variables or ``.env``::

    CTX_LLM_PROVIDER=groq          # "groq" (default), "openai", or "openrouter"
    GROQ_API_KEY=gsk_...           # required when provider is groq
    # OPENAI_API_KEY=sk-...        # required when provider is openai
    # OPENROUTER_API_KEY=sk-or-... # required for OpenRouter
    # CTX_LLM_FALLBACK_PROVIDER=openrouter
    CTX_LLM_MODEL=openai/gpt-oss-20b
    # CTX_LLM_MODEL=gpt-4o-mini
"""

from __future__ import annotations

import os
from typing import Dict, List

# Load .env so GROQ_API_KEY / OPENAI_API_KEY are available without exporting.
try:  # pragma: no cover - optional dependency
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass

try:  # pragma: no cover - optional dependency
    from langchain_groq import ChatGroq

    _GROQ_AVAILABLE = True
except Exception:  # pragma: no cover
    ChatGroq = None  # type: ignore[assignment,misc]
    _GROQ_AVAILABLE = False

try:  # pragma: no cover - optional dependency
    from langchain_openai import ChatOpenAI

    _OPENAI_AVAILABLE = True
except Exception:  # pragma: no cover
    ChatOpenAI = None  # type: ignore[assignment,misc]
    _OPENAI_AVAILABLE = False

try:  # pragma: no cover - optional dependency
    from openai import OpenAI

    _OPENAI_SDK_AVAILABLE = True
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment,misc]
    _OPENAI_SDK_AVAILABLE = False

try:  # pragma: no cover - optional dependency
    from groq import RateLimitError as GroqRateLimitError

    _GROQ_RATE_LIMIT_ERRORS = (GroqRateLimitError,)
except ImportError:  # pragma: no cover
    _GROQ_RATE_LIMIT_ERRORS = ()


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
            if self.provider in {"groq", "openrouter"}
            else "gpt-4o-mini"
        )
        self.temperature = temperature
        self._fallback_client = None
        self._fallback_provider = ""
        self._fallback_model = ""

        if self.provider == "groq":
            if not _GROQ_AVAILABLE:
                raise ImportError("langchain-groq package is not installed.")
            api_key = os.getenv("GROQ_API_KEY")
            if not api_key:
                raise ValueError(
                    "GROQ_API_KEY is not set. Add it to your environment or .env file."
                )
            self._client = ChatGroq(
                api_key=api_key,
                model_name=self.model,
                temperature=self.temperature,
            )
            self._backend = "groq"
            self._fallback_provider = (
                os.getenv("CTX_LLM_FALLBACK_PROVIDER") or ""
            ).strip().lower()
            if self._fallback_provider not in {"", "openrouter"}:
                raise ValueError(
                    "Unsupported fallback provider: "
                    f"{self._fallback_provider}. Use 'openrouter'."
                )
            self._fallback_model = (
                os.getenv("CTX_LLM_FALLBACK_MODEL") or self.model
            )
        elif self.provider == "openai":
            if not _OPENAI_AVAILABLE:
                raise ImportError("langchain-openai package is not installed.")
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY is not set. Add it to your environment or .env file."
                )
            self._client = ChatOpenAI(
                api_key=api_key,
                model=self.model,
                temperature=self.temperature,
            )
            self._backend = "openai"
        elif self.provider == "openrouter":
            self._client = self._create_openrouter_client()
            self._backend = "openrouter"
        else:
            raise ValueError(
                f"Unsupported LLM provider: {self.provider}. "
                "Use 'groq', 'openai', or 'openrouter'."
            )

    @staticmethod
    def _create_openrouter_client():
        if not _OPENAI_SDK_AVAILABLE:
            raise ImportError(
                "openai package is required for the OpenRouter provider."
            )
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. Add it to your environment or .env file."
            )
        return OpenAI(
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
        )

    def _generate_openrouter(
        self,
        client,
        model: str,
        messages: List[Dict[str, str]],
    ) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=self.temperature,
        )
        choices = getattr(response, "choices", None)
        if not choices:
            raise ValueError("OpenRouter returned no completion choices.")
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("OpenRouter returned an empty completion.")
        return content.strip()

    def generate(self, messages: List[Dict[str, str]]) -> str:
        """Return a text completion for the given chat messages."""
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list.")
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("Every message must be a dictionary.")
            if "role" not in message or "content" not in message:
                raise ValueError("Every message must contain 'role' and 'content'.")

        langchain_messages = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
        ]

        if self._backend == "openrouter":
            return self._generate_openrouter(
                self._client,
                self.model,
                langchain_messages,
            )

        try:
            response = self._client.invoke(langchain_messages)
        except _GROQ_RATE_LIMIT_ERRORS:
            if self._fallback_provider != "openrouter":
                raise
            if self._fallback_client is None:
                self._fallback_client = self._create_openrouter_client()
            return self._generate_openrouter(
                self._fallback_client,
                self._fallback_model,
                langchain_messages,
            )

        content = getattr(response, "content", None)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("LLM returned an empty completion.")

        return content.strip()
