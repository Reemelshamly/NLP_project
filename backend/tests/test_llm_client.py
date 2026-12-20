from types import SimpleNamespace

import pytest

from backend.app import llm_client


class FakeProviderClient:
    def __init__(self, api_key, **kwargs):
        self.api_key = api_key
        self.kwargs = kwargs
        self.chat = SimpleNamespace(
            completions=FakeCompletions("Fallback response.")
        )


class FakeCompletions:
    def __init__(self, content, finish_reason="stop", exception=None):
        self.content = content
        self.finish_reason = finish_reason
        self.exception = exception
        self.arguments = None

    def create(self, **arguments):
        self.arguments = arguments
        if self.exception is not None:
            raise self.exception
        choice = SimpleNamespace(
            message=SimpleNamespace(content=self.content),
            finish_reason=self.finish_reason,
        )
        return SimpleNamespace(choices=[choice])


def create_groq_client(monkeypatch, model="openai/gpt-oss-20b", content="OK"):
    monkeypatch.setenv("CTX_LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("CTX_LLM_MODEL", model)
    monkeypatch.setattr(llm_client, "_GROQ_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "Groq", FakeProviderClient)

    client = llm_client.LLMClient()
    completions = FakeCompletions(content)
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    return client, completions


def test_groq_client_uses_current_default_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("CTX_LLM_MODEL", raising=False)
    monkeypatch.setattr(llm_client, "_GROQ_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "Groq", FakeProviderClient)

    client = llm_client.LLMClient()

    assert client.model == "openai/gpt-oss-20b"


def test_gpt_oss_requests_final_text_without_reasoning(monkeypatch):
    client, completions = create_groq_client(monkeypatch)

    assert client.generate([{"role": "user", "content": "Summarize this."}]) == "OK"
    assert completions.arguments["include_reasoning"] is False
    assert completions.arguments["reasoning_effort"] == "low"


def test_groq_rate_limit_uses_openrouter_fallback(monkeypatch):
    class FakeRateLimitError(Exception):
        pass

    monkeypatch.setattr(llm_client, "_GroqRateLimitError", FakeRateLimitError)
    monkeypatch.setenv("CTX_LLM_FALLBACK_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    monkeypatch.setattr(llm_client, "_OPENAI_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "OpenAI", FakeProviderClient)
    client, groq_completions = create_groq_client(monkeypatch)
    groq_completions.exception = FakeRateLimitError("quota exceeded")

    result = client.generate([{"role": "user", "content": "Hello"}])

    assert result == "Fallback response."
    assert groq_completions.arguments["model"] == "openai/gpt-oss-20b"
    assert client._fallback_client.kwargs["base_url"] == (
        "https://openrouter.ai/api/v1"
    )
    assert client._fallback_client.chat.completions.arguments["model"] == (
        "openai/gpt-oss-20b"
    )


def test_groq_non_rate_limit_error_does_not_use_fallback(monkeypatch):
    monkeypatch.setenv("CTX_LLM_FALLBACK_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    monkeypatch.setattr(llm_client, "OpenAI", FakeProviderClient)
    client, groq_completions = create_groq_client(monkeypatch)
    groq_completions.exception = RuntimeError("unexpected provider error")

    with pytest.raises(RuntimeError, match="unexpected provider error"):
        client.generate([{"role": "user", "content": "Hello"}])

    assert client._fallback_client is None


def test_groq_rate_limit_without_fallback_keeps_original_error(monkeypatch):
    class FakeRateLimitError(Exception):
        pass

    monkeypatch.setattr(llm_client, "_GroqRateLimitError", FakeRateLimitError)
    monkeypatch.delenv("CTX_LLM_FALLBACK_PROVIDER", raising=False)
    client, completions = create_groq_client(monkeypatch)
    completions.exception = FakeRateLimitError("quota exceeded")

    with pytest.raises(FakeRateLimitError, match="quota exceeded"):
        client.generate([{"role": "user", "content": "Hello"}])


def test_empty_groq_response_reports_finish_reason(monkeypatch):
    client, completions = create_groq_client(monkeypatch, content=None)
    completions.finish_reason = "length"

    with pytest.raises(ValueError, match="finish_reason='length'"):
        client.generate([{"role": "user", "content": "Summarize this."}])


def test_non_gpt_oss_groq_request_omits_reasoning_options(monkeypatch):
    client, completions = create_groq_client(
        monkeypatch,
        model="llama-3.1-8b-instant",
    )

    client.generate([{"role": "user", "content": "Hello"}])

    assert "include_reasoning" not in completions.arguments
    assert "reasoning_effort" not in completions.arguments


def test_openai_client_uses_openai_default_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("CTX_LLM_MODEL", raising=False)
    monkeypatch.setattr(llm_client, "_OPENAI_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "OpenAI", FakeProviderClient)

    client = llm_client.LLMClient(provider="openai")

    assert client.model == "gpt-4o-mini"


def test_openrouter_client_uses_compatible_endpoint(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.delenv("CTX_LLM_MODEL", raising=False)
    monkeypatch.setattr(llm_client, "_OPENAI_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "OpenAI", FakeProviderClient)

    client = llm_client.LLMClient(provider="openrouter")

    assert client.model == "openai/gpt-oss-20b"
    assert client._client.api_key == "test-key"
    assert client._client.kwargs["base_url"] == "https://openrouter.ai/api/v1"
    assert client._client.kwargs["default_headers"] == {
        "X-OpenRouter-Title": "Contexta"
    }


def test_openrouter_requires_its_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(llm_client, "_OPENAI_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "OpenAI", FakeProviderClient)

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        llm_client.LLMClient(provider="openrouter")


def test_openrouter_uses_openai_compatible_chat_completions(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(llm_client, "_OPENAI_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "OpenAI", FakeProviderClient)
    client = llm_client.LLMClient(provider="openrouter", model="provider/model")
    completions = FakeCompletions("Summary.")
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )

    result = client.generate([
        {"role": "user", "content": "Summarize this document."}
    ])

    assert result == "Summary."
    assert completions.arguments["model"] == "provider/model"
