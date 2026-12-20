from types import SimpleNamespace

import pytest

from backend.app import llm_client


class FakeChatModel:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.invoke_result = SimpleNamespace(content="OK")

    def invoke(self, messages):
        return self.invoke_result


class FakeAIMessage:
    def __init__(self, content):
        self.content = content


class FakeOpenRouterClient:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.requests = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create_completion)
        )
        self.instances.append(self)

    def _create_completion(self, **kwargs):
        self.requests.append(kwargs)
        message = SimpleNamespace(content="OpenRouter fallback")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)]
        )


class FakeGroqRateLimitError(Exception):
    pass


def create_groq_client(monkeypatch, model="openai/gpt-oss-20b", content="OK"):
    monkeypatch.setenv("CTX_LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("CTX_LLM_MODEL", model)
    monkeypatch.setattr(llm_client, "_GROQ_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "ChatGroq", FakeChatModel)

    client = llm_client.LLMClient()
    client._client.invoke_result = FakeAIMessage(content)
    return client


def test_groq_client_uses_current_default_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.delenv("CTX_LLM_MODEL", raising=False)
    monkeypatch.setattr(llm_client, "_GROQ_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "ChatGroq", FakeChatModel)

    client = llm_client.LLMClient()

    assert client.model == "openai/gpt-oss-20b"


def test_groq_generate_returns_content(monkeypatch):
    client = create_groq_client(monkeypatch)

    result = client.generate([{"role": "user", "content": "Summarize this."}])

    assert result == "OK"


def test_groq_passes_model_and_temperature(monkeypatch):
    monkeypatch.setenv("CTX_LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("CTX_LLM_MODEL", "llama-3.1-8b-instant")
    monkeypatch.setattr(llm_client, "_GROQ_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "ChatGroq", FakeChatModel)

    client = llm_client.LLMClient()

    assert client.model == "llama-3.1-8b-instant"
    assert client._client.kwargs["model_name"] == "llama-3.1-8b-instant"
    assert client._client.kwargs["temperature"] == 0.2


def test_generate_raises_on_empty_messages(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(llm_client, "_GROQ_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "ChatGroq", FakeChatModel)

    client = llm_client.LLMClient()

    with pytest.raises(ValueError, match="messages must be a non-empty list"):
        client.generate([])


def test_generate_raises_on_invalid_message(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(llm_client, "_GROQ_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "ChatGroq", FakeChatModel)

    client = llm_client.LLMClient()

    with pytest.raises(ValueError, match="Every message must contain"):
        client.generate([{"role": "user"}])


def test_openai_client_uses_openai_default_model(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("CTX_LLM_MODEL", raising=False)
    monkeypatch.setattr(llm_client, "_OPENAI_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "ChatOpenAI", FakeChatModel)

    client = llm_client.LLMClient(provider="openai")

    assert client.model == "gpt-4o-mini"


def test_openai_generate_returns_content(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("CTX_LLM_MODEL", raising=False)
    monkeypatch.setattr(llm_client, "_OPENAI_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "ChatOpenAI", FakeChatModel)

    client = llm_client.LLMClient(provider="openai")
    client._client.invoke_result = FakeAIMessage("Hello from OpenAI")

    result = client.generate([{"role": "user", "content": "Hello"}])

    assert result == "Hello from OpenAI"


def test_groq_rate_limit_uses_configured_openrouter_fallback(monkeypatch):
    class RateLimitedChatModel(FakeChatModel):
        def invoke(self, messages):
            raise FakeGroqRateLimitError("daily quota reached")

    monkeypatch.setenv("CTX_LLM_PROVIDER", "groq")
    monkeypatch.setenv("CTX_LLM_FALLBACK_PROVIDER", "openrouter")
    monkeypatch.setenv("CTX_LLM_FALLBACK_MODEL", "openai/test-fallback")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setenv("CTX_LLM_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(llm_client, "_GROQ_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "_OPENAI_SDK_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "_GROQ_RATE_LIMIT_ERRORS", (FakeGroqRateLimitError,))
    monkeypatch.setattr(llm_client, "ChatGroq", RateLimitedChatModel)
    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenRouterClient)
    FakeOpenRouterClient.instances = []

    client = llm_client.LLMClient()

    result = client.generate([{"role": "user", "content": "Summarize this."}])

    assert client.provider == "groq"
    assert client._backend == "groq"
    assert result == "OpenRouter fallback"
    fallback_client = FakeOpenRouterClient.instances[0]
    assert fallback_client.kwargs["base_url"] == "https://openrouter.ai/api/v1"
    assert fallback_client.requests[0]["model"] == "openai/test-fallback"
    assert fallback_client.requests[0]["messages"] == [
        {"role": "user", "content": "Summarize this."}
    ]


def test_groq_non_rate_limit_errors_do_not_use_fallback(monkeypatch):
    class FailingChatModel(FakeChatModel):
        def invoke(self, messages):
            raise RuntimeError("Groq service unavailable")

    monkeypatch.setenv("CTX_LLM_FALLBACK_PROVIDER", "openrouter")
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setattr(llm_client, "_GROQ_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "_OPENAI_SDK_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "ChatGroq", FailingChatModel)
    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenRouterClient)
    FakeOpenRouterClient.instances = []
    client = llm_client.LLMClient(provider="groq")

    with pytest.raises(RuntimeError, match="Groq service unavailable"):
        client.generate([{"role": "user", "content": "Hello"}])

    assert FakeOpenRouterClient.instances == []


def test_openrouter_can_be_selected_as_primary_provider(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter-key")
    monkeypatch.setattr(llm_client, "_OPENAI_SDK_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "OpenAI", FakeOpenRouterClient)
    FakeOpenRouterClient.instances = []

    client = llm_client.LLMClient(provider="openrouter")
    result = client.generate([{"role": "user", "content": "Hello"}])

    assert client.model == "openai/gpt-oss-20b"
    assert result == "OpenRouter fallback"
    assert FakeOpenRouterClient.instances[0].requests[0]["model"] == (
        "openai/gpt-oss-20b"
    )


def test_unsupported_provider_raises(monkeypatch):
    monkeypatch.setattr(llm_client, "_GROQ_AVAILABLE", True)
    monkeypatch.setattr(llm_client, "_OPENAI_AVAILABLE", True)

    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        llm_client.LLMClient(provider="anthropic")
