"""Проверка настоящего SDK без сетевых вызовов."""

import json

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from eventmind.application.ingestion.dedup import SameEventSchema
from eventmind.application.ingestion.schemas import NormalizedEvent
from eventmind.application.recommender.goals import SkillGapsSchema
from eventmind.application.recommender.profile_extractor import ExtractedProfileSchema
from eventmind.application.search.schemas import SearchFilters
from eventmind.config import Settings
from eventmind.infrastructure.llm.providers import build_links, create_llm_chain, reprobe_chain


def test_gigachat_environment(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gigachat")
    monkeypatch.setenv("GIGACHAT_API_KEY", "dummy-secret")
    monkeypatch.setenv("GIGACHAT_MODEL", "GigaChat-2-Pro")
    settings = Settings()
    assert "dummy-secret" not in repr(settings)
    (link,) = build_links(settings)
    assert link.enabled and link.name == "gigachat:GigaChat-2-Pro"
    assert link._model is None
    model = link.model()
    assert model.openai_api_key.get_secret_value() == "dummy-secret"
    assert model.max_tokens is None
    for schema in (
        SameEventSchema,
        NormalizedEvent,
        SkillGapsSchema,
        ExtractedProfileSchema,
        SearchFilters,
    ):
        assert model.with_structured_output(schema, method="function_calling")


async def test_no_key_disables_provider():
    settings = Settings(llm_provider="gigachat", gigachat_api_key=SecretStr(""))
    assert not build_links(settings)[0].enabled
    assert await reprobe_chain(create_llm_chain(settings), settings) is None


async def test_reprobe_recovers_after_cooldown(monkeypatch):
    from langchain_core.messages import AIMessage
    from langchain_openai import ChatOpenAI

    from eventmind.application.ports.llm import LLMMessage, LLMUnavailable

    settings = Settings(
        llm_provider="gigachat",
        gigachat_api_key=SecretStr("dummy"),
        llm_breaker_threshold=1,
        llm_provider_fail_threshold=1,
    )
    chain = create_llm_chain(settings)
    messages = [LLMMessage("user", "Привет")]
    available = False

    async def invoke(self, messages):
        if not available:
            raise TimeoutError
        return AIMessage(content="OK")

    monkeypatch.setattr(ChatOpenAI, "ainvoke", invoke)
    with pytest.raises(LLMUnavailable):
        await chain.complete(messages)
    assert await reprobe_chain(chain, settings) is None
    assert chain.status()["breaker_open"]
    available = True
    assert await reprobe_chain(chain, settings) == settings.gigachat_model
    assert (await chain.complete(messages)).text == "OK"


@pytest.mark.parametrize("provider", ["deepseek", "gigachat"])
async def test_dotenv_routes_only_selected_key(provider, tmp_path, monkeypatch):
    from eventmind.application.ports.llm import LLMMessage

    env = tmp_path / ".env"
    env.write_text(
        f"LLM_PROVIDER={provider}\nDEEPSEEK_API_KEY=ds-token\nGIGACHAT_API_KEY=gc-token\n"
        "DEEPSEEK_MODEL=deepseek-v4-flash\nGIGACHAT_MODEL=GigaChat/test\n"
    )
    for line in env.read_text().splitlines():
        monkeypatch.delenv(line.split("=")[0], raising=False)
    monkeypatch.chdir(tmp_path)
    settings = Settings()
    assert "ds-token" not in repr(settings) and "gc-token" not in repr(settings)
    requests = []

    async def send(self, request, **kwargs):
        requests.append(request)
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "OK"},
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    chain = create_llm_chain(settings)
    result = await chain.complete([LLMMessage("user", "Тест")])
    (request,) = requests
    body = json.loads(request.content)
    assert "max_tokens" not in body and "max_completion_tokens" not in body
    assert result.provider == f"{provider}:{body['model']}"
    if provider == "deepseek":
        assert str(request.url) == "https://api.deepseek.com/chat/completions"
        assert request.headers["authorization"] == "Bearer ds-token"
        assert body["model"] == "deepseek-v4-flash"
        assert body["thinking"] == {"type": "disabled"}
    else:
        assert str(request.url) == "https://foundation-models.api.cloud.ru/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer gc-token"
        assert body["model"] == "GigaChat/test"
        assert "thinking" not in body


def test_no_implicit_fallback_or_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")
    monkeypatch.setenv("GIGACHAT_API_KEY", "dummy")
    (link,) = build_links(Settings())
    assert not link.enabled
    monkeypatch.setenv("LLM_PROVIDER", "typo")
    with pytest.raises(ValidationError):
        Settings()
