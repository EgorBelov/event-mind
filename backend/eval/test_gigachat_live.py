"""Явный запуск из backend: uv run --extra dev pytest eval/test_gigachat_live.py."""

import pytest

from eventmind.application.ingestion.normalizer import EventNormalizer
from eventmind.application.ports.llm import LLMMessage, ToolSpec
from eventmind.config import Settings
from eventmind.infrastructure.llm.chain import LLMChain
from eventmind.infrastructure.llm.providers import create_llm_chain

pytestmark = pytest.mark.asyncio(loop_scope="module")


@pytest.fixture
def chain() -> LLMChain:
    settings = Settings(llm_provider="gigachat")
    if not settings.gigachat_api_key:
        pytest.skip("Нужен GIGACHAT_API_KEY")
    return create_llm_chain(settings)


async def test_text(chain: LLMChain) -> None:
    result = await chain.complete([LLMMessage("user", "Сколько будет 2+3? Ответь цифрой.")])
    assert "5" in result.text


async def test_normalize(chain: LLMChain) -> None:
    result = await EventNormalizer(chain).normalize(
        title="Python Meetup",
        raw_description="Встреча Python в Москве 21 мая 2027, вход свободный.",
        source_url=None,
    )
    assert result.is_event and "python" in result.title.lower()


async def test_tools(chain: LLMChain) -> None:
    spec = ToolSpec(
        "search",
        "Искать мероприятия",
        {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    )
    result = await chain.complete_with_tools(
        [LLMMessage("user", "Вызови search для поиска мероприятий в Москве")], [spec]
    )
    assert result.tool_calls and result.tool_calls[0].name == "search"
    assert result.tool_calls[0].arguments.get("city")
