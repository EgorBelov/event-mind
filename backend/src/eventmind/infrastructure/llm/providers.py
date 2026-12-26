"""GigaChat (Cloud.ru) и DeepSeek через OpenAI-совместимый API. При запуске сеть не нужна."""

from __future__ import annotations

from eventmind.application.ports.llm import LLMMessage, LLMUnavailable
from eventmind.config import Settings
from eventmind.infrastructure.llm.breaker import CircuitBreaker, ProviderCooldown
from eventmind.infrastructure.llm.chain import ChatModel, LLMChain, ProviderLink


def build_links(settings: Settings) -> list[ProviderLink]:
    if settings.llm_provider == "deepseek":
        url = "https://api.deepseek.com"
        model, key = settings.deepseek_model, settings.deepseek_api_key
    else:
        url = "https://foundation-models.api.cloud.ru/v1"
        model, key = settings.gigachat_model, settings.gigachat_api_key

    def make_model() -> ChatModel:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            base_url=url,
            # V4 в режиме рассуждений требует пересылать reasoning_content между
            # вызовами инструментов. Порт хранит только текст и tool_calls.
            extra_body={"thinking": {"type": "disabled"}}
            if settings.llm_provider == "deepseek"
            else None,
            max_retries=0,
            top_p=0.95,
            presence_penalty=0,
            model=model,
            api_key=key,
            temperature=settings.llm_temperature,
            timeout=settings.llm_timeout_seconds,
        )

    return [
        ProviderLink(
            name=f"{settings.llm_provider}:{model}",
            factory=make_model,
            enabled=bool(key.get_secret_value().strip()),
        )
    ]


def create_llm_chain(settings: Settings) -> LLMChain:
    breaker = CircuitBreaker(
        threshold=settings.llm_breaker_threshold,
        cooldown_seconds=settings.llm_breaker_cooldown_seconds,
    )
    cooldown = ProviderCooldown(
        threshold=settings.llm_provider_fail_threshold,
        cooldown_seconds=settings.llm_provider_cooldown_seconds,
    )
    return LLMChain(
        build_links(settings),
        breaker=breaker,
        cooldown=cooldown,
        timeout_seconds=settings.llm_timeout_seconds,
    )


async def reprobe_chain(chain: LLMChain, settings: Settings) -> str | None:
    candidate = create_llm_chain(settings)
    try:
        response = await candidate.complete([LLMMessage("user", "Ответь ОК")])
        if not response.text.strip():
            return None
    except LLMUnavailable:
        return None
    chain.set_links(build_links(settings))
    return (
        settings.deepseek_model if settings.llm_provider == "deepseek" else settings.gigachat_model
    )
