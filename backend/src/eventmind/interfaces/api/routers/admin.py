"""Админ-роутер: интроспекция и управление LLM-цепочкой (внутренний API-key).

- `GET  /api/v1/admin/llm/status`  — состояние breaker'а и звеньев цепочки.
- POST /api/v1/admin/llm/reprobe — проверить выбранного провайдера реальным запросом.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from eventmind.infrastructure.llm.providers import reprobe_chain
from eventmind.interfaces.api.dependencies import ContainerDep, require_internal_api_key

router = APIRouter(
    prefix="/api/v1/admin",
    tags=["admin"],
    dependencies=[Depends(require_internal_api_key)],
)


@router.get("/llm/status")
async def llm_status(container: ContainerDep) -> dict[str, Any]:
    return container.llm.status()


@router.post("/llm/reprobe")
async def llm_reprobe(container: ContainerDep) -> dict[str, Any]:
    model = await reprobe_chain(container.llm, container.settings)
    provider = container.settings.llm_provider
    return {
        "provider": provider,
        "selected_model": model,
        "selected_gigachat_model": model if provider == "gigachat" else None,
        "status": container.llm.status(),
    }
