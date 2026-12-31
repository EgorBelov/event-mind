"""HTTP для сервисов с секретом в URL. Не отдаём адрес логгерам и трассировке."""
from __future__ import annotations

import httpx
from opentelemetry.instrumentation.utils import suppress_http_instrumentation


async def private_request(request: httpx.Request, timeout_seconds: float) -> tuple[int, bytes]:
    # Обычный AsyncClient пишет полный URL даже при 200. Транспорт не следует
    # редиректам. Ограничиваем подавление трассировки только текущим запросом.
    request.extensions["timeout"] = httpx.Timeout(timeout_seconds).as_dict()
    with suppress_http_instrumentation():
        async with httpx.AsyncHTTPTransport() as transport:
            response = await transport.handle_async_request(request)
            try:
                return response.status_code, await response.aread()
            finally:
                await response.aclose()
