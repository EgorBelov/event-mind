import logging
import traceback

import httpx
import pytest
from opentelemetry.instrumentation.utils import is_http_instrumentation_enabled

from eventmind.application.ports.notifications import NotificationMessage
from eventmind.infrastructure.notifications.telegram_channel import TelegramNotificationChannel
from eventmind.infrastructure.security.google_oauth import GoogleTokenVerifierHttp


@pytest.mark.parametrize("status", [200, 403, 0])
async def test_secret_urls_stay_private(
    status: int,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
) -> None:
    marker = "FAKE-PRIVATE-MARKER"
    calls = []

    async def send(self: httpx.AsyncHTTPTransport, request: httpx.Request) -> httpx.Response:
        calls.append((marker in str(request.url), is_http_instrumentation_enabled()))
        if not status:
            raise httpx.ReadTimeout(str(request.url))
        return httpx.Response(
            status,
            json={"aud": "client", "sub": "abc", "email": "a@example.org", "email_verified": True},
        )

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)
    caplog.set_level(logging.DEBUG)
    channel = TelegramNotificationChannel(marker)
    message = NotificationMessage("", "test", "")
    if status == 200:
        await channel.send("test", message)
    else:
        with pytest.raises(RuntimeError) as error:
            await channel.send("test", message)
        assert error.value.__context__ is None
        assert marker not in "".join(traceback.format_exception(error.value))
    identity = await GoogleTokenVerifierHttp("client").verify(marker)
    assert (identity is not None) == (status == 200)
    assert calls == [(True, False)] * 2
    assert is_http_instrumentation_enabled()
    captured = capsys.readouterr()
    assert marker not in caplog.text + captured.err + captured.out
