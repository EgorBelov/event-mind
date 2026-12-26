"""Энтрипоинт API-процесса для uvicorn/gunicorn: `eventmind.interfaces.api.main:app`.

Fail-fast: до сборки приложения валидируем конфиг под контекст `api`
(отсутствие DATABASE_URL/REDIS_URL → выход с кодом 78).
"""
from __future__ import annotations

from eventmind.interfaces.api.app import create_app

app = create_app()
