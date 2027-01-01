# EventMind

**Статус прототипа ВКР.** [Проверка стенда и открытые ошибки](docs/AUDIT.md) · [Критерии по сценариям](docs/QUALITY.md) · [Четыре этапа до демонстрации](docs/REFACTORING.md). Для показа использовать тестовые аккаунты без внешней доставки и Google. Подтверждение почты и восстановление доступа проверены через сайт и MailHog. Перед обновлением нужна [миграция 0017](docs/LAUNCH.md#обновление-аккаунтов-до-0017), после которой потребуется повторный вход. Защита от повторных действий проверена локально. До запуска проверьте данные и очереди по [плану обновления 0018–0021](docs/RELIABILITY.md). Полезность общей ленты на уровне 80% пока не подтверждена.

[Сравнение практической пользы и ограничения эксперимента](docs/UTILITY.md). В тестовом API доступны независимые переключатели RECO_TASK_UTILITY и SEARCH_UTILITY. Оба по умолчанию выключены.

Сервис собирает IT-мероприятия, подбирает события по интересам и целям пользователя и доставляет дайджесты. Сайт и Telegram-бот работают через общий API. Помощник умеет искать события, объяснять рекомендации и предлагать изменения профиля.

[Быстрый старт](#быстрый-старт-docker-compose) · [Выбор LLM](#выбор-llm) · [Подробный запуск](docs/LAUNCH.md) · [Архитектура](ARCHITECTURE.md) · [Аудит](docs/AUDIT.md) · [Правила разработки](AGENTS.md) · [Независимое заключение](docs/INDEPENDENT_REVIEW.md)

[Сравнение на программе HighLoad++](docs/HIGHLOAD_PILOT.md) · [Соответствие теме работы и план эксперимента](docs/RESEARCH.md) · [План рефакторинга](docs/REFACTORING.md) · [Исследование рекомендера и «Моя неделя»](docs/RECOMMENDER.md)

## Возможности

- **Аккаунт-центричная модель.** Начать можно через сайт или бота. История связана с идентификатором аккаунта.
- **Аутентификация.** Email+пароль (argon2, JWT в httpOnly-cookie, верификация
  email и сброс пароля через транзакционный outbox), **Google OAuth**
  (`POST /auth/google`), привязка Telegram deep-link-токеном.
- **Ingestion.** Реестр источников (**habr / rss / kudago**) → `raw_events` →
  LLM-нормализация (structured output, enum-валидация, строгие ISO-даты) →
  `events`. Идемпотентность по `source+url`, ретраи, DLQ, батчинг.
- **Two-stage рекомендер.** смешанный отбор кандидатов → по умолчанию взвешенный ансамбль
  скореров → MMR-rerank + series anti-flood. Online-обучение по фидбеку
  (Bayesian-Thompson + прогрев user-эмбеддинга + инвалидация кэша).
- **NL-поиск.** Фраза обычного языка → LLM извлекает `SearchFilters` →
  канонизация → строгий проход → близкий вариант с сохранением даты, города, вида и формата.
- **Мультиканальная доставка.** Единый порт `NotificationChannel`
  (email SMTP / Telegram Bot API / in-app), дайджест по расписанию
  (cron → очередь → рассылка по включённым+verified каналам, гейтинг
  предпочтений и тихих часов), in-app инбокс, unsubscribe по подписанному токену.
- **Клиенты.** Next.js-веб (лента · NL-поиск · карточка · инбокс · настройки) и
  Telegram-бот (лента · feedback · поиск) — оба тонкие клиенты поверх API.

## Структура монорепо

```
backend/                       Python 3.12 · uv · гексагон
  src/eventmind/
    domain/                    чистые сущности/VO/доменные сервисы (без I/O)
      accounts/  events/  recommender/  notifications/
    application/               use-cases + порты (Protocol)
      accounts/ agent/ ingestion/ recommender/ notifications/ search/ ports/ outbox/
    infrastructure/            адаптеры портов
      db/ (репо+UoW+outbox)  llm/  embedding/  sources/  notifications/
      cache/  queue/  security/  telemetry/
    interfaces/                входные адаптеры
      api/ (роутеры+DI)  bot/ (aiogram)  worker/ (arq)  cli/ (seed)
    config.py                  pydantic-settings + fail-fast validate (exit 78)
  eval/                        offline-eval harness (вне src/ — tooling)
  alembic/                     async-миграции Alembic (pgvector + HNSW)
  tests/  unit/  integration/ (testcontainers)
web/                           Next.js 14 (App Router, standalone) + BFF-прокси
deploy/
  docker-compose.yml           dev-стек
  helm/eventmind/              prod: Deployments + HPA + PDB + Ingress + hooks
  prometheus/ (alerts)  grafana/ (дашборды)  loadtest/ (k6)
docs/AUDIT.md                  оценка, измерения и план работ
docs/LAUNCH.md                 запуск с нуля (Windows 11 / macOS)
ARCHITECTURE.md   AGENTS.md   Makefile   .env.example
```

## Стек

| Область | Технологии |
|---|---|
| API | FastAPI (async), Uvicorn/Gunicorn, Pydantic v2 |
| БД | PostgreSQL 16 + **pgvector** (HNSW), SQLAlchemy 2.0 async + asyncpg, Alembic |
| Очередь/кэш | **arq** + Redis (очередь, кэш, локи, rate-limit) |
| Auth | argon2-cffi, PyJWT (httpOnly-cookie), Google OAuth (tokeninfo) |
| LLM | DeepSeek V4 Flash через langchain-openai |
| Эмбеддинги | sentence-transformers MiniLM-384 (extra `ml`, ленивый импорт) |
| Email | aiosmtplib + Jinja2 (Mailhog dev / Yandex·Mail.ru prod) |
| Источники | beautifulsoup4 / lxml / feedparser |
| Бот | aiogram 3 (extra `bot`) |
| Веб | Next.js 14 (App Router, standalone), TypeScript |
| Наблюдаемость | structlog (JSON) + OpenTelemetry + prometheus-client |
| Качество | ruff · mypy(strict) · import-linter · pytest (+ pytest-asyncio, testcontainers) |

## Модель данных

Схема версионируется миграциями [Alembic](backend/alembic/versions).

- **`users`** — аккаунт: email (unique), `password_hash` (argon2, nullable для
  OAuth), `email_verified`, `is_active`, `oauth_provider/sub`, `city`,
  `preferred_format`, `embedding vector(384)`.
- **`user_channels`** — `{type: email|telegram, address, verified, enabled}`.
- **`notification_preferences`** — частота дайджеста, каналы, тихие часы.
- **`one_time_tokens`** — верификация email / сброс пароля / привязка Telegram
  (хранится хеш, TTL, одноразовость).
- **`outbox`** — запись доменных событий для последующей обработки. Ограничения повторной доставки описаны в [плане R3](docs/REFACTORING.md).
- **`topics` · `events` · `raw_events` · `event_topics`** — каталог: `events`
  с `embedding vector(384)` (HNSW), `start_at timestamptz` + строка `date`,
  `series_slug` (индекс), `quality_score`/`hype_score`.
- **`interactions` · `user_topic_stats`** — фидбек и Bayesian-статистики
  (α/β по темам) для online-обучения.
- **`user_profiles`** — интересы, цели и предполагаемые недостающие навыки.
  Интерес сам по себе не подтверждает владение. Планировщик исключает текущий
  стек и нежелательные темы. Изменение действует при следующем пересчёте
  навыков, ранее сохранённые профили автоматически не переписываются.
- **`agent_tool_calls`** — журнал работы агента.
- **`notifications`** — in-app инбокс + лог доставки.

## Рекомендер (two-stage)

Для API и worker задайте одинаковый `RECO_STRATEGY` и перезапустите оба процесса.
Выбор применяется ко всем аккаунтам. Персональный A/B-тест пока не реализован.

| Значение | Как сортируется отобранный список |
|---|---|
| `hybrid` (по умолчанию) | Взвешенная сумма, MMR и ближайшая встреча серии, как описано ниже |
| `rules` | Темы, формат и город по `rule_score`, без случайной добавки и MMR |
| `focused` | Четыре равных вклада по ¼ — совпадение интереса, навыки для цели, положительная часть косинусной близости и доля совпавших предпочтений города и формата |

В `focused` пропуск даёт ноль, анти-интерес даёт −¼ вместо положительного вклада
интереса. Онлайн учитывается как доступный из любого города. В обоих новых режимах
при равенстве баллов раньше идёт ближайшая дата, неизвестная дата в конце,
далее меньший ID. Остаётся лучшая карточка серии. Суммы баллов разных стратегий
несопоставимы. Обучение профиля и выбор кандидатов общие. Веса компонентов
`SCORING_WEIGHTS` относятся к гибриду, затухание истории общее.

Откатить режим можно через `RECO_STRATEGY=hybrid`. Кэш `reco:v2:{user_id}` сравнивает
режим, веса и лимиты перед чтением. При обновлении с предыдущей версии синхронно
обновить API и worker, чтобы сбросы шли в одно пространство ключей.

**Стадия 1 — кандидаты** (`PgvectorCandidateGenerator`). Основной источник —
kNN по вектору пользователя или сортировка по качеству и дате при холодном старте.
Дополнительно отбираются совпадения тем с интересами и навыками для целей,
а также недавно добавленные встречи без эмбеддинга. В тематическом списке
выше идут свой город, онлайн и гибрид. Поездки не запрещены.

При стандартном лимите 100 резервируется до 20 мест под темы и до 10 под
новые записи без вектора. Дубли занимают одно место. Остаток отдаётся
основному источнику, затем доступным альтернативам. При лимите 1 приоритет
у тематического совпадения. Это стартовые доли для проверки на реальном каталоге.
Во всех списках исключаются события с like, dislike или save. События без даты
остаются доступны. Лента и поиск без заданного диапазона скрывают встречу
в момент окончания. Для точного начала без окончания действует окно в шесть
часов. Для даты без времени показ заканчивается в следующую местную полночь.
Кэш ленты проверяет ближайшую из этих границ. Поиск по явному диапазону
использует календарный день начала у организатора и допускает прошлые события.

Перед обновлением API и worker применить миграцию `0013_event_schedule`
через `uv run alembic upgrade head` из `backend`. Старые полуночи UTC с совпадающей
датой из нормализатора до v4 или без версии считаются датами без времени.
Точное время таких записей восстановить из старого поля нельзя.

Нормализатор с версии v4 проверяет наличие времени в анонсе и сохраняет цитату
`date_text`, если она совпала с текстом. Берём смещение из ISO или из справочника
российских городов. Для неизвестного города без смещения сохраняем только дату,
показ ограничиваем по Москве. Сезонный перевод часов не моделируется.
API возвращает `time_precision` (`unknown`, `day`, `time`), `utc_offset_minutes`,
`start_at` и `end_at`. Расчётная полночь не передаётся как точный старт.
Веб показывает время организатора, Telegram переводит в московское время.

**Стадия 2 — ранжирование** (`HybridRanker`). Для режима `hybrid` действуют
следующие веса. Ошибка отдельного компонента обнуляет его вклад.

| Компонент | Парадигма | Вес | Где |
|---|---|---|---|
| rule | rule-based (темы/город/формат) | 0.5 | `domain/recommender/scoring.py` |
| cosine | content-based (эмбеддинги) | 10.0 | `scoring.py` |
| bayesian | Thompson sampling (Beta) | 5.0 | `domain/recommender/bayesian.py` |
| quality | LLM-оценка 1–10 | 0.5 | `events.quality_score` |
| hype | LLM-оценка 1–10 | 0.3 | `events.hype_score` |
| freshness | exp-decay по дате | 2.0 | `scoring.py` |
| skill_gap | соответствие недостающим навыкам | 3.0 | `scoring.py` |

Поверх — **MMR-rerank** (λ=0.7) + **series anti-flood** (из одинаковых
`series_slug` остаётся ближайший к now). Cold-start bayesian=0 (без стат не льём
Thompson-шум — ранжируем по контенту/качеству/свежести; exploration включается с
первым фидбеком).

**Почему это событие в ленте.** Карточки одного расчёта получают общий
`feed_id` и персональные `reasons`. Веб и Telegram передают идентификатор
в `GET /events/{id}/explain?feed_id=…` своего API. Объяснение берётся из
отдельной записи Redis по аккаунту, версии и событию. Она живёт до
`RECO_CACHE_TTL_SECONDS` с момента расчёта (по умолчанию 900 секунд).
Обновление профиля или оценка сбрасывают ленту. Ссылка на старую версию
сохраняет прежнее обоснование до истечения срока хранения.

- `reason_source=feed` возвращает исходные причины, вклады с учётом
  фактической выборки Thompson и `order_reasons` для перестановок MMR и серий.
  Доля вклада считается от суммы абсолютных значений. Знак берётся из `value`.
- `unavailable` означает, что для аккаунта, версии и события нет разбора.
  Причины и вклады пусты. Новая оценка автоматически не подставляется.
- Без `feed_id` пользователь получает `current` по текущему профилю
  со средним байесовского распределения. Анонимный запрос в боте
  получает `none`. Описание события кэшируется независимо от причин.

**Online-обучение** (`RecordInteraction`): like/save/dislike → обновление
Bayesian-стат + прогрев user-эмбеддинга + инвалидация кэша. Hot-path
`GET /recommendations` — read-only, из Redis-кэша (TTL 15 мин).

**Подбор по свободному времени.** На странице «Лента» укажите день и время
по Москве. В Telegram отправьте, например, «Свободна 25.12.2027 18:00 21:00»
или «Свободен 25.12.2027 18:00 21:00». Бот показывает до пяти встреч.
Оба клиента принимают один период в пределах одного дня. Если ничего
не подошло, измените время или вернитесь к общей ленте.

В API к `GET /recommendations` или `GET /bot/recommendations` добавляются
`available_from` и `available_to` в ISO 8601 с часовым поясом. Приложение
сравнивает моменты времени с точностью до границ интервала. Для каждого
источника SQL отбирает ещё не начавшиеся встречи с известным окончанием,
которые полностью помещаются в период, до применения лимита. Ровно по
границам можно. Разовый запрос не меняет профиль и кэш общей ленты.
Временное объяснение карточки хранится так же, как при обычном подборе.
Для карточек в этом режиме веб использует московское время, как и форма.
Проверки занятости по личному календарю и времени в пути пока нет.

### Разовая задача

В ленте опишите задачу, например «Как ускорить поиск в больших таблицах».
Можно дополнительно выбрать дату и время. В Telegram напишите «Задача ускорить
поиск в больших таблицах». Для разового поиска без влияния прежних интересов,
целей, города и формата отметьте «Ищу новую тему» или напишите боту «Новая тема —
анализ данных». Исключённые темы и скрытые встречи не возвращаются. Чтобы выйти
из этого режима, нажмите «Показать всю ленту» или отправьте боту `/feed`.

Оба клиента передают текст в теле `POST /api/v1/recommendations/task` или
`POST /api/v1/bot/recommendations/task`. Поле `task` принимает до 500 знаков,
`new_topic` по умолчанию выключено. Для ограничения по времени API принимает
ту же пару параметров, что и обычная лента. Бот предлагает отдельные команды
для времени и задачи. Город и дату из фразы здесь не извлекаем, для таких
условий используйте поиск. Нужны работающий MiniLM и векторы событий.
[Сравнение и ограничения](docs/INTENT_PILOT.md).

### Моя неделя

В ленте откройте «Моя неделя». Укажите темы через запятую или оставьте поле пустым,
чтобы использовать цели из профиля. Выберите часовой пояс, от одного до семи
свободных периодов в пределах семи дней, общее время занятий и перерыв между ними.
Получите предварительный план из одной или двух встреч с объяснениями.
Если подходящих занятий нет, можно изменить условия или вернуться к ленте.
Сервис не записывает расписание в профиль и не регистрирует на мероприятия.

В Telegram напишите «Моя неделя» для подсказки. Пример одного сообщения

```text
Моя неделя 180 минут
Темы Python, базы данных
Перерыв 15 минут
25.12.2027 18:00 21:00
27.12.2027 18:00 21:00
```

По умолчанию время московское. Чтобы указать время Екатеринбурга, добавьте
строку «Время +05:00». Для подбора по целям из профиля уберите строку «Темы».
Если целей в профиле пока нет, укажите интересующие темы в самом запросе.

В API передайте `POST /recommendations/week` или `POST /bot/recommendations/week?chat_id=…`.
Для бота требуется внутренний ключ. Время в ответе — по часовому поясу
самого раннего периода. [Правила выбора и ограничения](docs/RECOMMENDER.md#моя-неделя).

```json
{
  "skills": ["Python", "базы данных"],
  "budget_minutes": 180,
  "break_minutes": 15,
  "windows": [
    {"start": "2027-12-25T18:00:00+03:00", "end": "2027-12-25T21:00:00+03:00"},
    {"start": "2027-12-27T18:00:00+03:00", "end": "2027-12-27T21:00:00+03:00"}
  ]
}
```

### Обратная связь

**Скрытие встречи.** Применить миграцию `0014_event_hide` перед обновлением
API и worker. В `POST /interactions` и `POST /bot/interactions` передать
`action=hide`, `scope=event` и по желанию `reason` из списка `time`, `known`,
`hard`, `practice`, `topic`. Отмена через `action=unhide`, `scope=event`.
Причина хранится до отмены. Повтор не создаёт дубликат. Скрытие влияет
только на ленту этого аккаунта, поиск и сохранённые события доступны.
Старый `dislike` по-прежнему влияет на интересы. Обновить оба клиента,
чтобы кнопка «Скрыть» использовала новое действие.

**Подобрать замену.** В ленте сайта или Telegram нажмите «Скрыть», выберите
причину и нажмите «Подобрать замену». Например, если вам неудобно время,
поищем другую встречу по той же теме. Если вы указали, когда свободны,
сохраним это ограничение для замены. Кнопка «Отменить скрытие» остаётся
доступной. Если скрыть без причины, предложение замены не появится.

Для запроса нужен `feed_id` исходной карточки. Сервер проверяет принадлежность
подборки аккаунту, берёт причину из базы и возвращает `detail` и `item`.
Если замены нет, `item` равен `null`. При истечении срока подборки
(по умолчанию 15 минут) нужно обновить ленту. Вызов модели не требуется.
[Как выбираем замену](docs/RECOMMENDER.md#обратная-связь).

## REST API (обзор)

`/api/v1`, JWT в httpOnly-cookie. Полная спецификация — `/docs` (OpenAPI).

| Группа | Эндпоинты |
|---|---|
| auth | `POST /auth/{register,login,logout,refresh,verify-email,password-reset,password-reset/confirm,google}` |
| users | `GET/PATCH /users/me` · `GET/PUT /users/me/profile` (текст «о себе» → модель интересов) · `GET/PATCH /users/me/preferences` |
| channels | `POST /channels/telegram/{link-token,confirm}` |
| events | `GET /events/nl-search` · `GET /events/{id}` · `GET /events/{id}/{similar,explain}` |
| recommendations | `GET /recommendations` · `POST /recommendations/week` · `GET /recommendations/{event_id}/replacement` · `POST /interactions` |
| notifications | `GET /notifications` · `POST /notifications/{id}/read` · `GET /notifications/unsubscribe` |
| ingestion | `POST /ingestion/{load-source,load-all,normalize,retry-failed,backfill-embeddings}` · `GET /ingestion/status` |
| bot (internal) | `GET /bot/{status,recommendations}` · `POST /bot/recommendations/week` · `GET /bot/recommendations/{event_id}/replacement` · `POST /bot/interactions` (X-API-Key) |
| agent | `POST /agent/{messages,confirm}` · `GET/DELETE /agent/session` |
| ops | `/health` · `/ready` · `/metrics` · `GET /admin/llm/status` · `POST /admin/llm/reprobe` |

## Быстрый старт (docker compose)

Нужен Docker. Из корня:

```bash
cp .env.example .env      # опц.: LLM_PROVIDER и ключи, BOT_TOKEN, SMTP, ...
make up                   # pg + redis + api + web + worker + prometheus + grafana + mailhog
```

> 📖 **Запуск с нуля** (что скачать, ключи, переменные `.env`, порядок, Windows 11,
> диагностика ошибок) — [`docs/LAUNCH.md`](docs/LAUNCH.md).
>
> Образ backend включает эмбеддинги: torch (CPU-сборка) + MiniLM-384. Модель
> скачивается при первой нормализации в volume `hf-cache`. Лёгкий
> образ без ML: `docker build --build-arg EXTRAS="--extra bot" backend`.

| Сервис | URL |
|---|---|
| API (health) | http://localhost:8000/health |
| Web | http://localhost:3000 |
| Grafana | http://localhost:3001 (admin/admin) |
| Prometheus | http://localhost:9090 |
| Mailhog (dev-письма) | http://localhost:8025 |

Telegram-бот поднимается вместе со стеком, если в `.env` задан `BOT_TOKEN`
(без токена контейнер `bot` штатно завершается). `make down` — остановить
(данные в volume'ах сохраняются).

### Выбор LLM

В корневом `.env` для Compose можно хранить оба ключа. Файл игнорируется Git.
При запуске Python напрямую Settings ищет `.env` в рабочем каталоге.
Переменные окружения процесса имеют приоритет.

```dotenv
LLM_PROVIDER=deepseek
RECO_SEMANTIC_PROFILE=false
GIGACHAT_API_KEY=
GIGACHAT_MODEL=GigaChat/GigaChat-4-708B-A41
DEEPSEEK_API_KEY=
DEEPSEEK_MODEL=deepseek-v4-flash
```

Для API и обработчика заданий используйте только DeepSeek V4 Flash. GigaChat оставлен для отдельных сравнительных тестов. После предварительных проверок примените миграции по 0021 включительно. [Экспериментальная лента](docs/HYBRID.md) по умолчанию отключена.
После изменения из корня выполните
`docker compose -f deploy/docker-compose.yml up -d --force-recreate api worker`.
При первом переходе на новую версию добавьте `--build`.
По умолчанию выбран DeepSeek Flash. При пустом ключе выбранного сервиса LLM отключена,
при неизвестном провайдере настройки не пройдут валидацию.
Автоматической передачи запросов второму сервису нет. Для DeepSeek V4
режим рассуждений отключён для совместимости истории вызовов инструментов.
Клиент не задаёт лимит генерации. Для отключения прежнего лимита на ход
установите `AGENT_MAX_TOKENS_PER_TURN=0`.

## Локальная разработка

**Backend** (uv):

```bash
cd backend
uv sync --extra dev            # (+ --extra bot для бота, --extra ml для эмбеддингов)
uv run alembic upgrade head    # применить миграции к БД из DATABASE_URL
uv run uvicorn eventmind.interfaces.api.main:app --reload
```

**Web** (Node 20+):

```bash
cd web && npm ci && npm run dev    # http://localhost:3000
```

Переменные окружения — в [`.env.example`](.env.example) с комментариями. Каждый
процесс на старте делает **fail-fast-валидацию** конфига (выход с кодом 78 при
отсутствии required-полей под свой контекст).

## Проверки и тесты

```bash
make lint          # ruff
make typecheck     # mypy (strict) по src + eval
make imports       # import-linter — границы гексагональных слоёв
make test-unit     # unit-тесты (чистый домен/use-cases/скореры на фейках)
make test-integration   # integration через testcontainers (нужен Docker)
```

CI (GitHub Actions) прогоняет то же на `pgvector/pgvector:pg16`, плюс web
`typecheck`/`lint`/`build`, offline-eval-смоук и сборку образов. Unit —
детерминизм (`seed=42`), без внешних сервисов; integration — репозитории/
pgvector/очередь/outbox/каналы/SMTP↔Mailhog.

## Offline-eval рекомендера

Воспроизводимый (seed=42) leave-one-out против **чистой математики**
`domain/recommender` + `HybridRanker` — без БД/LLM/torch:

```bash
make eval                                     # печать таблицы метрик
cd backend && uv run python -m eval.run --json /tmp/eval.json
```

Метрики Recall@k, nDCG@k, MAP, покрытие каталога@10 и разнообразие ILD@5 и ILD@10.
`rule_only`, `content_only` и `bayesian_only` изолируют один компонент без MMR.
`rule_mmr` воспроизводит прежний контроль на синтетике, `rule_cosine` добавляет
семантическую близость к правилам. Сравнение `full` и `full_no_mmr` показывает
эффект MMR для гибрида. Исторические результаты относятся к [срезу 328fc6d](docs/RECOMMENDER.md).
Текущие проверки собраны в [журнале рекомендателя](docs/RECOMMENDER_TESTS.md).

### Проверка агента и моделей

Живые сценарии рекомендателя и все результаты повторов записаны в
[журнале](docs/RECOMMENDER_TESTS.md). Вызовы модели выполняются только при
явном запуске этих тестов с ключом выбранного провайдера.

Внешние проверки расходуют квоту. Из `backend` с ключами в корневом `.env`:

```bash
uv run --env-file ../.env --extra dev pytest eval/test_gigachat_live.py
uv run --env-file ../.env python -m eval.agent toolcalls
```

Первый тест принудительно использует GigaChat. Второй оценивает выбор инструмента и аргументы активного провайдера на 38 репликах. Для симуляции диалога нужны корпус и разметка, см. [план оценки](docs/AUDIT.md).

## Деплой (k8s/Helm)

Для staging и prod задайте непустой `API_SHARED_SECRET` в API и боте и общий `JWT_SECRET` в API и worker. При отсутствии обязательных секретов соответствующий процесс завершается с кодом 78.


Чарт — [`deploy/helm/eventmind`](deploy/helm/eventmind):

```bash
helm upgrade --install eventmind deploy/helm/eventmind -f values.prod.yaml
```

Deployment'ы `api`/`worker`/`web` (+opt `bot`) из образов backend и web,
ConfigMap + Secret, liveness/readiness-probes, **HPA** (api/web по CPU; worker по
CPU + опц. external-metric длины очереди arq), **PDB** для api, миграции —
**Helm-hook Job** (`alembic upgrade head` pre-install/pre-upgrade), Ingress
(`/api`,`/metrics` → api; остальное → web). Postgres(pgvector) и Redis — внешние
(managed) через Secret; секреты в проде подставлять из секрет-менеджера.

Нагрузочный смоук хот-путей (нужен [k6](https://k6.io)):

```bash
make load-test BASE_URL=http://localhost:8000   # deploy/loadtest/k6-smoke.js
```

## Наблюдаемость и безопасность

- **Логи** — structlog JSON с request-id/trace-id; одна строка на запрос с
  таймингом; 4xx → WARNING без traceback, 5xx → ERROR.
- **Трейсинг** — OpenTelemetry (HTTP → app → БД → LLM, корреляция api↔worker).
- **Метрики** — `/metrics` (Prometheus): HTTP latency/RPS, вызовы/токены/latency
  LLM по провайдеру, доставки по каналам. Grafana-дашборды
  ([`deploy/grafana`](deploy/grafana)) + alert-rules
  ([`deploy/prometheus/alerts.yml`](deploy/prometheus/alerts.yml): ApiDown,
  5xx>5%, p95>1.5s, LLM error/breaker, сбои доставки).
- **Отказоустойчивость** — сбой LLM/источника/скорера/канала не роняет запрос
  в предусмотренных сценариях деградации. Для сырья предусмотрены повторы и DLQ.
  Ограничения доставки и восстановления описаны в [заключении](docs/INDEPENDENT_REVIEW.md).
- **Безопасность** — JWT (httpOnly-cookie) + внутренний API-key
  (`hmac.compare_digest`), prompt-safety (sanitize + границы user-text перед LLM),
  верификация email/каналов перед рассылкой, unsubscribe-ссылки, whitelisted
  health/docs, секреты вне репозитория.
