# EventMind — запуск с нуля

**Для показа ВКР** используйте изолированный стенд, тестовый аккаунт и MailHog. Для локальной проверки почты ключи Telegram и Google не нужны. Перед включением внешних сервисов проверьте прежние связи и журналы. Перед запуском проверьте и [условия обновления 0018–0021](RELIABILITY.md), включая старые задания доставки. См. [обновление 0017](#обновление-аккаунтов-до-0017). [Состояние проверок](AUDIT.md).

Пошаговая инструкция: что скачать, какие ключи получить, какие переменные
прописать и в каком порядке всё запускать.

Основная машина — **Windows 11, обычный PowerShell**. WSL как рабочая среда
**не нужен**: Docker Desktop использует WSL2 только внутри себя как движок, а
вы работаете в обычной Windows. Для macOS / Linux команды те же (в bash), плюс
есть `make`.

---

## Два режима

| Режим | Что где работает | Когда нужен |
|---|---|---|
| **A. Всё в Docker** (основной) | Postgres, Redis, Mailhog, миграции, api, worker, web, Prometheus, Grafana, бот — в контейнерах; эмбеддинги (torch CPU + MiniLM) — внутри образа | Обычный запуск и демонстрация. На хосте нужны только Git и Docker Desktop |
| **B. Backend на хосте** | Инфраструктура (Postgres, Redis, Mailhog) — в Docker; api и worker — на хосте через `uv`; web — `npm run dev` | Тесты, offline-eval, отладка с `--reload` |

---

## 0. Что скачать

Всё ставится через `winget` в PowerShell (или скачать установщик с сайта).

| Что | Зачем | Режим | Команда (Windows 11) |
|---|---|---|---|
| **Git** | клонировать репозиторий | A, B | `winget install -e --id Git.Git` |
| **Docker Desktop** | контейнеры | A, B | `winget install -e --id Docker.DockerDesktop` |
| **uv** | Python-зависимости backend; сам ставит Python 3.12 | B | `winget install -e --id astral-sh.uv` |
| **Node.js LTS** (22+) | web вне Docker | B | `winget install -e --id OpenJS.NodeJS.LTS` |
| k6 | нагрузочный смоук | по желанию | `winget install -e --id k6.k6` |

После установки Docker Desktop:
1. перезагрузить компьютер, если установщик попросит;
2. запустить Docker Desktop и дождаться статуса **Engine running**;
3. если Docker ругается на виртуализацию — включить её в BIOS/UEFI
   (Intel VT-x / AMD-V); компонент WSL2 установщик ставит сам.

Проверка в новом окне PowerShell:

```powershell
git --version
docker version          # должны быть и Client, и Server
docker compose version
uv --version            # режим B
node --version          # режим B
```

---

## 1. Клонировать репозиторий

```powershell
cd $HOME
git clone https://github.com/EgorBelov/event-mind.git
cd event-mind
```

Окончания строк: в репозитории лежит `.gitattributes` (`eol=lf`), поэтому Git
не превратит файлы в `CRLF`. Свой `.env` сохраняйте в редакторе с окончаниями
`LF` (в VS Code — внизу справа «LF»).

---

## 2. Получить ключи

| Ключ | Где взять | Нужен? |
|---|---|---|
| `GIGACHAT_API_KEY` | API-ключ Cloud.ru без префикса (не OAuth Basic) | Только для отдельных сравнений |
| `DEEPSEEK_API_KEY` | [Ключ DeepSeek](https://platform.deepseek.com/api_keys) | Для работы с LLM |
| `BOT_TOKEN`, `TELEGRAM_BOT_USERNAME` | [@BotFather](https://t.me/BotFather) → `/newbot` → токен и имя бота (без `@`) | Для бота |
| `GOOGLE_OAUTH_CLIENT_ID` | [Google Cloud Console → Credentials](https://console.cloud.google.com/apis/credentials) → OAuth client ID (Web), origin `http://localhost:3000` | Нет — вход через Google |
| SMTP Yandex / Mail.ru | пароль приложения в настройках почты | Нет — в dev письма ловит Mailhog |

Ключи никогда не коммитить: `.env` уже в `.gitignore`.

---

## 3. Заполнить `.env`

```powershell
Copy-Item .env.example .env
notepad .env        # или code .env
```

Сгенерировать секреты (по одному на каждую переменную):

```powershell
uv run --no-project python -c "import secrets; print(secrets.token_hex(32))"
```

Без `uv` — в PowerShell:
`-join ((1..32) | % { '{0:x2}' -f [Security.Cryptography.RandomNumberGenerator]::GetInt32(256) })`
(нужен PowerShell 7) или любой генератор паролей длиной 40+.

| Переменная | Значение для dev | Статус |
|---|---|---|
| `LLM_PROVIDER` | `deepseek` | Выбор для API и worker |
| `GIGACHAT_API_KEY`, `DEEPSEEK_API_KEY` | ключи из п. 2 | для приложения только ключ DeepSeek |
| `DEEPSEEK_MODEL` | `deepseek-v4-flash` | единственная рабочая модель |
| `RECO_SEMANTIC_PROFILE` | `false` | [H1](HYBRID.md), только для экспериментов после миграции 0016 |
| `GIGACHAT_MODEL` | по умолчанию `GigaChat/GigaChat-4-708B-A41` | по желанию |
| `JWT_SECRET` | сгенерированный секрет | рекомендуется (пустой допустим только в dev) |
| `API_SHARED_SECRET` | сгенерированный секрет | **обязательно для бота**; пустой = внутренние эндпоинты открыты (только dev) |
| `BOT_TOKEN`, `TELEGRAM_BOT_USERNAME` | из @BotFather | для бота |
| `RSS_FEEDS` | URL RSS/Atom-лент через запятую; пусто — источник rss выключен (habr и kudago работают всегда) | по желанию |
| `GOOGLE_OAUTH_CLIENT_ID` | для входа через Google | по желанию |
| `LOG_JSON` | `false` — читаемые логи в dev | по желанию |
| `INGEST_SCHEDULE_HOURS` | часы UTC загрузки источников по расписанию, по умолчанию `0,6,12,18`; пусто — выключено (каждый прогон — LLM-вызовы на новые события) | по желанию |
| `DATABASE_URL`, `REDIS_URL`, `SMTP_*`, `CORS_ORIGINS`, `PUBLIC_WEB_URL`, `API_INTERNAL_URL` | **оставить как в примере** — рассчитаны на Docker | не трогать |
| `NORMALIZE_BATCH_SIZE`, `MAX_NORMALIZE_RETRIES`, `OTEL_*` | тонкая настройка | не трогать |

`DATABASE_URL`, `REDIS_URL` и `API_INTERNAL_URL` для контейнеров compose всё
равно подставляет сам; для режима B их переопределяют в оболочке (п. 6).

---

При смене модели или ключа пересоздайте процессы API и worker. Для staging и prod обязательны общий JWT_SECRET у API и worker и API_SHARED_SECRET у API и бота. Секреты задаются через окружение.

## 4. Запустить стек (режим A)

В PowerShell удобно завести короткую функцию (действует до закрытия окна):

```powershell
function dc { docker compose -f deploy/docker-compose.yml @args }
```

Запуск (первый раз — сборка образов, 10–25 минут: в образ ставится torch CPU):

```powershell
dc up --build -d
dc ps
```

На macOS / Linux то же самое делает `make up`.

Проверка:

| Что | Адрес | Ожидаемо |
|---|---|---|
| API жив | http://localhost:8000/health | `200` |
| API готов (Postgres + Redis) | http://localhost:8000/ready | `200` |
| Документация API | http://localhost:8000/docs | Swagger |
| Веб | http://localhost:3000 | страница входа |
| Mailhog (письма) | http://localhost:8025 | интерфейс почты |
| Grafana | http://localhost:3001 | вход `admin` / `admin` |
| Prometheus | http://localhost:9090 | интерфейс |

```powershell
curl.exe -s http://localhost:8000/health
curl.exe -s http://localhost:8000/ready
```

(В PowerShell `curl` — псевдоним `Invoke-WebRequest`, поэтому именно `curl.exe`.)

Если что-то не поднялось: `dc logs -f --tail=100 api` (или `migrate`, `worker`, `web`).

---

## 5. Данные: демо-аккаунт и события

**Демо-аккаунт** (идемпотентно, повторный запуск не создаёт дубль):

```powershell
dc run --rm api python -m eventmind.interfaces.cli.seed
```

Вход в веб: `demo@eventmind.local` / `demo12345`.

**Загрузка событий.** Внутренние эндпоинты требуют заголовок `X-API-Key`
(если `API_SHARED_SECRET` задан):

```powershell
$secret = ((Select-String -Path .env -Pattern '^API_SHARED_SECRET=(.*)$').Matches[0].Groups[1].Value -split '#')[0].Trim()
$h = @{ "X-API-Key" = $secret }
$api = "http://localhost:8000/api/v1/ingestion"

# 1) забрать сырые события из источников (до 100 на источник)
Invoke-RestMethod -Method Post -Uri "$api/load-all?limit=50" -Headers $h

# 2) статус: raw_events по статусам, events_total, events_without_embedding
Invoke-RestMethod -Uri "$api/status" -Headers $h
```

После `load-all` нормализацию (LLM на каждое событие) **сам делает worker**:
пачками по `NORMALIZE_BATCH_SIZE`, следующая пачка ставится автоматически, пока
есть прогресс. Это занимает минуты — смотреть `dc logs -f worker` и повторять
`status`, пока `raw` не станет 0. Вручную можно ускорить или повторить:

```powershell
Invoke-RestMethod -Method Post -Uri "$api/normalize?limit=100" -Headers $h   # пачка в API
Invoke-RestMethod -Method Post -Uri "$api/retry-failed" -Headers $h           # повтор failed
```

**По расписанию** (worker, без ручных вызовов):
- загрузка всех источников — в часы `INGEST_SCHEDULE_HOURS` (по умолчанию
  `0,6,12,18` UTC; пусто — выключено), корпус событий копится сам;
- догрузка эмбеддингов событиям без вектора — раз в час (в :30), плюс
  пересчёт эмбеддингов пользователей, лайкнувших эти события. Вручную:
  `Invoke-RestMethod -Method Post -Uri "$api/backfill-embeddings" -Headers $h`.

**Сколько событий и есть ли у них эмбеддинги:**

```powershell
dc exec postgres psql -U eventmind -c "SELECT count(*) AS events, count(embedding) AS with_embedding FROM events;"
```

`with_embedding` должен совпадать с `events` (то же видно в `status` как
`events_without_embedding = 0`). Первая нормализация после чистого запуска
дольше: скачивается модель эмбеддингов (~470 МБ) в том `hf-cache`, дальше она
берётся из кэша. Если часть событий осталась без вектора — их досчитает
hourly-backfill или ручной `backfill-embeddings`.

**Статус провайдера и автоматического выключателя**:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/admin/llm/status" -Headers $h
```

---

## 6. Режим B: backend на хосте (эмбеддинги, тесты, eval)

Нужны `uv` и Node.js (п. 0).

**6.1. Инфраструктура в Docker, приложения из Docker остановить:**

```powershell
dc up -d postgres redis mailhog migrate
dc stop api worker web
dc stop bot                   # бот в Docker тоже остановить
```

**6.2. Зависимости backend** (первый раз долго: torch ≈ сотни МБ):

```powershell
cd backend
uv sync --extra dev --extra ml --extra bot
```

**6.3. Адреса для хоста.** В `.env` они рассчитаны на Docker-сеть;
переменные оболочки имеют приоритет над `--env-file`, поэтому переопределяем
их в окне PowerShell:

```powershell
$env:DATABASE_URL = "postgresql+asyncpg://eventmind:eventmind@localhost:5432/eventmind"
$env:REDIS_URL = "redis://localhost:6379/0"
$env:SMTP_HOST = "localhost"
$env:API_INTERNAL_URL = "http://localhost:8000"
```

**6.4. Запуск** — каждый процесс в своём окне PowerShell (в каждом окне
повторить п. 6.3 и `cd backend`):

```powershell
# окно 1 — API
uv run --env-file ../.env alembic upgrade head
uv run --env-file ../.env uvicorn eventmind.interfaces.api.main:app --reload --port 8000

# окно 2 — worker (outbox, дайджесты, фоновые задачи)
uv run --env-file ../.env arq eventmind.interfaces.worker.main.WorkerSettings

# окно 3 — бот (если задан BOT_TOKEN)
uv run --env-file ../.env python -m eventmind.interfaces.bot.main
```

Первый вызов эмбеддингов скачает модель MiniLM в кэш HuggingFace.
Предупреждение про симлинки на Windows безвредно; убрать:
`setx HF_HUB_DISABLE_SYMLINKS_WARNING 1`.

**6.5. Веб** (окно 4, из корня репозитория):

```powershell
cd web
npm ci
$env:API_BASE_URL = "http://localhost:8000"
npm run dev            # http://localhost:3000
```

Дальше — п. 5 (загрузка и нормализация теми же запросами), нормализация идёт в
API на хосте.

---

## 7. Telegram-бот

Нужны `BOT_TOKEN`, `TELEGRAM_BOT_USERNAME`, `API_SHARED_SECRET` в `.env`.

Режим A: бот поднимается вместе со стеком (`dc up -d`), если в `.env` задан
`BOT_TOKEN`; без токена контейнер `bot` штатно завершается — это нормально.
После правки `.env`:

```powershell
dc up -d bot
dc logs -f bot
```

Что умеет бот: `/start` (регистрация прямо в Telegram + онбординг «о себе →
формат → город»), `/feed` (лента по 5), `/saved`, `/settings`, `/search`
(прямой поиск); свободный текст — диалоговый помощник (агент): ищет,
объясняет, предлагает правки профиля с кнопками «Да / Нет»; `/reset` — новый
разговор. Под карточками — 👍 ⭐ 👎 📖 🔍 (похожие).

Режим B — окно 3 из п. 6.4.

**Привязка аккаунта:** веб → **Настройки → Привязка Telegram** → открыть
выданную ссылку `t.me/<бот>?start=<токен>` → в боте `/feed`.

Если аккаунт уже есть на сайте, используйте ссылку привязки до отдельной регистрации в боте.

---

## 8. Проверить, что всё работает

1. Зарегистрироваться в вебе (или войти демо-аккаунтом); письмо с
   подтверждением видно в Mailhog (http://localhost:8025).
2. **Настройки → «О себе»**: написать пару фраз («backend на Go, хочу в ML,
   фронтенд не интересен») → «Сохранить и разобрать». Ниже появится «Как
   система вас видит» (роль, уровень, стек, интересы, «не интересно», цели), а
   лента станет персональной сразу, без лайков.
3. Открыть ленту, поставить несколько 👍 / ⭐ / 👎; оценённое из ленты уходит.
4. Обновить ленту — порядок должен поменяться (кэш рекомендаций
   сбрасывается после каждой оценки).
5. Поиск обычной фразой: «онлайн конференции по AI в ноябре».
6. Бот: `/feed`, кнопки под карточками, свободный текст как поиск.

---

## 9. Тесты и проверки кода

Из папки `backend` (нужен `uv`):

```powershell
uv sync --extra dev
uv run ruff check .
uv run mypy src eval
uv run lint-imports
uv run pytest tests/unit
uv run pytest tests/integration -m integration   # нужен запущенный Docker
uv run python -m eval.run                         # offline-eval
```

Веб (из папки `web`): `npm run typecheck`, `npm run lint`, `npm run build`.

---

## 10. Остановка и сброс

```powershell
dc down          # остановить, данные сохраняются
dc down -v       # остановить и УДАЛИТЬ данные (БД, Grafana)
dc up --build -d # пересобрать после изменений кода или зависимостей
```

---

## 11. Типичные проблемы

| Симптом | Причина и решение |
|---|---|
| `docker: error during connect` / нет Server в `docker version` | Docker Desktop не запущен или ещё стартует — дождаться **Engine running** |
| Docker требует виртуализацию / WSL | Включить VT-x / AMD-V в BIOS; обновить WSL: `wsl --update` |
| Порт занят (`8000`, `3000`, `5432`, `6379`, `8025`, `3001`, `9090`) | Найти процесс: `netstat -ano \| findstr :8000`; закрыть его или поменять порт в `deploy/docker-compose.yml` |
| Сборка висит на `FROM ghcr.io/astral-sh/uv…` (слой `0B / 28MB`), а Docker Hub качается | Docker не может скачать слой с CDN GitHub Container Registry (сеть, VPN, прокси, DNS внутри Docker). Проверить VPN/прокси, в Docker Desktop → Settings → Resources → Network / Proxies; перезапустить Docker Desktop; повторить `dc build` |
| Сервис падает с кодом 78 | Не заполнены обязательные переменные — сообщение в логах называет какие (`dc logs <сервис>`) |
| Странные значения переменных / ошибки парсинга `.env` | `.env` сохранён с `CRLF` или в кодировке не UTF-8 — пересохранить в `LF` / UTF-8 |
| `with_embedding` меньше `events` | Вызвать `backfill-embeddings` (п. 5). Если не помогает — смотреть `dc logs api` / `dc logs worker` на `event_embedding_failed` / `embedding_backfill_failed`: нет сети для скачивания модели, нехватка памяти Docker (дать ≥ 4 ГБ в Settings → Resources) или образ собран без ML (`EXTRAS` без `--extra ml`) |
| Нормализация падает / `failed` в статусе | LLM недоступна: проверить ключ, баланс выбранного сервиса и `/api/v1/admin/llm/status`; повторить `retry-failed` |
| `403 forbidden` на ingestion | Не передан или не совпадает `X-API-Key` с `API_SHARED_SECRET` |
| Бот молчит | Нет `BOT_TOKEN` / `API_SHARED_SECRET`, не запущен профиль `bot`, или аккаунт не привязан (`/start <токен>`) |
| Веб не видит API в режиме B | Не задан `API_BASE_URL=http://localhost:8000` перед `npm run dev` |
| В режиме B `connection refused` к БД | Не выполнен п. 6.3 в этом окне PowerShell или не запущены `postgres` / `redis` |

## Обновление аккаунтов до 0017

Сначала сделать резервную копию и проверить на копии базы. До внешнего входа проверить старые автоматические связи Google с парольными аккаунтами у владельцев. Оставить GOOGLE_OAUTH_CLIENT_ID пустым, пока проверка не завершена. Количество повторяющихся пар можно проверить без вывода идентификаторов.

```sql
SELECT count(*) FROM (
  SELECT oauth_provider, oauth_sub FROM users
  WHERE oauth_provider IS NOT NULL AND oauth_sub IS NOT NULL
  GROUP BY oauth_provider, oauth_sub HAVING count(*) > 1
) AS duplicates;
```

При ненулевом результате остановиться. Разбор владельцев и миграция данных требуют отдельного решения. Не сливать аккаунты автоматически. Остановить старые API и worker, применить alembic upgrade head, запустить согласованные версии и проверить /ready. Миграция 0017 добавляет номер версии сессии и уникальность пары провайдера и идентификатора. Существующие связи и пароли не меняются. Токены входа без версии перестают действовать, потребуется повторный вход. При откате остановить сервисы и сменить JWT_SECRET до запуска старой версии, чтобы отозванные токены не стали действительными снова. Это также отменит прежние подписанные ссылки. Предпочтителен откат приложения с сохранением столбца и ограничения, Google оставить выключенным.
