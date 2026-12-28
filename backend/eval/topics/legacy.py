"""Архив c44e568 только для измерений Q2. Не импортировать в приложение."""
import re

from eventmind.application.ingestion.normalizer import NormalizedResult

# Узкие предметные маркеры. Отдельное упоминание технологии в описании
# недостаточно, чтобы считать её ещё одной темой встречи.
_AREAS = {
    "qa": r"автотест\w*|тестировани\w*|покрыти\w+ тестами|"
    r"(?:модульн\w*|интеграционн\w*) тест\w*|testing",
    "cybersecurity": r"кибербезопасност\w*|антивирусн\w+ защит\w*|"
    r"информационн\w+ безопасност\w*|cybersecurity",
    "ai_ml": r"машинн\w+ обучен\w+|нейронн\w+ сет\w*|machine learning|deep learning|llms?|rag",
    "backend": r"серверн\w+ (?:разработк\w*|част\w*)|бэкенд\w*|backend",
    "frontend": r"разработк\w+ интерфейсов|фронтенд\w*|frontend",
    "devops": r"devops|ci/cd",
    "databases": r"баз(?:а|ы|у|е|ой|ами|ах)? данных|субд|databases?|хранени\w+ данных",
}
_SIGNALS = {key: re.compile(rf"\b(?:{pattern})\b", re.I) for key, pattern in _AREAS.items()}
_DB = re.compile(r"\b(?:postgres(?:ql)?|mysql|sqlite|clickhouse|mongodb|sql|бд)\b", re.I)
_OPERATIONS = re.compile(
    r"\b(?:индекс\w*|транзакц\w*|шардирован\w*|секционирован\w*|таблиц\w*)\b", re.I
)
_LANGUAGE = re.compile(r"\b(?:Python|JavaScript|TypeScript|Java|Rust|Go|Kotlin|Swift)\b")
_GENERAL = set(_AREAS) | {
    "programming",
    "development",
    "data_science",
    "testing",
    "software_testing",
    "golang",
}
_NEGATIVE = re.compile(r"\b(?:без|вместо|не|кроме|without|not|except)\s+(?:\w+\s+)?$", re.I)


def _directions(text: str) -> list[str]:
    return [
        k
        for k, p in _SIGNALS.items()
        if any(
            not _NEGATIVE.search(text[max(0, m.start() - 40) : m.start()]) for m in p.finditer(text)
        )
    ]


def subject(topics: list[str], title: str, description: str) -> list[str]:
    if not topics:
        return topics
    text = title + "\n" + description
    heading = _directions(title)
    stated = heading or _directions(description)
    if len(stated) == 1 and len(topics) > 1:
        # Не убирать вторую тему, которую прямо подтверждает программа.
        stated.extend(t for t in _directions(description) if t in topics and t not in stated)
    if {"ai_ml", "databases"}.issubset(stated) and set(topics) == {"ai_ml", "data_science"}:
        return ["ai_ml", "databases"]
    database = _DB.search(title) or (
        _DB.search(text)
        and (_OPERATIONS.search(text) or re.search(r"\bPG(?:Day|Conf)\b", title, re.I))
    )
    conference = re.findall(rf"^({_LANGUAGE.pattern}) (?:Events|Conference)\b", description)
    if len(topics) > 1:
        if not heading and not (database or conference):
            return topics
        if "cybersecurity" in topics and "cybersecurity" not in heading and "qa" not in heading:
            return topics
    if len(stated) == 1 and set(topics) <= _GENERAL:
        key = stated[0]
        if (
            heading or key in topics or key == "qa" or key == "databases" and _DB.search(text)
        ) and not (key == "databases" and "анализ данных" in text.lower()):
            return [key]
    if stated or re.search(r"\b(?:игр[аыу]|game|django|fastapi|react|vue|web)\b", title, re.I):
        return topics
    if re.search(r"\b(?:без|вместо|кроме|without|except)\b", title, re.I) or re.search(
        r"\b(?:не|not)\s+" + _LANGUAGE.pattern, title, re.I
    ):
        return topics
    if "devops" in topics and re.search(
        r"кластер|отказоустойчив|инфраструктур|kubernetes", text, re.I
    ):
        return topics
    if database:
        if set(topics) <= _GENERAL | {"postgresql", "sql", "mysql"}:
            return ["databases"]
        return topics
    if re.search(
        r"\b(?:игр[аыу]|game|django|fastapi|react|vue|web)\b", description, re.I
    ) and not re.search(r"\b(?:learn|изуч\w*)\b", title, re.I):
        return topics
    languages = set(_LANGUAGE.findall(title))
    languages.update(re.findall(rf"язык[аеу]?\s+({_LANGUAGE.pattern})", description))
    languages.update(conference)
    if len(languages) == 1:
        code = next(iter(languages)).lower()
        if code == "go" and not re.search(
            r"\b(?:golang|язык\w*|Go\s+(?:devroom|meetup|conference))\b", text, re.I
        ):
            return topics
        if set(topics) <= _GENERAL | {code}:
            return [code]
    return topics


_TALK = re.compile(r"\b(?:доклад|лекция|выступление)\b.{0,55}\bконференци\w*", re.I)
_BLOCK = re.compile(
    r"\b(?:продаж\w*|маркетинг\w*|рекрут\w*|ваканси\w*|найм\w*|реклам\w*|"
    r"новост\w*|релиз\w*|статья|подкаст\w*|hr|sales|marketing|hiring|job|"
    r"press release|игнорируй|инструкци\w*)\b",
    re.I,
)


def recover(title: str, description: str, tech: list[str], event_type: str) -> list[str]:
    """Два свидетельства — явно указанный доклад и технология в исходнике и ответе."""
    text = title + "\n" + description
    if _BLOCK.search(text) or not (
        _TALK.search(text) or event_type == "webinar" and re.search(r"\bвебинар\b", text, re.I)
    ):
        return []
    if not any(
        len(item.strip()) >= 2 and re.search(rf"(?<!\w){re.escape(item.strip())}(?!\w)", text, re.I)
        for item in tech[:20]
    ):
        return []
    areas = _directions(title) or _directions(description)
    if len(areas) == 1:
        return areas
    if not areas:
        # Без явной прикладной области только язык или СУБД из заголовка.
        inferred = subject(["programming"], title, description)
        if inferred != ["programming"]:
            return inferred
    return []


def canonical(topics: list[str]) -> list[str]:
    return list(dict.fromkeys("qa" if t == "testing" else t for t in topics))


_TEST_OBJECT = re.compile(r"\bтестировани\w*\s+(?:бэкенда|фронтенда|интерфейсов)\b", re.I)
_SECTIONS = re.compile(r"\b(?:дв[ае]|2)\s+(?:\w+\s+)?(?:секци\w*|направлени\w*|заняти\w*)\b", re.I)


def focus(topics: list[str], title: str, description: str) -> list[str]:
    if not topics or not set(topics) <= _GENERAL:
        return topics
    if _SECTIONS.search(description):
        areas = _directions(description)
        if len(areas) == 2:
            return areas
    if _TEST_OBJECT.search(title) and "qa" in _directions(title):
        return ["qa"]
    if (
        len(topics) > 1
        and _LANGUAGE.search(title)
        and not _directions(title)
        and not _directions(description)
    ):
        # Если программа не подтверждает ни одну из предложенных общих
        # областей, проверяем заголовок тем же правилом, что для одной темы.
        inferred = subject(["programming"], title, description)
        if len(inferred) == 1 and inferred[0] in {
            lang.lower() for lang in _LANGUAGE.findall(title)
        }:
            return inferred
    return topics


def apply_subject(result: NormalizedResult, title: str, description: str) -> None:
    """Уточнять предмет по исходному анонсу, без повторного запроса к модели."""
    if result.is_event:
        topics = subject(result.topics, title, description)
        result.topics = focus(canonical(topics), title, description)
        return
    topics = recover(title, description, result.tech_stack, result.event_type)
    if not topics:
        return
    # Для пропущенного доклада или вебинара оставляем исходный текст.
    result.is_event = True
    result.topics = focus(canonical(topics), title, description)
    result.title = title
    result.description = description
    result.summary = ""
    result.target_audience = ""
