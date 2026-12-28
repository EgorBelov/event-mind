"""Уточнение слишком широкой темы только при прямом основании в анонсе."""

import re

_DB = re.compile(
    r"\b(?:postgres(?:ql)?|mysql|sqlite|clickhouse|mongodb|sql|субд|бд|баз[аы] данных)\b", re.I
)
_STORAGE = re.compile(
    r"\b(?:индекс\w*|транзакц\w*|шардирован\w*|секционирован\w*|таблиц\w*|"
    r"хранени\w* данных|план\w* выполнени\w* запрос\w*|резервн\w* копи\w*)\b",
    re.I,
)
_LANGUAGE = re.compile(r"\b(?:Python|JavaScript|TypeScript|Java|Rust|Go|Kotlin|Swift)\b")
_GENERAL = {"backend", "frontend", "programming", "programming_languages", "development"}
_APPLICATION = re.compile(
    r"\b(?:серверн\w+|интерфейс\w*|бэкенд\w*|фронтенд\w*|тестирован\w*|"
    r"backend|frontend|web|testing|devops|fastapi|django|react|vue|api gateway|"
    r"машинн\w+ обучен\w+|machine learning)\b",
    re.I,
)


def refine(topics: list[str], title: str, description: str) -> list[str]:
    if not topics:
        return topics
    text = title + "\n" + description
    if re.search(r"\b(?:без|вместо|не|кроме|without|not|except)\b", text, re.I):
        return topics
    if _APPLICATION.search(text):
        if (
            "ai_ml" in topics
            and "data_science" in topics
            and _DB.search(text)
            and _STORAGE.search(text)
        ):
            return [t for t in topics if t not in {"data_science", "databases"}] + ["databases"]
        # Язык в описании приложения не всегда самостоятельное направление.
        if {"backend", "frontend"}.intersection(topics) and not _LANGUAGE.search(title):
            tools = {lang.lower() for lang in _LANGUAGE.findall(description)}
            return [t for t in topics if t not in tools]
        return topics
    if _DB.search(title) or (_DB.search(text) and _STORAGE.search(text)):
        # Не стираем самостоятельные предметные направления, например ИИ.
        generic = _GENERAL | {"data_science", "sql", "postgresql", "mysql", "databases"}
        if generic.intersection(topics):
            return [t for t in topics if t not in generic] + ["databases"]
        return topics
    languages = set(_LANGUAGE.findall(title))
    languages.update(
        re.findall(
            rf"(?:язык[аеу]?\s+({_LANGUAGE.pattern}))",
            description,
        )
    )
    languages.update(re.findall(rf"^({_LANGUAGE.pattern}) (?:Events|Conference)\b", description))
    if len(languages) == 1:
        code = next(iter(languages)).lower()
        if set(topics) <= _GENERAL | ({"go", "golang"} if code == "go" else {code}):
            return [code]
    return topics
