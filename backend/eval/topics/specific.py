"""Уточнение слишком широких тем по явным признакам программы."""

import re

_LANGUAGE = re.compile(r"\b(?:Python|JavaScript|TypeScript|Java|Rust|Go|Kotlin|Swift)\b")
_DB = re.compile(
    r"\b(?:postgres(?:ql)?|mysql|sqlite|clickhouse|mongodb|sql|субд|бд|баз\w* данных)\b", re.I
)
_STORAGE = re.compile(
    r"\b(?:индекс\w*|транзакц\w*|шардирован\w*|секционирован\w*|таблиц\w*|"
    r"хранени\w* данных|план\w* выполнени\w* запрос\w*|резервн\w* копи\w*)\b",
    re.I,
)
_TESTS = re.compile(
    r"\b(?:автоматизаци\w* тестирован\w*|(?:интеграционн\w*|модульн\w*) тест\w*|"
    r"(?:unit|automated|integration) testing)\b",
    re.I,
)
_APPLICATION = re.compile(
    r"\b(?:серверн\w+|интерфейс\w*|бэкенд\w*|фронтенд\w*|игр[аыу]|тестирован\w*|"
    r"backend|frontend|web|testing|devops|fastapi|django|react|vue|api gateway|"
    r"машинн\w+ обучен\w+|machine learning)\b",
    re.I,
)
_NEGATION = re.compile(r"\b(?:без|вместо|не|кроме|without|not|except)\b", re.I)
_GENERAL = {"backend", "frontend", "programming", "programming_languages", "development"}


def refine_topics(topics: list[str], title: str, description: str) -> list[str]:
    """Не создаём событие по одним ключевым словам. Сохраняем отдельные направления."""
    if not topics:
        return topics
    text = title + "\n" + description
    # Отрицание в описании может относиться к другому факту. Когда
    # предмет есть в заголовке, проверяем отрицание в самом заголовке.
    direct = _LANGUAGE.search(title) or _DB.search(title) or _TESTS.search(title)
    if _NEGATION.search(title if direct else text):
        return topics
    if _TESTS.search(text) and set(topics) <= _GENERAL | {
        "qa",
        "testing",
        "software_testing",
        "quality_assurance",
        "databases",
    }:
        return ["qa"]
    if _DB.search(title) or (_DB.search(text) and _STORAGE.search(text)):
        if not _APPLICATION.search(text) or "ai_ml" in topics:
            generic = _GENERAL | {"sql", "postgresql", "mysql", "databases"}
            if "анализ данных" not in text.lower():
                generic.add("data_science")
            if generic.intersection(topics):
                return [t for t in topics if t not in generic] + ["databases"]
        return topics
    if _APPLICATION.search(text):
        return topics
    languages = set(_LANGUAGE.findall(title))
    languages.update(re.findall(rf"язык[аеу]?\s+({_LANGUAGE.pattern})", description))
    languages.update(re.findall(rf"^({_LANGUAGE.pattern}) (?:Events|Conference)\b", description))
    if len(languages) == 1:
        code = next(iter(languages)).lower()
        if code == "go" and not re.search(
            r"\b(?:golang|язык\w*|Go\s+(?:devroom|meetup|conference))\b", text, re.I
        ):
            return topics
        if set(topics) <= _GENERAL | ({"go", "golang"} if code == "go" else {code}):
            return [code]
    return topics
