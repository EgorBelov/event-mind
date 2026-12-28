"""Одна тема тестирования для двух равнозначных обозначений модели."""


def canonical(topics: list[str]) -> list[str]:
    return list(dict.fromkeys("qa" if t == "testing" else t for t in topics))
