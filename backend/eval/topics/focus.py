"""Приоритет явно названного предмета над инструментом и объектом работы."""

import re

from eval.topics.subject import _GENERAL, _LANGUAGE, _directions, subject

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
