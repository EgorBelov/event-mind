"""Малый контрольный набор. Секция организатора служит только для оценки."""
from __future__ import annotations

import csv
import hashlib
import random
import re
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup

from eval.real.data import CorpusEvent, Persona

SOURCE = "https://highload.ru/moscow/2024/abstracts"
# Два способа выразить один и тот же интерес. Не подбираем формулировки по результатам.
TRACKS = {
    "Архитектура": (
        "Интересует архитектура высоконагруженных систем и микросервисов.",
        "Хочу понять, как делить большой сервис на части и выдерживать рост числа запросов.",
    ),
    "Базы данных и системы хранения": (
        "Интересуют базы данных, SQL, репликация и системы хранения.",
        "Хочу быстрее находить записи в больших таблицах и не терять изменения при сбоях.",
    ),
    "Platform Engineering": (
        "Интересует Platform Engineering и внутренние платформы разработки.",
        "Хочу дать командам единый способ самостоятельно создавать окружения и запускать сервисы.",
    ),
    "DevOps-практики и культура": (
        "Интересуют практики DevOps, культура и автоматизация CI/CD.",
        "Хочу, чтобы разработчики и инженеры эксплуатации вместе улучшали выпуск новых версий.",
    ),
    "Безопасность": (
        "Интересуют информационная безопасность, кибератаки и защита приложений.",
        "Хочу выявлять угрозы и предотвращать утечки информации в рабочих сервисах.",
    ),
    "Эксплуатация систем": (
        "Интересуют эксплуатация систем, мониторинг и SRE.",
        "Дежурю по сервисам. Хочу быстрее замечать неполадки и восстанавливать работу после сбоев.",
    ),
    "BigData и инфраструктура машинного обучения (data engineering)": (
        "Интересует инженерия данных, Big Data и инфраструктура машинного обучения.",
        "Хочу наладить сбор и обработку больших потоков записей для обучения моделей.",
    ),
    "Нейронные сети и искусственный интеллект (data science)": (
        "Интересуют нейронные сети, искусственный интеллект и языковые модели.",
        "Хочу научить программу понимать тексты, отвечать на вопросы и делать прогнозы.",
    ),
}


@dataclass
class Study:
    events: list[CorpusEvent]
    personas: list[Persona]
    targets: dict[str, set[int]]


def fingerprint(event: CorpusEvent) -> str:
    return hashlib.sha256(f"{event.title}\n{event.description}".encode()).hexdigest()


def sample(html: str, *, size: int = 5, seed: int = 42) -> Study:
    soup = BeautifulSoup(html, "lxml")
    rng = random.Random(seed)
    events: list[CorpusEvent] = []
    personas = []
    targets = {}
    seen: set[int] = set()
    for number, (track, queries) in enumerate(TRACKS.items()):
        group: dict[int, CorpusEvent] = {}
        for block in soup.select(".thesis__block"):
            heading = block.select_one(".thesis__block-title")
            name = heading.get_text(" ", strip=True) if heading else ""
            if re.sub(r"\s*\(\d+\)$", "", name) != track:
                continue
            for card in block.select(".thesis__item"):
                a = card.select_one("a.thesis__item-title-link[href]")
                desc = card.select_one(".thesis__text")
                if not a or not desc or not card.select_one(".thesis__item-status--adopted"):
                    continue
                m = re.fullmatch(r"/moscow/2024/abstracts/(\d+)", str(a["href"]))
                if not m or int(m[1]) in seen:
                    continue
                title = " ".join(a.stripped_strings)
                text = " ".join(desc.get_text(" ", strip=True).split())
                if title and text:
                    group[int(m[1])] = CorpusEvent(
                        id=int(m[1]), title=title, description=text,
                        source="highload2024", source_url=f"{SOURCE}/{m[1]}",
                    )
        if len(group) < size:
            raise ValueError(f"Недостаточно докладов в секции {track}")
        ids = rng.sample(sorted(group), size)
        events.extend(group[i] for i in ids)
        seen.update(ids)
        for tag, query in zip(("direct", "task"), queries, strict=True):
            pid = f"{number + 1}-{tag}"
            personas.append(Persona(pid, query))
            targets[pid] = set(ids)
    if len({fingerprint(e) for e in events}) != len(events):
        raise ValueError("Повтор описания")
    return Study(sorted(events, key=lambda e: e.id), personas, targets)


def review_sheet(study: Study, output: Path, *, seed: int = 42) -> None:
    """Все пары в случайном порядке. Не перезаписываем начатую разметку."""
    pairs = [(person, event) for person in study.personas for event in study.events]
    random.Random(seed).shuffle(pairs)
    with output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow([
            "Запрос", "Название доклада", "Программа", "Оценка от 0 до 3", "Примечание"
        ])
        for person, event in pairs:
            title = event.title.strip()
            if title.startswith(("=", "+", "-", "@")):
                title = "'" + title
            writer.writerow([person.about, title, event.source_url, "", ""])
