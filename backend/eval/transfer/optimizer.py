"""Последовательный поиск, возобновление из неизменяемых заявок и журнала."""

import asyncio
import fcntl
import json
from pathlib import Path

from pydantic import BaseModel

from eval.topics.accept import METRICS
from eval.transfer.iterate import feedback, measure, rank, save
from eval.transfer.live import DISCIPLINE, ROOT, Row, cases, messages
from eval.transfer.search_io import HOME, SCHEMAS, Journal, Pause
from eventmind.application.ports.llm import LLMMessage

BASE = {"shape": "D2", "prompt": DISCIPLINE}
GROUPS = ("all", "public", "synthetic")


class Edit(BaseModel):
    diagnosis: str
    hypothesis: str
    instruction: str


def locked(path: Path, data: Row) -> None:
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise Pause(f"Несовместимая версия {path.name}")
    else:
        save(path, data)


def guard(a: Row, b: Row) -> list[str]:
    reasons = []
    c = a["checks"]
    if c["false_events"]:
        reasons.append("false_events")
    if c["failures"]:
        reasons.append("failures")
    for field in ("it", "tech", "day", "format"):
        for m in METRICS:
            x, y = c[field][m], b["checks"][field][m]
            if y is not None and (x is None or x < y - 0.0100001):
                reasons.append(field + "/" + m)
    return reasons


def reject(a: Row, b: Row) -> list[str]:
    reasons = guard(a, b)
    if (a["all"]["f1"] or 0) < (b["all"]["f1"] or 0):
        reasons.append("f1")
    if rank(a) <= rank(b):
        reasons.append("rank")
    return reasons


def floor(a: Row) -> list[str]:
    return [g + "/" + m for g in GROUPS for m in METRICS if (a[g][m] or 0) < 0.80]


def control(split: str, repeat: int) -> list[Row]:
    data = json.loads((ROOT / "d2" / f"{split}.json").read_text())
    return [a for a in data["attempts"] if a["id"].endswith(f"/trial/{repeat}")]


def describe(a: Row) -> str:
    return (
        feedback(a)
        + "; extra + missing = "
        + str(sum(bool(e["extra"] and e["missing"]) for e in a["all"]["errors"].values()))
    )


def spec_key(a: Row) -> str:
    return (
        str(a["shape"])
        + str(a.get("analysis_field", ""))
        + " "
        + " ".join(a["prompt"].casefold().split())
    )


async def propose(
    j: Journal, name: str, champ: Row, best: Row, history: list[Row], seen: set[str]
) -> Row | None:
    recent = history[-8:]
    request = (
        "Ты исследователь методов семантической классификации. Сначала диагностируй ошибки "
        "лучшей инструкции. В истории отражены ошибки и прошлые гипотезы. Предложи ДРУГОЙ "
        "механизм проверки смысла, меняй гипотезу при отсутствии прогресса. В instruction дай "
        "только короткую новую вставку на русском в начало правил определения тем, до 500 "
        "знаков. Универсальный принцип, никаких примеров, словарей, имён, названий дисциплин, "
        "кодов, конкретных терминов, чисел, ограничений количества тем, ссылок на эксперимент "
        "и на прошлые попытки. Поля схемы не меняй. Не копируй действующую инструкцию. Один "
        "ход — одна проверяемая причина. Важны самостоятельность результатов, точность уровня "
        "обобщения, отличие предмета от объекта и инструментов, неявное обучение, отрицание и "
        "нетехнические события. Минимум 80% точности, полноты и F1 в каждой группе, нельзя "
        "ухудшать смежные поля. Метрики групп идут в порядке precision, recall, f1. "
        "extra_only — только лишние метки, missing_only — только пропуски.\n"
        + champ["prompt"]
        + "\n"
        + describe(best)
        + "\n"
        + json.dumps(recent, ensure_ascii=False)
    )
    path = HOME / f"{name}-editor.json"
    mode = "insert"
    if path.exists():
        saved = json.loads(path.read_text())
        mode = saved.get("mode", "insert")
        request = saved["request"]
    else:
        modes = ("field", "replace", "field", "insert")
        mode = modes[(len(history) + 1) % len(modes)]
        goals = (
            "проверка границы между предметом и его окружением через заменимость",
            "сначала сформулировать обещание всей программы, затем разграничить "
            "самостоятельные модули",
            "проверка допустимости технического обучения и самостоятельности дисциплины",
            "переносимость навыка и выбор уровня абстракции дисциплины",
            "различать разбор практики и простое упоминание, не терять скрытые темы",
            "сверка названия с полным описанием и снятие смысловых дублей",
            "вывести название предмета без привязки к существующему списку и затем сопоставить",
            "контрпример к лишней и к пропущенной теме как способ самопроверки",
            "новый метод, которого нет в прошлых гипотезах",
        )
        request += "\nПроверь новую гипотезу: " + goals[len(history) % len(goals)]
        if mode == "field":
            request = request.replace(
                "только короткую новую вставку на русском в начало правил определения "
                "тем, до 500 знаков.",
                "только описание нового обязательного текстового поля interpretation, "
                "до 500 знаков. Оно заполняется перед остальными полями. Укажи, что "
                "именно кратко записать для разрешения неоднозначности.",
            ).replace("Поля схемы не меняй.", "")
        if mode == "replace":
            request = request.replace(
                "в начало правил определения тем",
                "вместо абзаца от «Выбери одну область» до «Если весь курс». Объясни, "
                "как выделить самостоятельные темы без ограничений количества",
            )
        request = request.replace("до 500 знаков", "очень кратко, не указывай объём ответа")
        request += "\nТекущая форма: " + str(champ.get("analysis_field", champ["shape"]))
        save(path, {"request": request, "mode": mode})

    await j.call(name + "/editor", "editor", [LLMMessage(role="user", content=request)], Edit)
    edit = j.done[name + "/editor"]["answer"]
    if not edit:
        raise Pause("Ошибка редактора")
    text = edit["instruction"].strip()
    if not text or len(text) > 500 or any(x.isdigit() for x in text):
        return None
    spec = {
        **champ,
        "prompt": champ["prompt"].replace(
            "Сначала оцени содержание", text + "\nСначала оцени содержание", 1
        ),
    }
    if mode == "field":
        spec = {**champ, "analysis_field": text}
    elif mode == "replace":
        src = champ["prompt"]
        if "Выбери одну область" in src:
            spec = {
                **champ,
                "prompt": src[: src.index("Выбери одну область")]
                + text
                + "\n"
                + src[src.index("Если весь курс") :],
            }
    if spec_key(spec) in seen:
        return None
    return spec


async def search(j: Journal) -> None:
    datasets = {k: cases(k) for k in ("transfer", "independent")}
    rows = [r for part in datasets.values() for r in part]
    baseline = control("transfer", 0) + control("independent", 0)
    locked(
        HOME / "inputs.json",
        {
            "rows": rows,
            "messages": [messages(r, "trial", "D2")[1].content for r in rows],
            "schema": {k: v.model_json_schema() for k, v in SCHEMAS.items()},
            "control": BASE,
        },
    )
    champ = BASE
    leader = "D2"
    best = measure(rows, baseline)
    locked(HOME / "D2-metrics.json", best)
    history: list[Row] = []
    seen = {spec_key(champ)}
    n = 0
    while True:
        n += 1
        name = {1: "plan", 2: "compact"}.get(n, f"v{n:04}")
        spec: Row | None
        if n <= 2:
            spec = {**BASE, "shape": name}
        else:
            spec = await propose(j, name, champ, best, history, seen)
        if spec is None:
            history.append({"name": name, "decision": "повтор или нарушение формата"})
            continue
        seen.add(spec_key(spec))
        locked(HOME / f"{name}.json", spec)
        runs = await j.run(name, spec, rows)
        stats = measure(rows, runs)
        locked(HOME / f"{name}-metrics.json", stats)
        reasons = reject(stats, best)
        entry = {
            "name": name,
            "parent": leader if n > 2 else "D2",
            "hypothesis": j.done.get(name + "/editor", {})
            .get("answer", {})
            .get("hypothesis", name),
            "errors": describe(stats),
            "reject": reasons,
            "below": floor(stats),
        }
        if not reasons and not floor(stats):
            from eval.transfer.confirm import confirm

            outcome = await confirm(j, name, spec, datasets)
            entry["confirmation"] = outcome
            if outcome["result"] == "human_review":
                save(
                    HOME / "state.json",
                    {"leader": name, "history": [*history, entry], "pending": "human_review"},
                )
                return
            reasons.append(outcome["result"])
            if outcome["result"] == "validation_failed":
                extra = datasets[outcome["split"]]
                rows = rows + extra
                baseline = baseline + await j.run("D2", BASE, extra)
                champ, leader, best = BASE, "D2", measure(rows, baseline)
        if not reasons:
            champ, leader, best = spec, name, stats
        history.append(entry)
        save(HOME / "state.json", {"leader": leader, "history": history})


async def main() -> None:
    with (HOME / "calls.jsonl").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            await search(Journal())
        except Pause as exc:
            print(str(exc), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
