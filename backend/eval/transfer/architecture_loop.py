"""Возобновляемая смена методов с парным контролем и отсевом."""

import asyncio
import fcntl
import json
from collections import Counter

from pydantic import BaseModel

from eval.transfer.architectures import METHODS, compute
from eval.transfer.iterate import save
from eval.transfer.live import ROOT, Row, cases
from eval.transfer.optimizer import GROUPS, guard, locked
from eval.transfer.search_io import Pause
from eval.transfer.semantic_graph import choose, graphs
from eval.transfer.semantic_io import DIR, Session, digest
from eval.transfer.semantic_loop import check, load, sealed
from eval.transfer.semantic_score import score
from eval.transfer.teaching import METHOD

EXTENSIONS = {
    **METHOD,
    "stack": "Обучаемое объединение прогнозов трёх экспертов",
    "gated": "Классификация после независимого допуска технических программ",
    "contrast": "Сопоставь исходную программу с независимым заданием и конкурирующим занятием",
    "dispatch": "Маршрутизация кратких карточек, исследований и разных занятий",
    "subset": "Двоичная проверка каждой возможной области независимо от соседей",
    "appeal": "Разрешение расхождений двух экспертов по первоисточнику",
    "cover": "Совместный выбор достаточного покрытия из открытого пула кандидатов",
}


class Proposal(BaseModel):
    diagnosis: str
    hypothesis: str
    instruction: str


EDITOR = """Ты исследуешь семантический анализ ИТ-мероприятий. По агрегатам ошибок
объясни возможную причину и предложи проверяемую гипотезу внутри указанного метода.
instruction — только инструкция модели, до 100 слов по-русски, как выбирать самостоятельные
области курса и избегать лишних тем, сохраняя полноту. Цель P,R,F1,устойчивость
всех групп от 80%, без ложных допусков. Никаких примеров, названий, ключевых слов,
списков исключений, ограничений числа тем, изменений формата и требований к полям."""


def vector(report: Row, stage: str = "final") -> list[float]:
    return [
        v
        for group in GROUPS
        for metric in ("precision", "recall", "f1")
        for v in sorted(m[stage][group][metric] or 0 for m in report["metrics"])
    ] + [report["stability"][stage][g] for g in GROUPS]


def real(report: Row, stage: str = "final") -> float:
    return min(m[stage]["public"]["f1"] or 0 for m in report["metrics"])


def progress(report: Row, best: Row) -> bool:
    return (
        len(report["metrics"]) == 2
        and real(report) - real(best) >= 0.02999999
        and all(a >= b for a, b in zip(vector(report), vector(best), strict=True))
        and not any(guard(d["final"], d["D2"]) or d["failed"] for d in report["details"])
    )


def retire(history: list[Row]) -> bool:
    failures = []
    for h in reversed(history):
        if h["accepted"] or h["method"] != history[-1]["method"]:
            break
        failures.append(h)
    return len(failures) >= 3 or (len(failures) >= 2 and all(r["loss"] for r in failures[:2]))


def feedback(r: Row) -> Row:
    return {
        "scores": [{g: m["final"][g] for g in GROUPS} for m in r["metrics"]],
        "errors": dict(
            Counter(e["why"] for m in r["metrics"] for e in m["final"]["errors"].values())
        ),
        "stability": r["stability"]["final"],
        "issues": r["reasons"],
    }


async def proposal(j: Session, state: Row, name: str, method: str) -> Row:
    path = DIR / f"{name}.json"
    if path.exists():
        return dict(load(path))
    history = state["history"]
    prev = history[-1]["name"] if history else "tree"
    parent = state["leader"]
    task = {
        "method": METHODS.get(method, EXTENSIONS.get(method, method)),
        "control": feedback(load(DIR / f"{parent}-wide.json")),
        "previous": feedback(load(DIR / f"{prev}-wide.json")),
        "experiment": [
            "Проверка самостоятельности итоговых умений",
            "Контрфактическая замена средств",
            "Область технической ответственности и границы",
        ][sum(h["method"] == method for h in history) % 3],
        "avoid": load(DIR / f"{prev}.json").get("hypothesis", "")[:250],
        "instruction_goal": "Напиши новую инструкцию специально для experiment и "
        "method. Объясни, когда анонс не технический.",
    }
    if method == "stack":
        used = [load(DIR / (h["name"] + ".json"))["mode"] for h in history if h["method"] == method]
        options = [mode for mode in ("agreement", "rank", "size") if mode not in used]
        if not options:
            raise Pause("Проверены признаки объединения")
        task["experiment"] = "Выбери признаки из вариантов: " + ", ".join(options)
        instruction = """Проанализируй ошибки классификации. Выбери признаки логистической
регрессии для объединения предложенных дисциплин по оценкам трёх семантических
моделей, объясни гипотезу. В instruction верни только выбранный вариант из experiment.
agreement — совпадение голосов, rank дополнительно учитывает позиции тем, size также
учитывает размеры списков. Начинай с наиболее простых вариантов."""
        a = (
            await j.batch(
                "editor", 0, instruction, Proposal, {name: json.dumps(task, ensure_ascii=False)}
            )
        )[name]["answer"]
        if not a:
            raise Pause("Нет решения")
        mode = a["instruction"] if a["instruction"] in options else options[0]

        def best_instruction(m: str) -> str:
            candidate = max(
                (h for h in history if h["method"] == m and h["full"]), key=lambda h: h["worst"]
            )
            return str(load(DIR / (candidate["name"] + ".json"))["instruction"])

        spec = {
            "method": method,
            **a,
            "mode": mode,
            "subject": best_instruction("gated"),
            "routed": best_instruction("dispatch"),
        }
        locked(path, spec)
        return spec
    idea = (
        await j.batch("editor", 0, EDITOR, Proposal, {name: json.dumps(task, ensure_ascii=False)})
    )[name]["answer"]
    if not idea:
        raise Pause("Нет гипотезы редактора")
    spec = {"method": method, **idea}
    if method == "appeal":
        winner = max(
            (h for h in history if h["method"] == "gated" and h["full"]), key=lambda h: h["worst"]
        )
        spec.update(
            source=load(DIR / (winner["name"] + ".json"))["instruction"], draft=winner["name"]
        )
    if method == "retrieve":
        spec["definitions"] = True
    if method in graphs():
        spec["graph"] = graphs()[method]
    elif method in ("review", "route", "panel"):
        winner = max(
            (h for h in history if h["method"] == "direct"), key=lambda h: (h["full"], h["worst"])
        )
        source = load(DIR / (winner["name"] + ".json"))
        spec.update(source=METHODS["direct"] + "\n" + source["instruction"], draft=winner["name"])
    locked(path, spec)
    return spec


async def trial(
    j: Session, name: str, spec: Row, split: str, rows: list[Row], fresh: bool = False
) -> Row:
    path = DIR / f"{name}-{split}.json"
    if path.exists():
        return dict(load(path))
    runs = []
    for n in (0, 1):
        runs.append(await compute(j, rows, spec, n))
        if n == 0 and split == "wide":
            first = await score(j, rows, {}, runs)
            locked(DIR / f"{name}-screen.json", first)
            if "false_events" in first["reasons"] or real(first) < min(
                real(first, "D2"),
                load(DIR / "s0023-wide.json")["metrics"][0]["final"]["public"]["f1"],
            ):
                locked(path, first)
                return first
    report = await score(j, rows, {}, runs, fresh)
    locked(path, report)
    return report


async def explore(j: Session) -> None:
    path = DIR / "research.json"
    state: Row = (
        load(path) if path.exists() else {"history": [], "leader": "s0023", "index": 0, "used": []}
    )
    rows = load(ROOT / "external.json") + cases("transfer")
    refs = load(DIR / "meaning.json")
    locked(DIR / "wide.json", {"digest": digest([rows, refs]), "ids": [r["id"] for r in rows]})
    for key in ("s0023", "tree"):
        j.version = key + "-wide"
        await check(j, key, load(DIR / f"{key}.json"), "wide", rows, refs)
    dev = {"wide": rows, "independent": cases("independent"), "dev": cases("dev")}
    locked(DIR / "development.json", {"hash": digest(dev)})
    while True:
        if state.get("passed"):
            raise Pause("Требуется независимая оценка людей")
        index = state["index"]
        retired = {h["method"] for h in state["history"] if h.get("retired")}
        pending = [m for m in EXTENSIONS if m not in retired]
        if index < len(METHODS):
            method = list(METHODS)[index]
        elif pending and not (DIR / f"mechanism-{index}.json").exists():
            method = pending[0]
        else:
            j.version = f"plan{index}"
            method = (await choose(j, state))["mechanism"]
        name = f"a{len(state['history']):04}"
        j.version = name
        spec = await proposal(j, state, name, method)
        wide = await trial(j, name, spec, "wide", rows)
        report = wide
        parent = state["leader"]
        full = len(wide["metrics"]) == 2
        improved = full and progress(wide, load(DIR / f"{parent}-wide.json"))
        split = "wide"
        if full and not report["reasons"]:
            for split in ("independent", "dev"):
                report = await trial(j, name, spec, split, dev[split])
                if report["reasons"]:
                    break
            else:
                locked(DIR / f"{name}-frozen.json", spec)
                split = "reserve" if not state["used"] else f"reserve{len(state['used'])+1}"
                hidden, _ = await sealed(
                    j, name, split, {**dev, **{u: load(ROOT / f"{u}.json") for u in state["used"]}}
                )
                report = await trial(j, name, spec, split, hidden, True)
                state["used"].append(split)
                state["passed"] = not report["reasons"]
        record = {
            "method": method,
            "name": name,
            "parent": parent,
            "accepted": improved,
            "full": full,
            "loss": real(wide) < min(real(wide, "D2"), real(load(DIR / "s0023-wide.json"))),
            "worst": real(wide),
            "split": split,
            "reasons": report["reasons"],
            "calls": j.count,
            "upper_micro_cny": j.spent,
        }
        for old in reversed(state["history"]):
            if old["method"] != method:
                break
            if load(DIR / (old["name"] + ".json"))["instruction"] == spec["instruction"]:
                record["duplicate"] = old["name"]
                break
        state["history"].append(record)
        if improved:
            state["leader"] = name
        if (
            record.get("duplicate")
            or retire(state["history"])
            or (
                method == "stack"
                and len({h["name"] for h in state["history"] if h["method"] == "stack"}) == 3
            )
        ):
            record["retired"] = True
            state["index"] += 1
        save(path, state)
        print(name, method, record["worst"], j.count, j.spent, flush=True)


if __name__ == "__main__":
    with (DIR / "calls.jsonl").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session = Session()
        try:
            asyncio.run(explore(session))
        except Pause as exc:
            save(
                DIR / "checkpoint.json",
                {"reason": str(exc), "calls": session.count, "upper_micro_cny": session.spent},
            )
            print(exc)
