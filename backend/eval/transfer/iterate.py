"""Две ограниченные серии. Резерв здесь недоступен."""

import asyncio
import json
import random
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel

from eval.topics.accept import METRICS
from eval.topics.metrics import guardrails, topics
from eval.transfer.live import (
    _DIRECTIONS,
    DEEPSEEK,
    DISCIPLINE,
    ROOT,
    Row,
    SupportedEvent,
    cases,
    messages,
)
from eval.transfer.score import predict
from eventmind.application.ports.llm import LLMMessage
from eventmind.config import Settings
from eventmind.infrastructure.llm.providers import create_llm_chain

HOME = ROOT / "iterations"
SPLITS = ("transfer", "independent")
INTRO, rest = DISCIPLINE.split("Сначала оцени содержание")
SECTION, end = rest.split(_DIRECTIONS)
TAIL = _DIRECTIONS + end
TASK = (
    "Ты редактор системных инструкций. Предложи две разные короткие замены раздела от "
    "«Сначала оцени содержание» или его текущего аналога до списка кодов (список и "
    "остальное сохраняются). Напиши только новые русские инструкции, без преамбулы, "
    "без списка кодов. Заканчивай вводом к открытому списку кодов. Нужны разные "
    "способы смысловой проверки самостоятельности предмета. Никаких лимитов "
    "количества тем, конкретных терминов из примеров, словарей, специальных случаев "
    "или изменений схемы. Сохрани несколько самостоятельных результатов, неявные "
    "темы, отрицания и неизвестные дисциплины. Минимум 80% по точности, полноте, F1 и "
    "устойчивости в каждой группе, цель 90%. Не ухудшай другие поля. Типичные ошибки "
    "— площадка и предмет применения приняты за результат, смежные эффекты и методы "
    "одной работы дублируют тему, общий класс вытесняет конкретную дисциплину. Иногда "
    "отдельный навык пропадает. Оцени баланс по ошибкам текущего варианта. "
    "Обязательно полностью перепиши раздел своими словами, копирование запрещено. "
    "Первый вариант через мысленное удаление контекста, второй через проверку обещаний "
    "организатора. Максимум 150 слов в каждом. Верни две разные инструкции."
)


def sample(rows: list[Row]) -> list[Row]:
    rng = random.Random(145)
    return [
        r
        for s in SPLITS
        for flag in (True, False)
        for r in rng.sample([x for x in rows if bool(x["url"]) == flag and x in cases(s)], 9)
    ]


def unique(prompt: str, seen: set[str]) -> None:
    key = " ".join(prompt.split()).casefold()
    if key in seen:
        raise ValueError("Повтор инструкции")
    seen.add(key)


class Ideas(BaseModel):
    first: str
    second: str


def save(path: Path, data: Row) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def measure(rows: list[Row], runs: list[Row]) -> Row:
    answers = {a["id"].split("/")[0]: a["answer"] for a in runs}
    assert len(answers) == len(rows) == len(runs)
    values = {r["id"]: predict(r, answers[r["id"]], "prompt") for r in rows}
    pred = {k: a.get("topics", []) for k, a in values.items()}
    return {
        **{
            g: topics([r for r in rows if g == "all" or bool(r["url"]) == (g == "public")], pred)
            for g in ("all", "public", "synthetic")
        },
        "checks": guardrails(rows, values, runs),
    }


def rank(report: Row) -> tuple[float, ...]:
    c = report["checks"]
    return (
        min(report[g][m] or 0 for g in ("all", "public", "synthetic") for m in METRICS),
        report["all"]["f1"] or 0,
        -sum(c["tokens"]),
        -c["median"],
    )


def feedback(report: Row) -> str:
    a = report["all"]
    err = list(a["errors"].values())
    return json.dumps(
        {
            "tp": a["tp"],
            "fp": a["fp"],
            "fn": a["fn"],
            "extra_only": sum(not e["missing"] for e in err),
            "missing_only": sum(not e["extra"] for e in err),
            "false_events": len(report["checks"]["false_events"]),
            "groups": {g: [report[g][k] for k in METRICS] for g in ("public", "synthetic")},
        }
    )


async def main() -> None:
    settings = Settings()
    if (
        settings.llm_provider != "deepseek"
        or settings.llm_model != DEEPSEEK
        or not settings.deepseek_api_key.get_secret_value()
    ):
        raise ValueError("Нужен DeepSeek V4 Flash")
    chain = create_llm_chain(settings)
    HOME.mkdir(exist_ok=True)
    rows = [r for s in SPLITS for r in cases(s)]
    base = [
        a
        for s in SPLITS
        for a in json.loads((ROOT / "d2" / f"{s}.json").read_text())["attempts"]
        if a["id"].endswith("/trial/0")
    ]
    report = measure(rows, base)
    save(HOME / "D2.json", report)
    current = DISCIPLINE

    async def call(
        path: Path, meta: Row, key: str, msg: list[LLMMessage], schema: type[Any]
    ) -> None:
        if key in meta["runs"]:
            return
        start = perf_counter()
        answer = None
        status = "ok"
        with get_usage_metadata_callback() as cb:
            try:
                res = await chain.structured_output_result(msg, schema, temperature=0.0)
                if res.provider != settings.llm_identity:
                    raise ValueError()
                answer = res.value.model_dump()
            except Exception as exc:
                status = type(exc.__cause__ or exc).__name__
        meta["runs"][key] = {
            "id": key,
            "answer": answer,
            "status": status,
            "seconds": round(perf_counter() - start, 3),
            "tokens": [
                sum(
                    int(v["input_tokens"] if k == "input_tokens" else v["output_tokens"])
                    for v in cb.usage_metadata.values()
                )
                or None
                for k in ("input_tokens", "output_tokens")
            ],
        }
        save(path, meta)
        print(path.stem, key, status, flush=True)

    def state(path: Path, **kwargs: Any) -> Row:
        data: Row = dict(model=settings.llm_identity, **kwargs)
        old = json.loads(path.read_text()) if path.exists() else dict(**data, runs={})
        if any(old[k] != v for k, v in data.items()):
            raise ValueError("Протокол изменён")
        return dict(old)

    full = rows
    seen: set[str] = set()
    unique(DISCIPLINE, seen)
    for i in (1, 2):
        rows = sample(full) if i == 1 else full
        ids = [r["id"] for r in rows]
        save(
            HOME / f"control{i}.json",
            measure(rows, [a for a in base if a["id"].split("/")[0] in ids]),
        )
        path = HOME / f"editor{i}.json"
        request = TASK + "\n" + current + "\n" + feedback(report)
        if i == 2:
            request = (
                "Улучши контрольную инструкцию. Придумай две разные короткие вставки по 2-3 "
                "предложения сразу перед выбором области. Первая должна проверять независимость "
                "результатов через цель программы, вторая — через достаточность доказательств. "
                "Верни только вставки, исходный текст не повторяй. Никаких примеров, названий, "
                "ограничений числа тем. Нужен минимум 80% точности и полноты. Лишних тем после "
                "полной замены стало больше, появились ложные события. Не теряй скрытые цели. "
                "\nКонтроль\n"
                + DISCIPLINE
                + "\nОшибки контроля "
                + feedback(measure(full, base))
                + "\nЛучшая неудачная правка\n"
                + current
                + "\nОшибки "
                + feedback(report)
            )
        editor = state(path, instruction=request)
        await call(path, editor, "editor", [LLMMessage(role="user", content=request)], Ideas)
        ideas = editor["runs"]["editor"]["answer"]
        if not ideas:
            raise RuntimeError("Редактор недоступен")
        batch = []
        for name, section in ideas.items():
            path = HOME / f"{i}-{name}.json"
            prompt = (
                INTRO + section + "\n" + TAIL
                if i == 1
                else DISCIPLINE.replace("Выбери одну область", section + "\nВыбери одну область")
            )
            data = state(path, prompt=prompt, inputs=ids)
            unique(data["prompt"], seen)
            batch.append((path, data))
        for j in range(0, len(rows), 2):
            jobs = []
            for row in rows[j : j + 2]:
                for path, data in batch:
                    msg = messages(row, "trial", "D2")
                    jobs.append(
                        call(
                            path,
                            data,
                            row["id"],
                            [LLMMessage(role="system", content=data["prompt"]), msg[1]],
                            SupportedEvent,
                        )
                    )
            await asyncio.gather(*jobs)
            if any(sum(a["status"] != "ok" for a in d["runs"].values()) >= 2 for _, d in batch):
                raise RuntimeError("Серия ошибок")
        for path, data in batch:
            data["metrics"] = measure(rows, list(data["runs"].values()))
            save(path, data)
        best = max((d for _, d in batch), key=lambda d: rank(d["metrics"]))
        current, report = best["prompt"], best["metrics"]
        if (
            rank(report)[0] >= 0.8
            and not report["checks"]["false_events"]
            and not report["checks"]["failures"]
        ):
            break


if __name__ == "__main__":
    asyncio.run(main())
