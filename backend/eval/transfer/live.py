"""Q2R. Метки доступны только при локальной оценке. Один вызов на вариант."""

import argparse
import asyncio
import json
import random
from pathlib import Path
from time import perf_counter
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import Field

from eval.topics.live import CASES, CONTROL, REPEAT, digest
from eventmind.application.ingestion import normalizer as norm
from eventmind.application.ingestion.schemas import NormalizedEvent
from eventmind.application.ports.llm import LLMMessage
from eventmind.config import Settings
from eventmind.infrastructure.llm.providers import create_llm_chain

ROOT = Path(__file__).parent
Row = dict[str, Any]
GIGA = "GigaChat/GigaChat-4-708B-A41"
DEEPSEEK = "deepseek-v4-flash"
MODELS = {"gigachat": GIGA, "deepseek": DEEPSEEK}


class SupportedEvent(NormalizedEvent):
    """Поля анонса, для каждой темы нужен фрагмент первоисточника."""

    topic_evidence: list[str] = Field(
        default_factory=list,
        description=(
            "Для каждого элемента topics в том же порядке одна короткая непрерывная "
            "дословная цитата из заголовка или программы, без перевода и многоточий."
        ),
    )


# Общие направления уже есть в каталоге продукта. Список открыт.
TRIAL = CONTROL.replace(
    f"topics: {norm._PREFERRED_TOPICS}",
    f"topics: {norm._PREFERRED_TOPICS}, qa, databases, architecture, mobile, "
    "data_engineering, sre, cloud, mlops, web_development, nlp, computer_vision",
).replace(
    "topics — список slug'ов, минимум 1 для IT-событий.\n"
    'tech_stack — конкретные технологии (["Python","FastAPI","Docker"]).',
    """Для IT-события выдели самостоятельные предметы обучения.
Сначала установи цель программы: что именно участник научится делать или понимать?
topics — наиболее точное направление этой работы, обычно одно. Не добавляй смежные
или родительские категории. Если есть независимые части с разными целями, верни
тему каждой. Когда подходящей области в списке нет, дай свой краткий код.
Если изучается сам язык программирования, темой служит его название в нижнем
регистре. Если изучается применение инструмента для решения задачи, тема — задача.
Проверка: при замене инструмента останется тот же урок? Тогда это только средство.
Не путай предмет с объектом упражнения, профессией аудитории, фоном, предпосылкой,
отвергнутым вариантом или исключённым материалом. Учитывай смысл всей программы.
tech_stack — только конкретные явно названные технологии, которые изучают или
применяют. Сохрани их написание. Не достраивай обычное окружение по догадке.
topic_evidence — подтверждение каждой темы на языке источника. Приведи короткую
точную цитату о содержании. Если опоры нет, не добавляй тему. Для не-событий
и не-IT верни пустые topics и topic_evidence.""",
)
# D2 меняет только указание о выборе тем. Форму ответа, остальную задачу и
# извлечение технологий оставляем как в C. Нет соответствий между словами и кодами.
_SECTION = "Для IT-события выдели самостоятельные предметы обучения."
_DIRECTIONS = TRIAL.split("topics: ", 1)[1].splitlines()[0]
DISCIPLINE = TRIAL.replace(f"topics: {_DIRECTIONS}", "").replace(
    TRIAL[TRIAL.index(_SECTION) : TRIAL.index("tech_stack —")],
    """Сначала оцени содержание программы без оглядки на рубрики каталога.
Чему конкретно учат, какой технический навык или принцип объясняют? Если есть
только общественный, экономический или организационный разговор о технологиях,
но нет технического содержания и не учат создавать ИТ-продукт, оставь topics пустым.
Для каждого самостоятельного результата обучения мысленно подбери дисциплину
университетского курса. Определи её по действиям слушателя, даже когда название
дисциплины прямо не написано. Фон, аудитория, объект работы, платформа, метод,
примеры и смежные эффекты сами по себе не являются результатами обучения.
Выбери одну область, которая лучше всего объясняет программу целиком. Вторая
допустима только если для неё обещано отдельное обучение и можно привести
другой фрагмент о нём. Несколько шагов одной работы остаются одной темой.
Если весь курс посвящён самому языку программирования или сообществу языка,
его название в нижнем регистре и есть тема. Язык примеров темой не является.
Не добавляй того, что автор исключил или лишь сравнил с предметом встречи.
Теперь укажи для выбранного предмета краткий общепринятый английский код
области в snake_case. Если подходящей рубрики нет, создай её. Ближайшая из
перечисленных не годится, если она меняет предмет. Возможные коды без приоритета:
"""
    + _DIRECTIONS
    + ".\n",
)
OUTCOME = DISCIPLINE.replace(
    DISCIPLINE[DISCIPLINE.index("Сначала оцени содержание") : DISCIPLINE.index("tech_stack —")],
    """Какая одна техническая задача объединяет программу?
Если ИТ только фон для нетехнического разговора, верни topics=[].
Иначе назови в topics учебную дисциплину, к которой относится сама задача.
Опирайся на обещанный результат для участника. Убери из рассмотрения место
работы, аудиторию, платформу, средство, объект упражнения и отвергнутые варианты.
Если изучают сам язык программирования или это встреча его сообщества без более
узкой программы, укажи название языка в нижнем регистре.
Только при явном разделении на самостоятельные занятия с разными целями
дай по одной теме на занятие. Для каждой приведи отдельную цитату о цели.
Код — краткое английское название области в snake_case. Не подгоняй ответ
под список, дополни его, если нужной дисциплины нет:
"""
    + _DIRECTIONS
    + ".\n",
)
PROMPTS = {"base": CONTROL, "trial": TRIAL}
SCHEMAS: dict[str, type[NormalizedEvent]] = {"base": NormalizedEvent, "trial": SupportedEvent}


def cases(split: str) -> list[Row]:
    if split == "dev":
        return list(json.loads(CASES.read_text())["dev"])
    if split == "independent":
        return list(json.loads((ROOT / "independent.json").read_text()))
    if split != "transfer":
        raise ValueError(split)
    return list(json.loads((ROOT / "cases.json").read_text()))


def schedule(split: str, model: str = GIGA) -> list[str]:
    keys = [r["id"] for r in cases(split)]
    random.Random(145).shuffle(keys)
    return [
        f"{key}/{arm}/{repeat}"
        for repeat in range(2)
        for i, key in enumerate(keys)
        if split != "dev" or not repeat or key in REPEAT
        for arm in (
            ["trial"]
            if split == "dev" and model == GIGA
            else list(PROMPTS)[:: (-1) ** (i + repeat)]
        )
    ]


def prompts(revision: str) -> dict[str, str]:
    if revision == "C":
        return PROMPTS
    if revision == "D3":
        return {"base": CONTROL, "trial": OUTCOME}
    if revision == "D2":
        return {"base": CONTROL, "trial": DISCIPLINE}
    raise ValueError(revision)


def messages(row: Row, arm: str, revision: str = "C") -> list[LLMMessage]:
    return [
        LLMMessage(role="system", content=prompts(revision)[arm]),
        LLMMessage(
            role="user",
            content=norm._USER_PROMPT.format(
                title=norm._untrusted(row["title"], 500),
                description=norm._untrusted(row["text"], norm._RAW_MAX_LEN),
                source_url=norm._untrusted(row["url"], 1024),
            ),
        ),
    ]


def metadata(split: str, model: str = GIGA, revision: str = "C") -> Row:
    if revision != "C" and model != DEEPSEEK or split == "independent" and revision == "C":
        raise ValueError("Эта комбинация не была запланирована")
    return {
        **({"revision": revision} if revision != "C" else {}),
        "split": split,
        "temperature": 0.0,
        "data": digest(json.dumps(cases(split), sort_keys=True)),
        "order": digest(json.dumps(schedule(split, model))),
        "user": digest(norm._USER_PROMPT),
        "arms": {
            arm: [digest(p), digest(json.dumps(SCHEMAS[arm].model_json_schema()))]
            for arm, p in prompts(revision).items()
        },
    }


def retry_after(exc: BaseException) -> int:
    """Сохраняем только число секунд, без заголовков и текста ошибки провайдера."""
    response = getattr(exc, "response", None)
    value = str(getattr(response, "headers", {}).get("retry-after", ""))
    return int(value) if value.isascii() and value.isdigit() and len(value) <= 9 else 0


async def run(
    split: str, dest: Path, spacing: float = 0, *, provider: str = "gigachat", revision: str = "C"
) -> None:
    settings = Settings()
    if settings.llm_provider != provider or settings.llm_model != MODELS[provider]:
        raise ValueError("Провайдер или модель не совпадают с протоколом")
    key_value = settings.deepseek_api_key if provider == "deepseek" else settings.gigachat_api_key
    if not key_value.get_secret_value().strip():
        raise ValueError("Нет ключа выбранного провайдера")
    chain = create_llm_chain(settings)
    model = settings.llm_model
    meta = dict(metadata(split, model, revision), model=model)
    data: Row = {"meta": meta, "attempts": []}
    if dest.exists():
        data = json.loads(dest.read_text())
        if data["meta"] != meta:
            raise ValueError("Условия изменились")
    elif revision != "C" and split != "independent":
        # Только сохранённый контроль той же модели с неизменными входами и v5.
        old = json.loads((ROOT / "deepseek" / f"{split}.json").read_text())
        if old["meta"] != dict(metadata(split, model), model=model):
            raise ValueError("Изменился исходный опыт")
        data["attempts"] = [a for a in old["attempts"] if "/base/" in a["id"]]
    index = {r["id"]: r for r in cases(split)}
    next_start = perf_counter()

    async def request(uid: str) -> None:
        nonlocal next_start
        key, arm, _ = uid.split("/")
        prior = [a for a in data["attempts"] if a["id"] == uid]
        if prior and prior[-1]["status"] == "ok":
            return
        for retry in range(len(prior), 2):
            slot = max(next_start, perf_counter())
            next_start = slot + spacing
            await asyncio.sleep(max(0, slot - perf_counter()))
            start = perf_counter()
            delay = 0
            status = "ok"
            answer = None
            with get_usage_metadata_callback() as cb:
                try:
                    value = await chain.structured_output_result(
                        messages(index[key], arm, revision), SCHEMAS[arm], temperature=0.0
                    )
                    if value.provider != settings.llm_identity:
                        raise ValueError("Ответ другого провайдера")
                    answer = value.value.model_dump()
                except Exception as exc:
                    cause = exc.__cause__ or exc
                    status = type(cause).__name__
                    delay = retry_after(cause)
            tokens = [
                sum(m["input_tokens"] for m in cb.usage_metadata.values()) or None,
                sum(m["output_tokens"] for m in cb.usage_metadata.values()) or None,
            ]
            elapsed = round(perf_counter() - start, 3)
            data["attempts"].append(
                {
                    "id": uid,
                    "status": status,
                    "seconds": elapsed,
                    "tokens": tokens,
                    "answer": answer,
                    **({"provider": settings.llm_identity} if provider == "deepseek" else {}),
                    **({"retry_after_seconds": delay} if delay else {}),
                }
            )
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
            tmp.replace(dest)
            print(uid, status, elapsed, flush=True)
            if status == "ok":
                break
            if status in {"AuthenticationError", "PermissionDeniedError", "LLMUnavailable"}:
                raise RuntimeError("Нет доступа к модели")
            if status == "RateLimitError":
                print("Пауза по частоте, секунд", max(65, delay), flush=True)
                await asyncio.sleep(max(65, delay))
            elif not retry:
                await asyncio.sleep(max(3, delay))

    # Пары одного прохода. Следующий пакет начинает работу после сохранения предыдущего.
    width = 4 if provider == "deepseek" else 1
    plan = schedule(split, model)
    for i in range(0, len(plan), width):
        async with asyncio.TaskGroup() as group:
            for uid in plan[i : i + width]:
                group.create_task(request(uid))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["dev", "transfer", "independent"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--spacing", type=float, default=0, help="Секунд между началами попыток")
    parser.add_argument("--provider", choices=MODELS, default="gigachat")
    parser.add_argument("--revision", choices=["C", "D2", "D3"], default="C")
    args = parser.parse_args()
    asyncio.run(
        run(args.split, args.output, args.spacing, provider=args.provider, revision=args.revision)
    )
