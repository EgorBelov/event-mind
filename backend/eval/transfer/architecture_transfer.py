"""Проверка переноса на оставшиеся старые данные разработки до приёмки."""

import asyncio
import fcntl

from eval.transfer.architecture_loop import trial
from eval.transfer.iterate import save
from eval.transfer.live import ROOT, cases
from eval.transfer.optimizer import locked
from eval.transfer.search_io import Pause
from eval.transfer.semantic_io import DIR, Session
from eval.transfer.semantic_loop import check, load


async def compare(j: Session) -> None:
    choice = DIR / "diagnostic.json"
    if not choice.exists():
        records = load(DIR / "research.json")["history"]
        winner = max((r for r in records if r["full"]), key=lambda r: r["worst"])
        locked(
            choice,
            {"candidate": winner["name"], "criteria": "maximum worst public F1, diagnostic only"},
        )
    name = load(choice)["candidate"]
    rows = load(ROOT / "external.json") + cases("transfer") + cases("independent") + cases("dev")
    if len({r["id"] for r in rows}) != len(rows):
        raise Pause("Дублирование в разработке")
    j.version = "s0023-development"
    await check(
        j, "s0023", load(DIR / "s0023.json"), "development", rows, load(DIR / "meaning.json")
    )
    choices = [name]
    routing = [h for h in load(DIR / "research.json")["history"] if h["method"] == "dispatch"]
    if routing and routing[-1].get("retired"):
        best = max(routing, key=lambda h: (h["full"], h["worst"]))
        locked(DIR / "diagnostic-routing.json", {"candidate": best["name"], "paired": best["full"]})
        choices.append(best["name"])
    from eval.transfer.optimizer import guard
    from eval.transfer.teaching import METHOD

    eligible = []
    for h in load(DIR / "research.json")["history"]:
        if h["method"] in METHOD and h["full"]:
            result = load(DIR / (h["name"] + "-wide.json"))
            if not any(d["failed"] or guard(d["final"], d["D2"]) for d in result["details"]):
                eligible.append(h)
    teach = DIR / "diagnostic-learning.json"
    if eligible and not teach.exists():
        locked(teach, {"candidate": max(eligible, key=lambda h: h["worst"])["name"]})
    if teach.exists():
        choices.append(load(teach)["candidate"])
    for candidate in choices:
        j.version = candidate + "-development"
        await trial(j, candidate, load(DIR / f"{candidate}.json"), "development", rows)


if __name__ == "__main__":
    with (DIR / "calls.jsonl").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        session = Session()
        try:
            asyncio.run(compare(session))
        except Pause as exc:
            reason = str(exc)
        else:
            reason = "Завершено сравнение на всей разработке"
        save(
            DIR / "checkpoint.json",
            {"reason": reason, "calls": session.count, "upper_micro_cny": session.spent},
        )
