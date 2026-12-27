"""Проверки стенда на малых искусственных данных, без ключей и загрузки моделей."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from eval.real import extract
from eval.real.data import CorpusEvent, ExtractedPersona, Persona
from eval.real.highload import TRACKS, TRACKS_2025, Study, sample
from eval.real.intent import METHODS, summarize_pairs
from eval.real.pilot import rank, summarize


def _html() -> str:
    return "".join(f"""
        <section class="thesis__block">
        <h2 class="thesis__block-title">{track} (2)</h2>
        <div class="thesis__item">
          <a class="thesis__item-title-link" href="/moscow/2024/abstracts/{i}">Доклад {i}</a>
          <div class="thesis__authors">Не включать</div>
          <div class="thesis__text"><p>Только программа</p></div>
          <div class="thesis__item-status--adopted"></div>
        </div>
        <div class="thesis__item">
          <a class="thesis__item-title-link" href="/moscow/2024/abstracts/{i+20}">Запасной</a>
          <div class="thesis__text">Нет подтверждения</div>
        </div>
        </section>""" for i, track in enumerate(TRACKS, 1))


def test_track_is_only_a_label() -> None:
    data = sample(_html(), size=1)
    assert data == sample(_html(), size=1)
    assert len(data.personas) == 2 * len(TRACKS)
    assert len(data.events) == len(TRACKS)
    assert data.targets["2-direct"] == data.targets["2-task"] == {2}
    assert all(e.description == "Только программа" and not e.topics for e in data.events)
    with pytest.raises(ValueError, match="Недостаточно"):
        sample(_html(), size=2)


def test_paired_contrasts_and_recall() -> None:
    targets = {"1-direct": set(range(5)), "1-task": set(range(5)),
               "2-direct": set(range(5, 10)), "2-task": set(range(5, 10))}
    good = {key: sorted(v) for key, v in targets.items()}
    bad = {key: sorted(set(range(10)) - v) for key, v in targets.items()}
    results = summarize(targets, {"description": good, "bm25": bad})
    assert results["metrics"]["description"]["ndcg5"] == 1
    assert results["metrics"]["description"]["precision5"] == 1
    assert results["metrics"]["bm25"]["hit1"] == 0
    assert results["contrasts"]["description-bm25"] == {
        "delta": 1.0, "interval": [1.0, 1.0], "wins": 2, "losses": 0,
    }


@pytest.mark.parametrize("top", [[0, 0, 2, 3, 4], [0, 1, 2], [0, 1, 2, 3, 111]])
def test_broken_rankings_must_not_look_competitive(top: list[int]) -> None:
    targets = {key: set(range(5)) for key in ["1-direct", "1-task"]}
    with pytest.raises(ValueError):
        summarize(targets, {"hybrid": dict.fromkeys(targets, top)})


def test_raw_and_extracted_query_are_distinct() -> None:
    events = [CorpusEvent(i, "Одинаково", "Доклад") for i in range(5)]
    a, b = [1.0, 0.0] + [0.0] * 382, [0.0, 1.0] + [0.0] * 382
    docs = {e.id: (b if e.id else a) for e in events}
    data = ([Persona("p", "Цель")], {"p": ExtractedPersona("p")})
    methods = rank(events, *data, docs, docs, {"p": a}, {"p": b})
    assert methods["description"]["p"][0] == 0
    assert methods["profile"]["p"][0] == 1
    assert all(set(v["p"]) == set(range(5)) for v in methods.values())
    with pytest.raises(ValueError, match="векторы"):
        rank(events, *data, {}, docs, {"p": a}, {"p": b})


async def test_resume_only_missing_and_reject_changed_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eventmind.application.ingestion.schemas import NormalizedEvent
    from eventmind.application.recommender.profile_extractor import ExtractedProfile

    monkeypatch.setenv("LLM_PROVIDER", "gigachat")
    monkeypatch.setenv("GIGACHAT_API_KEY", "fake-only")
    chain = AsyncMock()
    chain.structured_output_result.return_value = SimpleNamespace(
        provider="fixture", value=NormalizedEvent(topics=["backend"], city="moscow")
    )
    monkeypatch.setattr(extract, "create_llm_chain", lambda _: chain)
    profile = AsyncMock(side_effect=[ValueError("test"), ExtractedProfile()])
    monkeypatch.setattr(extract.ProfileExtractor, "extract", profile)
    data = Study([CorpusEvent(1, "Название", "Описание")], [Persona("p", "Запрос")], {})
    path = tmp_path / "entries.json"
    with pytest.raises(RuntimeError):
        await extract.extract(data, path)
    await extract.extract(data, path)
    chain.structured_output_result.assert_awaited_once()
    assert profile.await_count == 2
    assert "fake-only" not in path.read_text()
    assert json.loads(path.read_text())["attempts"][-1] == ["profiles", "p", "ok"]
    data.events[0].description += " изменено"
    with pytest.raises(ValueError, match="изменились"):
        await extract.extract(data, path)


def test_review_does_not_disclose_answers_or_erase_existing_work(tmp_path: Path) -> None:
    import csv

    from eval.real.highload import review_sheet

    path = tmp_path / "blind.csv"
    data = sample(_html(), size=1)
    data.events[0].title = "=1+2"
    review_sheet(data, path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))[1:]
    assert len(rows) == len(data.events) * len(data.personas)
    assert all(len(row) == 5 and row[-2:] == ["", ""] for row in rows)
    assert any(row[1] == "'=1+2" for row in rows)
    with pytest.raises(FileExistsError):
        review_sheet(data, path)


async def test_failed_structure_keeps_event_and_allows_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from eventmind.application.recommender.profile_extractor import ExtractedProfile

    monkeypatch.setenv("LLM_PROVIDER", "gigachat")
    monkeypatch.setenv("GIGACHAT_API_KEY", "fixture")
    chain = AsyncMock()
    monkeypatch.setattr(extract, "create_llm_chain", lambda _: chain)
    profile = AsyncMock(return_value=ExtractedProfile())
    monkeypatch.setattr(extract.ProfileExtractor, "extract", profile)
    data = Study([CorpusEvent(1, "Название", "Описание")], [Persona("p", "Запрос")], {})
    path = tmp_path / "entries.json"
    path.write_text(json.dumps({
        "meta": {"signature": extract.signature(data), "model": extract.Settings().gigachat_model},
        "events": {}, "profiles": {},
        "attempts": [["events", "1", "KeyError"], ["events", "1", "ValueError"]],
    }))
    await extract.extract(data, path)
    chain.structured_output_result.assert_not_awaited()
    profile.assert_awaited_once_with("Запрос", known_topics=[])
    assert json.loads(path.read_text())["events"] == {"1": {}}


@pytest.mark.parametrize("year", [2024, 2025])
def test_published_pilot_replays_without_models_or_network(year: int) -> None:
    root = Path(__file__).resolve().parents[2] / "eval/data"
    report = json.loads((root / f"highload{year}.json").read_text(encoding="utf-8"))
    features = json.loads((root / f"highload{year}_features.json").read_text(encoding="utf-8"))
    assert report["meta"] == features["meta"]
    assert len(report["fingerprints"]) == 40
    assert len(report["rankings"]) == 14
    assert len(report["targets"]) == 16
    assert report["fingerprints"].keys() == features["events"].keys()
    assert report["targets"].keys() == features["profiles"].keys()
    targets = {k: set(v) for k, v in report["targets"].items()}
    assert set().union(*targets.values()) == {int(key) for key in report["fingerprints"]}
    actual = summarize(targets, report["rankings"])
    assert actual["metrics"] == report["metrics"]
    assert actual["contrasts"] == report["contrasts"]
    if year == 2025:
        assert summarize_pairs(targets, report["pairs"]) == report["intent"]
        other = json.loads((root / "highload2024.json").read_text(encoding="utf-8"))
        assert set(other["fingerprints"].values()).isdisjoint(report["fingerprints"].values())


def test_year_and_removal_of_contact_links() -> None:
    html = _html().replace("2024", "2025").replace(
        "Только программа", "Только программа https://example.org/invite"
    )
    for old, new in zip(TRACKS, TRACKS_2025, strict=True):
        html = html.replace(f">{old} (2)", f">{new} (2)")
    study = sample(html, size=1, year=2025)
    assert all(e.description == "Только программа" for e in study.events)
    assert all("/2025/" in e.source_url for e in study.events)
    assert "2025" in extract.context(study)


def test_reference_is_the_current_task_even_when_profile_differs() -> None:
    targets = {"1-task": set(range(5)), "2-task": set(range(5, 10))}
    profiles = {
        f"{a}-task/{b}-direct": sorted(targets[f"{b}-task"])
        for a in (1, 2) for b in (1, 2)
    }
    rankings = {name: dict(profiles) for name in METHODS}
    rankings["separate"]["1-task/2-direct"] = list(range(5))
    rankings["separate"]["2-task/1-direct"] = []
    summary = summarize_pairs(targets, rankings)
    assert summary["same"]["metrics"]["profile"]["ndcg5"] == 1
    diff = summary["different"]
    assert diff["metrics"]["profile"]["ndcg5"] == 0
    assert diff["metrics"]["separate"]["empty"] == 1
    assert diff["separate_minus"]["query"]["delta"] == 0.5
    del rankings["joined"]["1-task/2-direct"]
    with pytest.raises(ValueError, match="неполна"):
        summarize_pairs(targets, rankings)
