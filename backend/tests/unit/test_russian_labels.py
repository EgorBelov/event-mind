from eventmind.domain.events.entities import Event
from eventmind.domain.events.labels import public_text
from eventmind.interfaces.api.schemas import EventDetailResponse
from eventmind.interfaces.bot.formatting import render_event_card


def test_both_clients_receive_readable_labels_and_keep_codes_for_writes() -> None:
    event = Event(
        id=1, title="Python", description="Начало {{start_at}}", format="offline",
        event_type="workshop", source="fixture", level="junior", city="nizhny_novgorod",
        topics=["ai_ml", "backend", "python", "unknown"], date="",
    )
    data = EventDetailResponse.from_entity(event).model_dump()
    assert data["format"] == "offline"
    card = render_event_card(data)
    for name in ("Нижний Новгород", "Очно", "Практикум", "Для начинающих",
                 "Искусственный интеллект", "Серверная разработка", "Python"):
        assert name in card
    for term in ("offline", "unknown", "junior", "_", "{{"):
        assert term not in card


def test_internal_scores_do_not_replace_source_facts() -> None:
    assert not public_text("event_id=1, score: 0.9")
    original = "Практикум по Python 3.12. Начало в 18:30, участие стоит 500 рублей."
    assert public_text(original) == original
