from eval.audit.controls import calendar, editions
from eval.audit.scenarios import duplicates


def test_source_year_and_numbered_editions() -> None:
    assert all(calendar()) and all(editions())
    assert duplicates()["pred"] == duplicates()["gold"]
