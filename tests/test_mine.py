"""Unit tests covering classification edge cases and weekly report rules."""
from copy import deepcopy

from reviews import SENTIMENTS, THEMES, classify, weekly_report
from reviews.rules import rule_theme


def review(day: str, text: str, theme: str = "price", sentiment: str = "negative") -> dict:
    return {"date": day, "text": text, "theme": theme, "sentiment": sentiment}


def test_classify_empty_and_order_preserved():
    assert classify([]) == []
    inputs = ["rider shouted at me", "loved the dosa 😋", "app crashed during payment"]
    out = classify(inputs)
    assert [x["theme"] for x in out] == ["rude_staff", "other", "app_issue"]
    assert all(x["theme"] in THEMES and x["sentiment"] in SENTIMENTS for x in out)


def test_hinglish_and_typos():
    texts = [
        "khana bilkul thanda tha",
        "bahut mehenga hai",
        "galat order aaya",
        "overpriccced momos",
    ]
    out = classify(texts)
    assert [x["theme"] for x in out] == ["cold_food", "price", "wrong_item", "price"]


def test_sarcasm_and_mixed_praise():
    out = classify([
        "great, only 90 minutes late 👏",
        "thanks for delivering my lunch at dinner time",
        "food was tasty but biryani was ice cold",
    ])
    assert out[0] == {"theme": "late_delivery", "sentiment": "negative"}
    assert out[1] == {"theme": "late_delivery", "sentiment": "negative"}
    assert out[2] == {"theme": "cold_food", "sentiment": "negative"}


def test_short_praise_and_neutral_are_other():
    out = classify(["superb", "it was ok"])
    assert out[0] == {"theme": "other", "sentiment": "positive"}
    assert out[1] == {"theme": "other", "sentiment": "neutral"}


def test_first_complaint_wins_in_rules():
    assert rule_theme("rider was rude and food was cold") == "rude_staff"


def test_week_includes_day_1_and_day_7_only():
    rows = [
        review("2026-10-04", "before week"),
        review("2026-10-05", "day 1"),
        review("2026-10-11", "day 7"),
        review("2026-10-12", "day 8"),
    ]
    report = weekly_report(rows, "2026-10-05")
    assert report == [{"theme": "price", "count": 2, "example": "day 1"}]


def test_tie_is_alphabetical_and_capped_at_three():
    rows = [review("2026-10-05", t, theme=t) for t in ("wrong_item", "price", "cold_food", "app_issue")]
    assert [x["theme"] for x in weekly_report(rows, "2026-10-05")] == ["app_issue", "cold_food", "price"]


def test_earliest_example_by_date_then_input_order():
    rows = [
        review("2026-10-07", "later day", theme="cold_food"),
        review("2026-10-06", "first on earliest day", theme="cold_food"),
        review("2026-10-06", "second on earliest day", theme="cold_food"),
    ]
    assert weekly_report(rows, "2026-10-05") == [
        {"theme": "cold_food", "count": 3, "example": "first on earliest day"}
    ]


def test_weekly_report_ignores_other_and_non_negative():
    rows = [
        review("2026-10-05", "stale food", theme="other", sentiment="negative"),
        review("2026-10-05", "nice app", theme="app_issue", sentiment="positive"),
        review("2026-10-05", "bit pricey", theme="price", sentiment="neutral"),
    ]
    assert weekly_report(rows, "2026-10-05") == []


def test_weekly_report_preserves_existing_labels_and_does_not_mutate():
    rows = [
        {"date": "2026-10-05", "text": "khana bilkul thanda tha"},  # unlabelled -> cold_food, negative
        {"date": "2026-10-06", "text": "custom", "theme": "rude_staff", "sentiment": "negative"},
    ]
    snapshot = deepcopy(rows)
    report = weekly_report(rows, "2026-10-05")
    assert rows == snapshot
    assert report == [
        {"theme": "cold_food", "count": 1, "example": "khana bilkul thanda tha"},
        {"theme": "rude_staff", "count": 1, "example": "custom"},
    ]


def test_empty_week():
    assert weekly_report([], "2026-10-05") == []
