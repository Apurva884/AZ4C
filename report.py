"""Print the weekly report for every week in the data:  python report.py"""
from __future__ import annotations

from datetime import date, timedelta

from reviews import load_reviews, weekly_report


def main() -> None:
    rows = load_reviews()
    labelled = sum(1 for r in rows if r["theme"] and r["sentiment"])
    print(f"TiffinRocket Weekly Report ({len(rows)} reviews, {labelled} pre-labelled)\n")

    week = date.fromisoformat(min(r["date"] for r in rows))
    last = date.fromisoformat(max(r["date"] for r in rows))
    while week <= last:
        print(f"Week starting {week} to {week + timedelta(days=6)}")
        top = weekly_report(rows, week.isoformat())
        if not top:
            print("  No negative complaints recorded.")
        for place, item in enumerate(top, 1):
            print(f"  {place}. {item['theme']} ({item['count']} reviews) — e.g. \"{item['example']}\"")
        print()
        week += timedelta(days=7)


if __name__ == "__main__":
    main()
