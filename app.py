"""Web screen for the complaints tool:  python -m streamlit run app.py"""
from __future__ import annotations

from collections import Counter
from datetime import date, timedelta

import streamlit as st

from reviews import classify, load_reviews, weekly_report
from reviews.classifier import DATA, _in_week, _labelled

st.set_page_config(page_title="TiffinRocket Complaints", page_icon="🍱")
st.title("TiffinRocket Complaints Analyzer")

if not DATA.exists():
    st.error("No data yet. Run: python data/generate.py --me your.email@example.com")
    st.stop()

check_tab, report_tab = st.tabs(["Check a review", "Weekly report"])

with check_tab:
    examples = [
        "khana bilkul thanda tha",
        "great, only 90 minutes late 👏",
        "ordered momos, got fries and cold biryani",
        "payment deducted but order not placed",
        "loved the dosa 😋",
    ]
    sample = st.selectbox("Try a sample review (optional)", ["(type your own)", *examples])
    default_text = "" if sample == "(type your own)" else sample
    text = st.text_area("Customer review", value=default_text, placeholder="e.g. khana bilkul thanda tha")
    if st.button("Classify", type="primary") and text.strip():
        result = classify([text])[0]
        left, right = st.columns(2)
        left.metric("Theme", result["theme"])
        right.metric("Sentiment", result["sentiment"])

with report_tab:
    rows = load_reviews()
    first_day = date.fromisoformat(min(r["date"] for r in rows))
    last_day = date.fromisoformat(max(r["date"] for r in rows))

    weeks = []
    cur = first_day
    while cur <= last_day:
        weeks.append(cur)
        cur += timedelta(days=7)

    start = st.selectbox("Week starting", weeks, format_func=lambda d: f"{d} to {d + timedelta(days=6)}")
    problems = weekly_report(rows, start.isoformat())
    if not problems:
        st.info("No complaints in this week.")
    else:
        for place, item in enumerate(problems, 1):
            st.subheader(f"{place}. {item['theme']} ({item['count']} reviews)")
            st.caption(f"Earliest example: \"{item['example']}\"")

        week_rows = _labelled(_in_week(rows, start.isoformat()))
        neg_counts = Counter(
            r["theme"] for r in week_rows if r["sentiment"] == "negative" and r["theme"] != "other"
        )
        if neg_counts:
            st.divider()
            st.markdown("**All negative complaint themes this week**")
            st.bar_chart(dict(sorted(neg_counts.items(), key=lambda kv: -kv[1])))
