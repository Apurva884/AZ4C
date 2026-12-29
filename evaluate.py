"""Compare approaches fairly on held-out unseen reviews and 5-fold CV:  python evaluate.py"""
from __future__ import annotations

import time
from typing import Callable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from reviews import load_reviews
from reviews.model import build_features, normalize_text, predict, train
from reviews.rules import classify_with_rules


def _make_baseline_clf(clf_factory: Callable[[], object]) -> Pipeline:
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    return Pipeline([("features", FeatureUnion([("words", words), ("chars", chars)])), ("clf", clf_factory())])


def _train_baseline(rows: list[dict], clf_factory: Callable[[], object]) -> dict:
    texts = [normalize_text(r["text"]) for r in rows]
    return {
        label: _make_baseline_clf(clf_factory).fit(texts, [r[label] for r in rows])
        for label in ("theme", "sentiment")
    }


def _score(method: Callable[[list[str]], list[dict]], rows: list[dict]) -> tuple[float, float, float]:
    start = time.perf_counter()
    got = method([r["text"] for r in rows])
    per_1000 = (time.perf_counter() - start) * 1000 / len(rows)
    theme_acc = sum(g["theme"] == r["theme"] for g, r in zip(got, rows)) / len(rows)
    sent_acc = sum(g["sentiment"] == r["sentiment"] for g, r in zip(got, rows)) / len(rows)
    return theme_acc, sent_acc, per_1000


def _cv_scores(rows: list[dict], trainer: Callable[[list[dict]], Callable[[list[str]], list[dict]]]) -> tuple[float, float]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    labels = [r["theme"] for r in rows]
    theme_accs, sent_accs = [], []
    for tr_idx, va_idx in skf.split(rows, labels):
        tr_rows = [rows[i] for i in tr_idx]
        va_rows = [rows[i] for i in va_idx]
        method = trainer(tr_rows)
        t_acc, s_acc, _ = _score(method, va_rows)
        theme_accs.append(t_acc)
        sent_accs.append(s_acc)
    return sum(theme_accs) / len(theme_accs), sum(sent_accs) / len(sent_accs)


def main() -> None:
    all_rows = load_reviews()
    labelled = [r for r in all_rows if r["theme"] and r["sentiment"]]
    unlabelled = [r for r in all_rows if not (r["theme"] and r["sentiment"])]

    train_rows, test_rows = train_test_split(labelled, test_size=150, random_state=1, stratify=[r["theme"] for r in labelled])
    seen = {r["text"].strip().lower() for r in train_rows}
    unseen = [r for r in test_rows if r["text"].strip().lower() not in seen]

    print(f"Dataset: {len(all_rows)} total | {len(labelled)} labelled | {len(unlabelled)} unlabelled")
    print(f"Split  : {len(train_rows)} train | {len(test_rows)} test ({len(unseen)} unseen texts)\n")

    approaches: list[tuple[str, Callable[[list[dict]], Callable[[list[str]], list[dict]]]]] = [
        ("rules", lambda _: classify_with_rules),
        ("mnb", lambda tr: (lambda m: (lambda t: predict(m, t)))(_train_baseline(tr, lambda: MultinomialNB(alpha=0.25)))),
        ("logreg", lambda tr: (lambda m: (lambda t: predict(m, t)))(_train_baseline(tr, lambda: LogisticRegression(C=5, max_iter=2000)))),
        ("svc+cnb", lambda tr: (lambda m: (lambda t: predict(m, t)))(train(tr))),
        ("self-train", lambda tr: (lambda m: (lambda t: predict(m, t)))(train(tr, unlabelled))),
    ]

    print(f"{'Approach':11} | {'Unseen Theme':12} | {'Unseen Sent':11} | {'5-Fold Theme':12} | {'5-Fold Sent':11} | {'s / 1,000':9}")
    print("-" * 79)

    final_predict = None
    for name, trainer in approaches:
        predictor = trainer(train_rows)
        u_theme, u_sent, per_1000 = _score(predictor, unseen)
        cv_theme, cv_sent = _cv_scores(labelled, trainer)
        print(f"{name:11} | {u_theme:12.3f} | {u_sent:11.3f} | {cv_theme:12.3f} | {cv_sent:11.3f} | {per_1000:9.3f}")
        if name == "self-train":
            final_predict = predictor

    if final_predict is not None:
        print("\nSample errors of chosen model (self-train) on unseen test reviews:")
        preds = final_predict([r["text"] for r in unseen])
        shown = 0
        for row, pred in zip(unseen, preds):
            if row["theme"] != pred["theme"] or row["sentiment"] != pred["sentiment"]:
                print(
                    f"  {row['text']!r} | label=({row['theme']}, {row['sentiment']}) "
                    f"got=({pred['theme']}, {pred['sentiment']})"
                )
                shown += 1
                if shown >= 10:
                    break


if __name__ == "__main__":
    main()
