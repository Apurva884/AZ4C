"""Text feature pipeline and self-trained classifiers for theme and sentiment."""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

LABELS = ("theme", "sentiment")
_REPEAT_RE = re.compile(r"(.)\1{2,}")
_TOKEN_RE = r"(?u)\b\w+\b|[^\w\s]"


def normalize_text(text: str) -> str:
    """Lowercase and collapse 3+ repeated characters (e.g. 'sooo' -> 'soo') for typo robustness."""
    return _REPEAT_RE.sub(r"\1\1", text.strip().lower())


def build_features() -> FeatureUnion:
    """Combine word/emoji n-grams with subword character n-grams for typos and Hinglish."""
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=_TOKEN_RE)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    return FeatureUnion([("words", words), ("chars", chars)])


def build_theme_pipeline() -> Pipeline:
    """LinearSVC works strongly on imbalanced multi-class short review themes."""
    return Pipeline([("features", build_features()), ("clf", LinearSVC(C=0.5, random_state=42))])


def build_sentiment_pipeline() -> Pipeline:
    """ComplementNB handles skewed sentiment counts and gives calibrated-style probabilities."""
    return Pipeline([("features", build_features()), ("clf", ComplementNB(alpha=0.3))])


def _self_train_theme(model: Pipeline, texts: list[str], labels: np.ndarray, unlabelled: list[str]) -> Pipeline:
    """Re-fit the theme classifier adding unlabelled reviews with a clear decision-margin gap."""
    margins = model.decision_function(unlabelled)
    top_two = np.sort(margins, axis=1)[:, -2:]
    confident = (top_two[:, 1] > 0.3) & ((top_two[:, 1] - top_two[:, 0]) > 0.4)
    if not np.any(confident):
        return model
    pseudo_texts = [t for t, keep in zip(unlabelled, confident) if keep]
    pseudo_labels = model.classes_[margins[confident].argmax(axis=1)]
    return build_theme_pipeline().fit(texts + pseudo_texts, np.concatenate([labels, pseudo_labels]))


def _self_train_sentiment(model: Pipeline, texts: list[str], labels: np.ndarray, unlabelled: list[str]) -> Pipeline:
    """Re-fit the sentiment classifier adding unlabelled reviews with >= 0.70 probability."""
    probs = model.predict_proba(unlabelled)
    confident = probs.max(axis=1) >= 0.70
    if not np.any(confident):
        return model
    pseudo_texts = [t for t, keep in zip(unlabelled, confident) if keep]
    pseudo_labels = model.classes_[probs[confident].argmax(axis=1)]
    return build_sentiment_pipeline().fit(texts + pseudo_texts, np.concatenate([labels, pseudo_labels]))


def train(rows: list[dict], unlabelled_rows: list[dict] | None = None) -> dict[str, Pipeline]:
    """Train theme and sentiment models, optionally refining with high-confidence pseudo-labels."""
    texts = [normalize_text(r["text"]) for r in rows]
    y_theme = np.array([r["theme"] for r in rows])
    y_sent = np.array([r["sentiment"] for r in rows])

    theme_model = build_theme_pipeline().fit(texts, y_theme)
    sent_model = build_sentiment_pipeline().fit(texts, y_sent)

    if unlabelled_rows:
        unlab_texts = [normalize_text(r["text"]) for r in unlabelled_rows if r.get("text")]
        if unlab_texts:
            theme_model = _self_train_theme(theme_model, texts, y_theme, unlab_texts)
            sent_model = _self_train_sentiment(sent_model, texts, y_sent, unlab_texts)

    return {"theme": theme_model, "sentiment": sent_model}


def predict(models: dict[str, Pipeline], texts: list[str]) -> list[dict[str, str]]:
    """Predict theme and sentiment for each review text in the same order."""
    if not texts:
        return []
    cleaned = [normalize_text(t) for t in texts]
    columns = {label: models[label].predict(cleaned) for label in LABELS}
    return [{label: str(columns[label][i]) for label in LABELS} for i in range(len(texts))]
