"""Feature extractors, model builder and metrics (human = minority / positive class)."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

from aidetect import HUMAN

FEATURES = ("bow", "tfidf")
SAMPLERS = (None, "under", "over", "smote")


def make_vectorizer(kind: str):
    common = dict(ngram_range=(1, 2), min_df=3, max_features=50_000)
    if kind == "bow":
        return CountVectorizer(binary=True, **common)
    if kind == "tfidf":
        return TfidfVectorizer(sublinear_tf=True, **common)
    raise ValueError(kind)


def make_sampler(kind: str | None, seed: int = 42):
    if kind is None:
        return None
    from imblearn.over_sampling import SMOTE, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler

    return {
        "under": RandomUnderSampler(random_state=seed),
        "over": RandomOverSampler(random_state=seed),
        "smote": SMOTE(random_state=seed, k_neighbors=5),
    }[kind]


def build_model(features: str = "tfidf", weighted: bool = False, sampler: str | None = None):
    """Vectoriser -> optional resampler (training data only) -> logistic regression."""
    from imblearn.pipeline import Pipeline

    steps = [("vec", make_vectorizer(features))]
    if sampler:
        steps.append(("sample", make_sampler(sampler)))
    steps.append(
        ("lr", LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced" if weighted else None))
    )
    return Pipeline(steps)


def human_scores(model, texts) -> np.ndarray:
    """Probability that each text is human-written."""
    col = list(model.classes_).index(HUMAN)
    return model.predict_proba(texts)[:, col]


def evaluate(model, texts, labels) -> dict:
    labels = np.asarray(labels)
    pred = model.predict(texts)
    return {
        "human_f1": f1_score(labels, pred, pos_label=HUMAN),
        "macro_f1": f1_score(labels, pred, average="macro"),
        "human_pr_auc": average_precision_score(labels == HUMAN, human_scores(model, texts)),
    }
