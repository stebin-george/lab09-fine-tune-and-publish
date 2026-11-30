"""Two cheap baselines, both fitted only on the rows they are given."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from tickets_data import LABELS


def majority_label(labels: pd.Series) -> str:
    """Most common label. Ties use the fixed label order."""
    counts = labels.value_counts()
    best = int(counts.max())
    for label in LABELS:
        if int(counts.get(label, 0)) == best:
            return label
    return str(counts.idxmax())


class MajorityModel:
    """Predict the most common training label for every message."""

    def __init__(self, label: str) -> None:
        self.label = label

    def predict(self, texts) -> np.ndarray:
        return np.array([self.label] * len(list(texts)))


def fit_majority(train_frame: pd.DataFrame) -> MajorityModel:
    return MajorityModel(majority_label(train_frame["label"]))


class TfidfModel:
    """TF-IDF words plus logistic regression."""

    def __init__(self, pipeline: Pipeline) -> None:
        self.pipeline = pipeline

    def predict(self, texts) -> np.ndarray:
        return np.asarray(self.pipeline.predict(list(texts)))


def fit_tfidf(train_frame: pd.DataFrame, seed: int) -> TfidfModel:
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            (
                "clf",
                LogisticRegression(max_iter=1000, random_state=seed),
            ),
        ]
    )
    pipeline.fit(train_frame["text"].tolist(), train_frame["label"].tolist())
    return TfidfModel(pipeline)
