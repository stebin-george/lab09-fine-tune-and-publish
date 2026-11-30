"""Scores, the confusion matrix, and the learning curve."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

from tickets_data import LABELS

METHODS = ["majority", "tfidf", "head", "full"]


def classification_scores(actual, predicted) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(
            f1_score(actual, predicted, average="macro", labels=LABELS, zero_division=0)
        ),
    }


def save_confusion(actual, predicted, path: Path, title: str) -> None:
    figure, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        actual,
        predicted,
        labels=LABELS,
        ax=axis,
        colorbar=False,
    )
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def save_learning_curve(results: pd.DataFrame, path: Path) -> None:
    """Mean validation accuracy, with the min-max range across seeds."""
    figure, axis = plt.subplots(figsize=(7, 4.5))
    for method in METHODS:
        part = results[results["method"] == method]
        grouped = part.groupby("n")["val_accuracy"]
        mean = grouped.mean()
        low = grouped.min()
        high = grouped.max()
        axis.plot(mean.index, mean.values, marker="o", label=method)
        axis.fill_between(mean.index, low.values, high.values, alpha=0.15)
    axis.set_xlabel("Training examples")
    axis.set_ylabel("Validation accuracy")
    axis.set_ylim(0, 1)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def summarize_validation(results: pd.DataFrame, n: int) -> dict:
    """Mean and min-max range of validation accuracy at one training size."""
    summary = {}
    part = results[results["n"] == n]
    for method in METHODS:
        scores = part.loc[part["method"] == method, "val_accuracy"].to_numpy()
        summary[method] = {
            "mean": float(np.mean(scores)),
            "min": float(np.min(scores)),
            "max": float(np.max(scores)),
        }
    return summary
