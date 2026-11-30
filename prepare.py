"""Split the tickets once, then draw small training samples from that split."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from tickets_data import LABELS

SPLIT_SEED = 2026


def split_tickets(frame: pd.DataFrame, seed: int = SPLIT_SEED):
    """Stratified 60% / 20% / 20% split. The parts do not overlap."""
    train_frame, holdout = train_test_split(
        frame, test_size=0.4, random_state=seed, stratify=frame["label"]
    )
    val_frame, test_frame = train_test_split(
        holdout, test_size=0.5, random_state=seed, stratify=holdout["label"]
    )
    return train_frame.copy(), val_frame.copy(), test_frame.copy()


def sample_train(train_frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Draw n stratified rows from the training part only."""
    if n < len(LABELS):
        raise ValueError("n must be large enough to keep every label.")
    if n > len(train_frame):
        raise ValueError("n cannot be larger than the training part.")
    if n == len(train_frame):
        return train_frame.copy()
    sampled, _rest = train_test_split(
        train_frame, train_size=n, random_state=seed, stratify=train_frame["label"]
    )
    return sampled.copy()
