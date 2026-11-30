"""Split sizes, sample limits, and the two baselines."""

import pandas as pd
import pytest

from baselines import fit_majority, fit_tfidf
from evaluate import classification_scores
from prepare import sample_train, split_tickets
from tickets_data import LABELS, make_tickets


@pytest.fixture(scope="module")
def tickets():
    return make_tickets()


@pytest.mark.parametrize("seed", [2026, 2027, 2028])
def test_split_sizes_and_no_overlap(tickets, seed):
    train_frame, val_frame, test_frame = split_tickets(tickets, seed=seed)
    assert len(train_frame) == 720
    assert len(val_frame) == 240
    assert len(test_frame) == 240
    train_ids = set(train_frame["ticket_id"])
    val_ids = set(val_frame["ticket_id"])
    test_ids = set(test_frame["ticket_id"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert train_ids | val_ids | test_ids == set(tickets["ticket_id"])
    for part in (train_frame, val_frame, test_frame):
        assert set(part["label"]) == set(LABELS)


def test_sample_stays_inside_training(tickets):
    train_frame, _val_frame, _test_frame = split_tickets(tickets, seed=2026)
    sampled = sample_train(train_frame, n=80, seed=4)
    assert len(sampled) == 80
    assert set(sampled["label"]) == set(LABELS)
    assert set(sampled["ticket_id"]).issubset(set(train_frame["ticket_id"]))


def test_tfidf_beats_majority(tickets):
    train_frame, val_frame, _test_frame = split_tickets(tickets, seed=2026)
    majority = classification_scores(
        val_frame["label"], fit_majority(train_frame).predict(val_frame["text"])
    )
    tfidf = classification_scores(
        val_frame["label"], fit_tfidf(train_frame, seed=2026).predict(val_frame["text"])
    )
    assert tfidf["accuracy"] > majority["accuracy"]


def test_own_messages_cover_every_queue():
    frame = pd.read_csv("data/own_messages.csv")
    assert list(frame.columns) == ["text", "label"]
    assert len(frame) == 40
    assert frame.groupby("label").size().tolist() == [10, 10, 10, 10]
