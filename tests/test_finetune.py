"""Fine-tuning checks on a handful of messages and one short run."""

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app import respond
from finetune import (
    TicketSet,
    TransformerModel,
    build_model,
    load_tokenizer,
    predict_labels,
    predict_proba,
    train_model,
)
from share import save_model, write_model_card
from tickets_data import LABELS

TEXTS = [
    "please refund the extra charge",
    "the invoice amount is wrong",
    "the brakes feel weak",
    "the chain fell off",
    "the dock would not release",
    "the station was full",
    "I forgot my password",
    "I cannot log in",
]
TINY_LABELS = [
    "billing",
    "billing",
    "bike_fault",
    "bike_fault",
    "station",
    "station",
    "account",
    "account",
]


def _train(model, tokenizer, epochs, learning_rate, seed):
    torch.set_num_threads(1)
    return train_model(
        model,
        tokenizer,
        TEXTS,
        TINY_LABELS,
        TEXTS,
        TINY_LABELS,
        seed=seed,
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=8,
    )


def test_tokenization_truncates_and_keeps_labels():
    tokenizer = load_tokenizer()
    texts = ["short message", "word " * 400]
    labels = ["billing", "station"]
    dataset = TicketSet(texts, labels, tokenizer, max_length=32)
    assert dataset.labels == [LABELS.index("billing"), LABELS.index("station")]
    assert len(dataset.encoded["input_ids"][1]) == 32
    assert len(dataset.encoded["input_ids"][0]) < 32


def test_freezing_the_body_leaves_only_the_head_trainable():
    model = build_model(0, freeze_body_weights=True)
    body = [parameter for parameter in model.distilbert.parameters()]
    head = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("distilbert.")
    ]
    assert body
    assert head
    assert all(not parameter.requires_grad for parameter in body)
    assert all(parameter.requires_grad for parameter in head)


def test_head_only_training_leaves_the_body_unchanged():
    model = build_model(1, freeze_body_weights=True)
    before = [parameter.detach().clone() for parameter in model.distilbert.parameters()]
    _train(model, load_tokenizer(), epochs=1, learning_rate=1e-3, seed=1)
    for old, new in zip(before, model.distilbert.parameters(), strict=True):
        assert torch.equal(old, new)


def test_full_finetune_changes_the_body():
    model = build_model(2, freeze_body_weights=False)
    before = next(model.distilbert.parameters()).detach().clone()
    _train(model, load_tokenizer(), epochs=1, learning_rate=2e-5, seed=2)
    after = next(model.distilbert.parameters()).detach()
    assert not torch.equal(before, after)


def test_same_seed_repeats_a_run():
    tokenizer = load_tokenizer()

    def once():
        model = build_model(3, freeze_body_weights=True)
        _train(model, tokenizer, epochs=1, learning_rate=1e-3, seed=3)
        return predict_proba(model, tokenizer, ["please refund the extra charge"])

    first = once()
    second = once()
    np.testing.assert_allclose(first, second, atol=1e-5)


def test_model_can_memorize_a_tiny_batch():
    tokenizer = load_tokenizer()
    model = build_model(4, freeze_body_weights=True)
    _train(model, tokenizer, epochs=30, learning_rate=1e-3, seed=4)
    predicted = predict_labels(model, tokenizer, TEXTS)
    assert list(predicted) == TINY_LABELS


def test_saved_model_reloads_and_card_has_headings(tmp_path):
    tokenizer = load_tokenizer()
    model = build_model(5, freeze_body_weights=True)
    _train(model, tokenizer, epochs=1, learning_rate=1e-3, seed=5)
    save_model(TransformerModel(model, tokenizer), tmp_path)
    summary = {
        "published_train_size": 8,
        "published_finetune": "head",
        "published_seed": 5,
        "validation_at_largest": {
            name: {"mean": 0.5, "min": 0.4, "max": 0.6}
            for name in ("majority", "tfidf", "head", "full")
        },
        "test": {
            name: {"accuracy": 0.5, "macro_f1": 0.4}
            for name in ("majority", "tfidf", "head", "full")
        },
    }
    card_path = tmp_path / "README.md"
    write_model_card(card_path, summary)
    card = card_path.read_text(encoding="utf-8").lower()
    for heading in ("intended use", "training data", "results", "limitations"):
        assert heading in card
    assert "invented" in card
    loaded_tokenizer = AutoTokenizer.from_pretrained(tmp_path)
    loaded = AutoModelForSequenceClassification.from_pretrained(tmp_path)
    original = predict_proba(model, tokenizer, ["please refund the extra charge"])
    restored = predict_proba(
        loaded, loaded_tokenizer, ["please refund the extra charge"]
    )
    np.testing.assert_allclose(original, restored, atol=1e-5)


def test_app_scores_sum_to_one_and_empty_text_errors():
    model = build_model(6, freeze_body_weights=True)
    tokenizer = load_tokenizer()
    message, scores = respond(
        "The dock was full and I could not return the bike",
        model=model,
        tokenizer=tokenizer,
    )
    assert set(scores) == set(LABELS)
    assert abs(sum(scores.values()) - 1) < 1e-5
    assert message.startswith("Suggested queue:")
    error, empty_scores = respond("   ", model=model, tokenizer=tokenizer)
    assert "Enter a support message" in error
    assert empty_scores == {}
