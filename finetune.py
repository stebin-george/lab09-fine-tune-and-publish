"""Fine-tune DistilBERT for the four support queues.

Head-only training freezes the pretrained body. Full training updates it.
Batches are padded to the longest message in the batch, and every message
is truncated at MAX_LENGTH.
"""

from __future__ import annotations

import random

import numpy as np
import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    DataCollatorWithPadding,
    DistilBertForSequenceClassification,
)
from transformers.utils import logging as transformers_logging

from tickets_data import LABELS

transformers_logging.set_verbosity_error()
transformers_logging.disable_progress_bar()

MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 128
EPOCHS = 3
BATCH_SIZE = 16
HEAD_LEARNING_RATE = 1e-3
FULL_LEARNING_RATE = 5e-5
ID2LABEL = dict(enumerate(LABELS))
LABEL2ID = {label: index for index, label in ID2LABEL.items()}

_TOKENIZER = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _TOKENIZER


def freeze_body(model) -> None:
    """Leave only the new head trainable."""
    for parameter in model.distilbert.parameters():
        parameter.requires_grad = False


def build_model(seed: int, *, freeze_body_weights: bool):
    """Load DistilBERT. The seed covers the new head's starting weights."""
    set_seed(seed)
    model = DistilBertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    if freeze_body_weights:
        freeze_body(model)
    return model


class TicketSet(Dataset):
    """Truncated messages. Padding happens later, per batch."""

    def __init__(self, texts, labels, tokenizer, max_length: int) -> None:
        self.encoded = tokenizer(list(texts), truncation=True, max_length=max_length)
        self.labels = [LABEL2ID[label] for label in labels]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return {
            "input_ids": self.encoded["input_ids"][index],
            "attention_mask": self.encoded["attention_mask"][index],
            "labels": self.labels[index],
        }


def _accuracy(model, tokenizer, texts, labels, max_length: int) -> float:
    predicted = predict_labels(
        model, tokenizer, texts, max_length=max_length, batch_size=32
    )
    actual = np.asarray(list(labels))
    return float(np.mean(predicted == actual))


def train_model(
    model,
    tokenizer,
    train_texts,
    train_labels,
    val_texts,
    val_labels,
    *,
    seed: int,
    epochs: int,
    learning_rate: float,
    batch_size: int = BATCH_SIZE,
    max_length: int = MAX_LENGTH,
):
    """Train for every epoch and restore the best validation accuracy."""
    set_seed(seed)
    torch.set_num_threads(1)
    collator = DataCollatorWithPadding(tokenizer)
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TicketSet(train_texts, train_labels, tokenizer, max_length),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collator,
    )
    optimizer = AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
    )
    history = []
    best_accuracy = -1.0
    best_epoch = 0
    best_state = {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        seen = 0
        for batch in loader:
            optimizer.zero_grad()
            output = model(**batch)
            output.loss.backward()
            optimizer.step()
            count = int(batch["labels"].shape[0])
            total_loss += float(output.loss.detach()) * count
            seen += count
        val_accuracy = _accuracy(model, tokenizer, val_texts, val_labels, max_length)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / seen,
                "val_accuracy": val_accuracy,
            }
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
    model.load_state_dict(best_state)
    return history, best_epoch


def finetune(
    train_frame, val_frame, *, seed: int, mode: str, epochs: int, learning_rate: float
):
    """mode is 'head' or 'full'."""
    if mode not in {"head", "full"}:
        raise ValueError("mode must be 'head' or 'full'.")
    tokenizer = load_tokenizer()
    model = build_model(seed, freeze_body_weights=mode == "head")
    history, best_epoch = train_model(
        model,
        tokenizer,
        train_frame["text"].tolist(),
        train_frame["label"].tolist(),
        val_frame["text"].tolist(),
        val_frame["label"].tolist(),
        seed=seed,
        epochs=epochs,
        learning_rate=learning_rate,
    )
    return model, tokenizer, history, best_epoch


def predict_proba(
    model, tokenizer, texts, max_length: int = MAX_LENGTH, batch_size: int = 32
):
    """One row of queue probabilities per message, in LABELS order."""
    model.eval()
    rows = []
    texts = list(texts)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(
                texts[start : start + batch_size],
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            logits = model(**batch).logits
            rows.append(torch.softmax(logits, dim=-1).cpu().numpy())
    if not rows:
        return np.zeros((0, len(LABELS)), dtype=np.float32)
    return np.vstack(rows)


def predict_labels(
    model, tokenizer, texts, max_length: int = MAX_LENGTH, batch_size: int = 32
):
    probabilities = predict_proba(
        model, tokenizer, texts, max_length=max_length, batch_size=batch_size
    )
    indexes = np.argmax(probabilities, axis=1)
    return np.asarray([ID2LABEL[int(index)] for index in indexes])


class TransformerModel:
    """The fine-tuned network, with the same predict method as the baselines."""

    def __init__(self, model, tokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer

    def predict(self, texts) -> np.ndarray:
        return predict_labels(self.model, self.tokenizer, texts)
