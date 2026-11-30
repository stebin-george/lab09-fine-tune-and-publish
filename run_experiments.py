"""Run the fair comparison and write reports/.

The split is made once. Every method at a given size and seed sees the same
sampled training rows and the same validation rows. The test rows are scored
once, after the validation results have chosen the method.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import pandas as pd

from baselines import fit_majority, fit_tfidf
from evaluate import (
    classification_scores,
    save_confusion,
    save_learning_curve,
    summarize_validation,
)
from finetune import (
    EPOCHS,
    FULL_LEARNING_RATE,
    HEAD_LEARNING_RATE,
    TransformerModel,
    finetune,
)
from prepare import SPLIT_SEED, sample_train, split_tickets
from share import save_model, write_model_card
from tickets_data import make_tickets

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
SIZES = (50, 150, 300)
SEEDS = (2026, 2027, 2028)
RESULT_FIELDS = [
    "method",
    "n",
    "seed",
    "val_accuracy",
    "val_macro_f1",
    "best_epoch",
    "learning_rate",
    "seconds",
]
EPOCH_FIELDS = ["method", "n", "seed", "epoch", "train_loss", "val_accuracy"]


def _scores_for(model, frame) -> dict[str, float]:
    predicted = model.predict(frame["text"].tolist())
    return classification_scores(frame["label"].tolist(), predicted)


def _append(path: Path, fields: list[str], row: dict) -> None:
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writerow(row)


def run_baselines(sample, val_frame, seed: int):
    started = time.perf_counter()
    majority = fit_majority(sample)
    majority_scores = _scores_for(majority, val_frame)
    majority_seconds = time.perf_counter() - started
    started = time.perf_counter()
    tfidf = fit_tfidf(sample, seed)
    tfidf_scores = _scores_for(tfidf, val_frame)
    tfidf_seconds = time.perf_counter() - started
    return {
        "majority": (majority, majority_scores, majority_seconds),
        "tfidf": (tfidf, tfidf_scores, tfidf_seconds),
    }


def run_network(sample, val_frame, seed: int, mode: str):
    learning_rate = HEAD_LEARNING_RATE if mode == "head" else FULL_LEARNING_RATE
    started = time.perf_counter()
    model, tokenizer, history, best_epoch = finetune(
        sample,
        val_frame,
        seed=seed,
        mode=mode,
        epochs=EPOCHS,
        learning_rate=learning_rate,
    )
    seconds = time.perf_counter() - started
    wrapped = TransformerModel(model, tokenizer)
    scores = _scores_for(wrapped, val_frame)
    return wrapped, scores, seconds, history, best_epoch, learning_rate


def search_settings() -> None:
    """Compare a few learning rates on the validation rows only."""
    frame = make_tickets()
    train_frame, val_frame, _test_frame = split_tickets(frame, seed=SPLIT_SEED)
    sample = sample_train(train_frame, 150, seed=2026)
    trials = [
        ("head", 5e-4),
        ("head", 1e-3),
        ("head", 2e-3),
        ("full", 2e-5),
        ("full", 5e-5),
    ]
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / "settings_search.csv"
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["mode", "learning_rate", "best_epoch", "val_accuracy"]
        )
        writer.writeheader()
        for mode, learning_rate in trials:
            _model, _tokenizer, history, best_epoch = finetune(
                sample,
                val_frame,
                seed=2026,
                mode=mode,
                epochs=2,
                learning_rate=learning_rate,
            )
            best = max(history, key=lambda row: row["val_accuracy"])
            row = {
                "mode": mode,
                "learning_rate": learning_rate,
                "best_epoch": best_epoch,
                "val_accuracy": f"{best['val_accuracy']:.6f}",
            }
            writer.writerow(row)
            print(row)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    results_path = REPORTS / "results.csv"
    epochs_path = REPORTS / "epoch_log.csv"
    with results_path.open("w", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=RESULT_FIELDS).writeheader()
    with epochs_path.open("w", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=EPOCH_FIELDS).writeheader()

    frame = make_tickets()
    train_frame, val_frame, test_frame = split_tickets(frame, seed=SPLIT_SEED)
    keepers = {}
    for n in SIZES:
        for seed in SEEDS:
            sample = sample_train(train_frame, n, seed)
            fitted = run_baselines(sample, val_frame, seed)
            for method, (model, scores, seconds) in fitted.items():
                _append(
                    results_path,
                    RESULT_FIELDS,
                    {
                        "method": method,
                        "n": n,
                        "seed": seed,
                        "val_accuracy": f"{scores['accuracy']:.6f}",
                        "val_macro_f1": f"{scores['macro_f1']:.6f}",
                        "best_epoch": "",
                        "learning_rate": "",
                        "seconds": f"{seconds:.3f}",
                    },
                )
                print(
                    f"{method} n={n} seed={seed}: "
                    f"val acc {scores['accuracy']:.3f} ({seconds:.1f}s)"
                )
                if n == max(SIZES) and seed == SEEDS[0]:
                    keepers[method] = model
            for mode in ("head", "full"):
                model, scores, seconds, history, best_epoch, learning_rate = (
                    run_network(sample, val_frame, seed, mode)
                )
                _append(
                    results_path,
                    RESULT_FIELDS,
                    {
                        "method": mode,
                        "n": n,
                        "seed": seed,
                        "val_accuracy": f"{scores['accuracy']:.6f}",
                        "val_macro_f1": f"{scores['macro_f1']:.6f}",
                        "best_epoch": best_epoch,
                        "learning_rate": learning_rate,
                        "seconds": f"{seconds:.3f}",
                    },
                )
                for row in history:
                    _append(
                        epochs_path,
                        EPOCH_FIELDS,
                        {
                            "method": mode,
                            "n": n,
                            "seed": seed,
                            "epoch": row["epoch"],
                            "train_loss": f"{row['train_loss']:.6f}",
                            "val_accuracy": f"{row['val_accuracy']:.6f}",
                        },
                    )
                print(
                    f"{mode} n={n} seed={seed}: "
                    f"val acc {scores['accuracy']:.3f} epoch {best_epoch} "
                    f"({seconds:.1f}s)"
                )
                if n == max(SIZES) and seed == SEEDS[0]:
                    keepers[mode] = model

    results = pd.read_csv(results_path)
    save_learning_curve(results, REPORTS / "learning_curve.png")
    summary = summarize_validation(results, max(SIZES))
    chosen = max(
        summary,
        key=lambda method: (
            summary[method]["mean"],
            -["majority", "tfidf", "head", "full"].index(method),
        ),
    )
    fine_tuned = max(
        ("head", "full"),
        key=lambda method: (summary[method]["mean"], -["head", "full"].index(method)),
    )

    test_scores = {
        method: _scores_for(keepers[method], test_frame) for method in keepers
    }
    own_path = ROOT / "data" / "own_messages.csv"
    own_frame = pd.read_csv(own_path)
    own_scores = {method: _scores_for(keepers[method], own_frame) for method in keepers}
    chosen_predictions = keepers[chosen].predict(test_frame["text"].tolist())
    save_confusion(
        test_frame["label"].tolist(),
        chosen_predictions,
        REPORTS / "confusion_matrix.png",
        f"{chosen} on the test rows",
    )
    final = {
        "split_seed": SPLIT_SEED,
        "sizes": list(SIZES),
        "seeds": list(SEEDS),
        "epochs": EPOCHS,
        "head_learning_rate": HEAD_LEARNING_RATE,
        "full_learning_rate": FULL_LEARNING_RATE,
        "chosen_method": chosen,
        "chosen_on": f"mean validation accuracy at n={max(SIZES)}",
        "published_finetune": fine_tuned,
        "published_train_size": max(SIZES),
        "published_seed": SEEDS[0],
        "validation_at_largest": summary,
        "test": test_scores,
        "own_messages": own_scores,
    }
    (REPORTS / "final.json").write_text(
        json.dumps(final, indent=2) + "\n", encoding="utf-8"
    )
    model_dir = ROOT / "model"
    save_model(keepers[fine_tuned], model_dir)
    write_model_card(model_dir / "README.md", final)
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    import sys

    if "--search" in sys.argv:
        search_settings()
    else:
        main()
