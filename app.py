"""Local demo. Loads model/ unless MODEL points at a Hub repository."""

from __future__ import annotations

import os

import gradio as gr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from finetune import predict_proba
from tickets_data import LABELS

ROOT_MODEL = os.path.join(os.path.dirname(__file__), "model")


def classify(text, model=None, tokenizer=None):
    """A score for every queue, or an error when the message is empty."""
    if text is None or not str(text).strip():
        return {"error": "Enter a support message before asking for a queue."}
    if model is None or tokenizer is None:
        model, tokenizer = load_published()
    probabilities = predict_proba(model, tokenizer, [str(text)])[0]
    return {label: float(probabilities[index]) for index, label in enumerate(LABELS)}


def respond(text, model=None, tokenizer=None):
    outcome = classify(text, model=model, tokenizer=tokenizer)
    if "error" in outcome:
        return outcome["error"], {}
    best = max(outcome, key=outcome.get)
    return f"Suggested queue: {best}", outcome


def load_published():
    source = os.environ.get("MODEL", ROOT_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    return model, tokenizer


def build_demo():
    return gr.Interface(
        fn=respond,
        inputs=gr.Textbox(lines=4, label="Support message"),
        outputs=[
            gr.Textbox(label="Suggestion"),
            gr.Label(label="Queue scores"),
        ],
        title="Lakeshore Ticket Sorter",
        description="Suggests billing, bike_fault, station, or account.",
    )


if __name__ == "__main__":
    build_demo().launch()
