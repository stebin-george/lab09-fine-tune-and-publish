"""What runs on the Space. The model is loaded from the Hub, not from disk."""

import os

try:
    import spaces

    gpu = spaces.GPU
except ImportError:

    def gpu(function):
        return function


import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["billing", "bike_fault", "station", "account"]
MODEL_ID = os.environ.get("MODEL", "stebin-george/lakeshore-ticket-sorter")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)


@gpu
def classify(text):
    if text is None or not str(text).strip():
        return "Enter a support message before asking for a queue.", {}
    batch = tokenizer(
        [str(text)],
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt",
    )
    with torch.no_grad():
        probabilities = torch.softmax(model(**batch).logits, dim=-1)[0].tolist()
    scores = {
        label: float(probability)
        for label, probability in zip(LABELS, probabilities, strict=True)
    }
    best = max(scores, key=scores.get)
    return f"Suggested queue: {best}", scores


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=4, label="Support message"),
    outputs=[
        gr.Textbox(label="Suggestion"),
        gr.Label(label="Queue scores"),
    ],
    title="Lakeshore Ticket Sorter",
    description="Suggests billing, bike_fault, station, or account.",
)

if __name__ == "__main__":
    demo.launch()
