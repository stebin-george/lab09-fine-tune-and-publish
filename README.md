# Lakeshore Ticket Sorter: fine-tuning against a baseline

Model: https://huggingface.co/Stebin-george/lakeshore-ticket-sorter

Space: none, fallback used. The account is less than 30 days old, so Hugging Face refused a free ZeroGPU Space.

## What it does

This reads a short support message and suggests one of four queues: billing, bike_fault, station, or account. It compares a most-common-label guess, TF-IDF logistic regression, a DistilBERT model with only the new head trained, and the same model with every weight trained. The written recommendation is in [REPORT.md](REPORT.md).

## How to run it

```bash
conda env create -f environment.yml
conda activate lab09-fine-tune-and-publish
python run_experiments.py
python app.py
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

`python run_experiments.py` rewrites `reports/results.csv`, `reports/epoch_log.csv`, `reports/learning_curve.png`, `reports/confusion_matrix.png`, and `reports/final.json`. It also rebuilds `model/`, which is about 256 MB and is listed in `.gitignore`. The first run downloads DistilBERT, so it needs a network. `reports/settings_search.csv` is the separate learning-rate check: `python run_experiments.py --search`. PyTorch is limited to one thread. Another computer can differ in the last digits.

The demo below loads the published model, not the local folder:

```bash
MODEL=Stebin-george/lakeshore-ticket-sorter python app.py
```

Paste one message, read the suggested queue and the four scores, then clear the box. An empty box returns "Enter a support message before asking for a queue." `python app.py` with no `MODEL` uses the local `model/` folder instead.

[reports/demo.mp4](reports/demo.mp4) is the fallback recording: the app open in a browser, one message for each queue with its scores, then an empty box and that message.

## Data and split

`tickets_data.py` builds 1,200 messages with seed 2026. Call it with the defaults and do not edit it. The split is stratified 60% / 20% / 20%, seed 2026, and it is made once before anything is fitted. That is 720, 240, and 240 rows, with no shared ticket ids. Small training sets of 50, 150, and 300 rows are stratified draws from the training part only. The same draw is given to every method at that size and seed. The test rows are scored once, after validation has chosen the method.

About one message in eight does not mention its topic, and about one in ten mixes two topics. The label on a mixed message is the first topic. No model can be perfect.

## Methods

The most common training label is the constant guess. TF-IDF plus logistic regression uses the same training rows. DistilBERT (`distilbert/distilbert-base-uncased`) is trained two ways: the body frozen, or every weight updated. Messages are truncated at 128 tokens and each batch is padded only to its longest message. The loss is the model's classification loss. AdamW uses the learning rate below. Each run trains for 3 epochs and then restores the epoch with the highest validation accuracy.

The learning rates were chosen on the validation rows, at 150 examples, seed 2026, for 2 epochs. The head scored 0.588 at 5e-4, 0.629 at 1e-3, and 0.546 at 2e-3, so the grid uses 1e-3. Full fine-tuning scored 0.500 at 2e-5 and 0.742 at 5e-5, so the grid uses 5e-5. Every one of those trials was still best at epoch 2, which is why the grid trains for 3 epochs rather than 2. The test rows were not used for any of these choices. Seeds 2026, 2027, and 2028 cover the sample, the new head's starting weights, and the batch order. The two frameworks of initialization are not the same, and TF-IDF has no epoch and no weight decay. AdamW's default weight decay is 0.01.

## Results

Validation accuracy, mean over three seeds, with the min and max in parentheses.

| Training rows | Majority | TF-IDF | Head only | Full |
| ---: | ---: | ---: | ---: | ---: |
| 50 | 0.292 | 0.654 (0.629–0.671) | 0.511 (0.483–0.542) | 0.633 (0.608–0.683) |
| 150 | 0.292 | 0.822 (0.800–0.858) | 0.692 (0.662–0.721) | 0.872 (0.858–0.896) |
| 300 | 0.292 | 0.874 (0.858–0.892) | 0.733 (0.675–0.762) | 0.908 (0.887–0.925) |

![Validation accuracy against training size](reports/learning_curve.png)

At 50 rows TF-IDF is ahead of both fine-tunes. From 150 rows, full fine-tuning is ahead of TF-IDF, and the head-only line stays below TF-IDF the whole way. The shaded bands are the min and max over the three seeds.

The chosen method is full fine-tuning, because it has the highest mean validation accuracy at 300 rows. The seed-2026 models of all four methods were then scored once on the test rows.

| Method | Test accuracy | Test macro F1 |
| --- | ---: | ---: |
| Majority | 0.288 | 0.112 |
| TF-IDF | 0.863 | 0.862 |
| Head only | 0.812 | 0.811 |
| Full | 0.896 | 0.895 |

The confusion matrix for the chosen method is `reports/confusion_matrix.png`.

## Your own 40 messages

`data/own_messages.csv` has ten messages for each queue, in wording that is not copied from the generator. They were not used for training or for choosing settings. Scored once with the same four models: majority 0.250, TF-IDF 0.800, head only 0.775, full 0.825. Both serious models score lower here than on the generated test rows, and the full model's lead over TF-IDF shrinks to about one message.

## Publishing

`python run_experiments.py` writes the chosen full fine-tune, trained on 300 rows with seed 2026, into `model/`, including the model card. That folder is not committed. It is already uploaded to https://huggingface.co/Stebin-george/lakeshore-ticket-sorter

`publish.py` uploads `model/` and then tries to create `space/` on ZeroGPU hardware. Creating the Space returned HTTP 402: the account must be 30 days old to host a free ZeroGPU Space. The Space files are still in `space/` for a later try. They load `Stebin-george/lakeshore-ticket-sorter` unless `MODEL` is set, return a score for every queue, and ask for text when the box is empty. The Space README sets `sdk: gradio`, `sdk_version: 6.32.0`, and `app_file: app.py`.

Sign in without putting a token in the repo, then publish again with:

```bash
hf auth login
HF_MODEL_ID=Stebin-george/lakeshore-ticket-sorter \
HF_SPACE_ID=Stebin-george/lakeshore-ticket-sorter \
python publish.py
```

## Tests

Fourteen tests cover the split on three seeds, the small sample, TF-IDF beating the constant guess, truncation, a frozen body, an unchanged body after head-only training, a changed body after full training, a repeated seed, memorizing eight messages, a reloaded model and the model-card headings, and the app's scores and empty-box message. The training tests use one short epoch, except the memorization test, which uses a tiny batch.

## Limitations

The messages were invented. A score on them is not the score on a real customer's wording, which the 40 hand-written messages already show. About one label in eight cannot be read from the text. The best epoch was often epoch 3, so these runs had not clearly finished learning.
