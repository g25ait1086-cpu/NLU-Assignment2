# Sanskrit → English Neural Machine Translation

A custom attention-based sequence-to-sequence model that translates Sanskrit into English, written from scratch in PyTorch. No pretrained translation model and no external APIs are used anywhere in the pipeline; the only pretrained component is the RoBERTa model that the `bert-score` library uses as an **evaluation metric** (disclosed below).

This was built for Assignment 2 (Natural Language Understanding): Sanskrit-to-English NMT with a custom seq2seq architecture, evaluated on BLEU, BERTScore, and efficiency.

## Overview

Sanskrit is a low-resource, morphologically rich language, which makes translation from ~10,000 parallel sentence pairs genuinely hard. The pipeline addresses this with:

- **From-scratch BPE (subword) tokenization** so rare and unseen words decompose into known sub-pieces instead of becoming `<unk>` (dev-set out-of-vocabulary rate drops below 1%).
- **A compact, well-regularized model** — a 2-layer bidirectional GRU encoder, Bahdanau attention, and a 1-layer GRU decoder with tied input/output embeddings — deliberately kept small because a large model overfits 10k pairs.
- **Checkpoint selection by dev BLEU** (not validation loss), so training optimizes directly for the graded metric.
- **Length-controlled beam search** at inference.

## Repository contents

| File | Description |
|------|-------------|
| `Sanskrit_English_NMT.ipynb` | End-to-end notebook: data loading, tokenization, model, training, evaluation, and submission generation. |
| `report.pdf` | Report covering architecture, training, results, examples, experiments, and discussion. |
| `submission.csv` | Predicted English translations for the test set (`Source_id`, `Sentence_en`). |
| `README.md` | This file. |

## Requirements

- Python 3.10+
- A CUDA GPU is strongly recommended (a free Colab T4 is sufficient). Training on CPU is very slow.

The notebook installs its own dependencies in the first cell:

```
pip install bert-score
```

on top of the standard PyTorch / NumPy / pandas / matplotlib / NLTK / tqdm stack that Colab already provides. No other frameworks are required.

## Data setup

The notebook expects the six dataset files in a `data/` folder next to it:

```
data/
├── train_sa.csv   train_en.csv
├── dev_sa.csv     dev_en.csv
└── test_sa.csv    test_en.csv
```

Filenames are matched by pattern, so the provided variants (e.g. `train_sa_10000.csv`, `dev_sa_1000.csv`) work without renaming. Each `_sa` / `_en` pair is joined on the shared `Source_id` column. `test_en.csv` is optional and is used only to compute local test scores — it is never shown to the model.

On Colab you can either upload the files into a `data/` folder or mount Google Drive and point `DATA_DIR` at the right location.

## How to run

1. Open `Sanskrit_English_NMT.ipynb` in Colab and set **Runtime → Change runtime type → GPU**.
2. Place the dataset files in `data/` as above.
3. Run all cells top to bottom.

The run will, in order: analyze sentence lengths, train the BPE tokenizers, build vocabularies, train the model (printing per-epoch loss, a monitored dev-BLEU signal, and a sample translation), plot training curves, evaluate BLEU / BERTScore on dev and test, report inference time and parameter count, and write `submission.csv`.

Everything is seeded (`SEED = 42`), so a full top-to-bottom run reproduces the same submission.

## Architecture

```
Sanskrit text
   │  base split (whitespace + punctuation) → BPE subwords
   ▼
[ Embedding ] → [ 2-layer BiGRU encoder ] → encoder states
   │                                            │
   │                        ┌── Bahdanau attention ──┐
   ▼                        ▼                        │
[ 1-layer GRU decoder ] ← context vector ────────────┘
   │  (input/output embeddings tied)
   ▼  beam search (width 5, length penalty, min/max length control)
English text  ← merge subwords back into words
```

## Default configuration

| Setting | Value |
|---------|-------|
| BPE merges (per language) | 8000 |
| Embedding dim | 256 |
| Hidden dim | 512 |
| Encoder | 2-layer bidirectional GRU |
| Decoder | 1-layer GRU + attention, tied embeddings |
| Dropout | 0.4 |
| Batch size | 128 (length-bucketed) |
| Max sequence length | 80 subwords |
| Optimizer | Adam, lr 1e-3, gradient clip 1.0 |
| Regularization | dropout, label smoothing 0.1, tied embeddings |
| Max epochs / patience | 40 / 6 (best dev-BLEU checkpoint kept) |
| Beam width | 5 |

## Evaluation

- **BLEU** — NLTK `corpus_bleu` with default weights (no smoothing) for all reported numbers. A separate lightly-smoothed BLEU is used *only* as the per-epoch checkpoint-selection signal.
- **BERTScore** — official `bert-score` library, F1 only, `rescale_with_baseline=True`.
- **Efficiency** — total inference time over the test set and total parameter count are printed by the notebook.

Note on expected scores: for a from-scratch model on this low-resource pair, BLEU near 1.0 is not attainable — realistic BLEU is in the high single digits to low tens, and baseline-rescaled BERTScore F1 in roughly the 0.2–0.4 range represents a good result.

## Tuning

The notebook exposes the main knobs near the top of their cells: `NUM_MERGES`, `EMB_DIM` / `HID_DIM`, `DROPOUT`, `MAX_EPOCHS`, and `BEAM_WIDTH`. The final markdown cell explains how to read the training printout to decide whether to train longer (dev BLEU still rising) or regularize more (dev BLEU flat while train loss keeps falling).

## Disclosure of pretrained models

The only pretrained model used is the RoBERTa model underlying `bert-score`, which serves purely as an evaluation metric and is never part of the translation system. The encoder, decoder, attention, tokenizer, and vocabulary are all trained from scratch on the provided data. No external APIs are called anywhere in the pipeline.
