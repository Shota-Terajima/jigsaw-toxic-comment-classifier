# Multi-label Toxic Comment Classifier

[![Live Demo](https://img.shields.io/badge/Live_Demo-Hugging_Face-yellow)](https://huggingface.co/spaces/Shota134/toxic_classifier)

A fine-tuned DistilBERT classifier that scores any comment against six
toxicity labels: `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`,
`identity_hate`. Trained on the
[Jigsaw Toxic Comment Classification](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)
dataset and deployed as a Gradio app on Hugging Face Spaces.

![demo screenshot](figures/demo_screenshot.png)

---

## Headline result

V9 (BiLSTM, trained from scratch) vs V10 (DistilBERT, fine-tuned) on the
held-out validation split:

| Label          | V9 ROC-AUC | V10 ROC-AUC | V9 F1  | V10 F1 | Delta F1   |
|----------------|------------|-------------|--------|--------|------------|
| toxic          | 0.9725     | 0.9861      | 0.7930 | 0.8360 | +0.043     |
| severe_toxic   | 0.9890     | 0.9918      | 0.4961 | 0.5286 | +0.033     |
| obscene        | 0.9877     | 0.9924      | 0.8068 | 0.8399 | +0.033     |
| threat         | 0.9633     | 0.9744      | 0.3034 | 0.5780 | **+0.275** |
| insult         | 0.9808     | 0.9889      | 0.7262 | 0.7739 | +0.048     |
| identity_hate  | 0.9646     | 0.9906      | 0.3526 | 0.6042 | **+0.252** |
| **MEAN**       | **0.9763** | **0.9874**  | **0.5797** | **0.6934** | **+0.114** |

The mean F1 went up 11 points, but the more interesting story is the
near-doubling on `threat` and `identity_hate` — the two labels V9 was
worst at and the two that matter most in real moderation contexts.

## How to read this repo

- **`notebooks/01_eda.ipynb`** — initial data analysis. Class distribution,
  comment length, label co-occurrence.
- **`notebooks/02_lstm_pytorch.ipynb`** — V9, a from-scratch BiLSTM. Hit
  the rare-label wall.
- **`notebooks/03_distilbert_jigsaw.ipynb`** — V10, the final model.
  DistilBERT fine-tuned on Jigsaw.
- **`app.py` / `model.py`** — Gradio demo (also deployed live on Hugging Face).

## Why DistilBERT worked where the BiLSTM didn't

The BiLSTM (V9) used a 20k-word vocabulary trained from scratch. Rare
aggressive words, slurs, and deliberate misspellings collapsed to `<UNK>`,
which is why the model could never learn to flag them — it literally
didn't see them. There were also only ~400 positive examples each for
`threat` and `identity_hate`, which is tiny for training a deep model
from scratch.

DistilBERT (V10) brought two things to the same problem:

1. **Subword tokenization** with a 30k-piece vocabulary. Misspellings and
   rare words decompose into pieces the model has seen before.
2. **Pretrained representations** from billions of words of Wikipedia and
   BookCorpus. Those 400 rare-label examples only had to teach the model
   what *Jigsaw* labels positive — the underlying language was already
   understood.

## Known limitations

**Negation handling is poor.** The model treats `"I don't think you're an
idiot"` as toxic because the word `idiot` dominates the prediction and
negation patterns are underrepresented in the training data. This is a
common weakness of `[CLS]`-token classifiers fine-tuned on Jigsaw —
the model learns vocabulary patterns reliably but doesn't handle
compositional meaning like negation, sarcasm, or irony. Mitigations would
include augmenting training with negated counter-examples or using a
deeper classification head.

**`severe_toxic` F1 caps at 0.53.** This label overlaps heavily with
`toxic` in the dataset itself — it's a labeling consistency issue more
than a modeling one, and no amount of fine-tuning fully resolves it.

**Tuned on the same validation split that's reported.** F1 numbers above
carry a small optimistic bias for this reason. For production you'd hold
out a separate threshold-tuning set.

**English Wikipedia talk-page domain only.** Performance on other
registers, platforms, or languages would need to be measured separately,
not assumed.

## Dataset

Trained on the [Jigsaw Toxic Comment Classification](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)
dataset (~160k Wikipedia talk-page comments, 6 multi-label classes). The
dataset is not included in this repo. To reproduce, download `train.csv`
from Kaggle and place it at the repo root.

## Trained weights

The V10 checkpoint (`v10_distilbert.pt`, ~265 MB) is not in this repo
(exceeds GitHub's file size limit). The live
[Hugging Face Space](https://huggingface.co/spaces/Shota134/toxic_classifier)
loads it directly. To produce a local copy, run
`notebooks/03_distilbert_jigsaw.ipynb` on the Jigsaw dataset and save
the final checkpoint.

## Training details

- **Base:** `distilbert-base-uncased` (66M parameters)
- **Head:** single linear layer, 768 to 6, dropout 0.3
- **Loss:** binary cross-entropy with logits (multi-label, sigmoid per output)
- **Optimizer:** AdamW, lr=2e-5, weight decay 0.01
- **Schedule:** linear warmup over 10% of steps, then linear decay
- **Sequence length:** 128 tokens
- **Batch size:** 32, mixed-precision (fp16)
- **Epochs:** 3
- **Hardware:** single Tesla T4, ~18 minutes
- **Thresholds:** per-label, swept on validation set, saved with weights

## Running locally

```bash
pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:7860`. Requires `v10_distilbert.pt` in the
repo root.

## On how this project was built

This is part of what I've been calling "vibe learning" — working through
a full ML project end-to-end while pairing with [Claude](https://claude.ai)
(an AI assistant from Anthropic) to learn unfamiliar concepts in context
rather than reading about them in isolation.

To be specific about what that means here: the engineering decisions are
mine. I chose to walk the full progression from TF-IDF baselines through
a from-scratch BiLSTM to a fine-tuned transformer, decided when each
stage had hit its ceiling, ran the experiments, and evaluated the
results. The code was written in collaboration — Claude wrote
boilerplate, explained concepts I asked about, and helped me debug
deployment errors. I directed the project, judged the outputs, and
caught issues like the negation failure documented above.

I'm including this note because (a) it's honest, and (b) I think this
kind of AI-assisted learning is going to be a normal part of how people
ramp into ML, and there's no reason to be coy about it. The work is
genuinely mine; the assistant made it faster.

## Acknowledgments

- Dataset: [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge)
  (Conversation AI / Jigsaw / Google)
- Base model: [`distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased)
  (Hugging Face, Apache 2.0)

## Stack

PyTorch · Hugging Face Transformers · Gradio · Hugging Face Spaces
