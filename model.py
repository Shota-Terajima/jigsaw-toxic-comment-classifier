"""
V10 — DistilBERT multi-label toxicity classifier.

This file defines the model architecture (must match training exactly) and a
helper to load the saved checkpoint onto whatever device is available.

The checkpoint at v10_distilbert.pt is a dict with:
  - 'model_state_dict'  -> nn.Module weights
  - 'best_thresholds'   -> per-label decision thresholds tuned on val
  - 'tokenizer_name'    -> 'distilbert-base-uncased'
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]


class DistilBertClassifier(nn.Module):
    """DistilBERT base + dropout + linear head for 6-way multi-label classification.

    The architecture is identical to what was used during training — any
    deviation (different dropout placement, different head size, different
    pooling) will cause state_dict loading to fail or silently produce garbage.
    """

    def __init__(self, model_name: str = "distilbert-base-uncased",
                 num_labels: int = 6, dropout: float = 0.3):
        super().__init__()
        self.distilbert = AutoModel.from_pretrained(model_name)
        hidden_size = self.distilbert.config.hidden_size  # 768 for base
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.distilbert(input_ids=input_ids, attention_mask=attention_mask)
        cls_hidden = outputs.last_hidden_state[:, 0, :]   # [CLS] token
        cls_hidden = self.dropout(cls_hidden)
        logits = self.classifier(cls_hidden)
        return logits


def load_model(checkpoint_path: str = "v10_distilbert.pt"):
    """Load the V10 checkpoint and return (model, tokenizer, thresholds, device).

    Device-agnostic: uses CUDA if available, otherwise CPU. Hugging Face Spaces
    free tier is CPU-only, so map_location='cpu' is the safe default; we then
    move the model to the best available device after loading.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # map_location='cpu' lets us load a checkpoint saved on GPU onto a CPU box
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    tokenizer_name = checkpoint.get("tokenizer_name", "distilbert-base-uncased")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    model = DistilBertClassifier(model_name=tokenizer_name, num_labels=len(LABELS))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()  # disables dropout — essential for inference

    thresholds = checkpoint["best_thresholds"]
    # Coerce to a plain Python list of floats regardless of how it was saved
    if isinstance(thresholds, dict):
        thresholds = [float(thresholds[label]) for label in LABELS]
    else:
        thresholds = [float(t) for t in thresholds]

    return model, tokenizer, thresholds, device


@torch.no_grad()
def predict(text: str, model, tokenizer, thresholds, device, max_length: int = 128):
    """Run one comment through V10 and return per-label probs + binary predictions.

    Returns a list of dicts:
      [{label, prob, threshold, predicted}, ...]
    in the canonical LABELS order.
    """
    if not text or not text.strip():
        return [
            {"label": l, "prob": 0.0, "threshold": t, "predicted": False}
            for l, t in zip(LABELS, thresholds)
        ]

    encoded = tokenizer(
        text,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    logits = model(input_ids=input_ids, attention_mask=attention_mask)
    probs = torch.sigmoid(logits).squeeze(0).cpu().tolist()  # multi-label → sigmoid, not softmax

    return [
        {
            "label": label,
            "prob": float(prob),
            "threshold": float(threshold),
            "predicted": bool(prob >= threshold),
        }
        for label, prob, threshold in zip(LABELS, probs, thresholds)
    ]
