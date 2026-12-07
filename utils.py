import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score

from config import LABELS


def set_seed(seed):
    """Make training reproducible: the same seed gives the same results
    by fixing every source of randomness (weight init, dropout, shuffling)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(model, loader, device):
    """Grade the model on a dataset WITHOUT teaching it anything.

    Returns:
      loss      — confidence-weighted error (low = confidently right)
      accuracy  — fraction of exactly-correct predictions
      macro_f1  — per-emotion F1 averaged equally. The main metric: it
                  exposes weakness on rare emotions (e.g. "surprise"),
                  which plain accuracy would hide.
    """
    model.eval()                  # evaluation mode: dropout OFF
    all_preds, all_labels = [], []
    total_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss()

    with torch.no_grad():         # no learning here → skip gradient tracking
        for input_ids, labels in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            logits = model(input_ids)
            # × batch size, so the final division is a true average
            # even when the last batch is smaller than BATCH_SIZE
            total_loss += criterion(logits, labels).item() * labels.size(0)

            # argmax = the emotion with the highest score
            all_preds.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    return {
        "loss": total_loss / max(len(all_labels), 1),
        "accuracy": accuracy_score(all_labels, all_preds),
        "macro_f1": f1_score(all_labels, all_preds, average="macro"),
        # per-emotion precision / recall / F1 breakdown
        "report": classification_report(
            all_labels, all_preds,
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }


def save_json(data, path):
    """Save a Python object as a readable JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
