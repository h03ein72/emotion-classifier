import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    LABELS, OUTPUT_DIR, EPOCHS, BATCH_SIZE, LEARNING_RATE, PATIENCE, SEED,
)
from dataset import build_vocab, EmotionDataset, load_emotion_dataset
from model import EmotionTransformer
from utils import set_seed, evaluate, save_json


# ══════════════════════════════════════════════════════════════════════
# TRAINING = repeat this until the model is good:
#   show a batch of sentences → measure how wrong it is → nudge every
#   weight slightly in the direction that reduces the error
#
# All settings (epochs, sizes, ...) come from config.py.
# ══════════════════════════════════════════════════════════════════════
def main():
    set_seed(SEED)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    # use the GPU if there is one, otherwise the CPU (same code either way)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── PHASE 1: DATA ───────────────────────────────────────────────────
    train_rows, val_rows, test_rows = load_emotion_dataset()

    # Build the vocabulary from TRAINING sentences only — never from
    # validation/test (that would leak exam answers into the study material).
    vocab = build_vocab(train_rows["text"])
    print(f"Vocabulary size: {len(vocab)}")

    # Save the vocab: predict.py must use the EXACT same word→ID mapping,
    # otherwise every word would point at the wrong learned vector.
    with open(output_dir / "vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    train_loader = DataLoader(
        EmotionDataset(train_rows, vocab), batch_size=BATCH_SIZE, shuffle=True,
    )
    val_loader = DataLoader(EmotionDataset(val_rows, vocab), batch_size=BATCH_SIZE)
    test_loader = DataLoader(EmotionDataset(test_rows, vocab), batch_size=BATCH_SIZE)

    # ── PHASE 2: MODEL + LEARNING MACHINERY ─────────────────────────────
    model = EmotionTransformer(vocab_size=len(vocab)).to(device)

    # the optimizer decides HOW weights change after each batch
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    # the loss answers: "how little probability did the model give the
    # CORRECT emotion?" — lower is better
    criterion = torch.nn.CrossEntropyLoss()

    best_val_f1 = -1.0               # best validation score so far
    epochs_without_improvement = 0  # counter for early stopping
    history = []                     # stats saved to training_history.json

    # ── PHASE 3: THE TRAINING LOOP ───────────────────────────────────────
    # One EPOCH = one full pass over all 16,000 training sentences.
    for epoch in range(1, EPOCHS + 1):
        model.train()                # training mode: dropout ON
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        # One BATCH = BATCH_SIZE sentences → one weight update.
        # These 5 steps are THE PyTorch training loop:
        for input_ids, labels in progress:
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)   # 1. forget old gradients
            logits = model(input_ids)               # 2. predict
            loss = criterion(logits, labels)         # 3. score the prediction
            loss.backward()                         # 4. compute how each weight
                                                    #    should change
            # if gradients get dangerously large (common with transformers),
            # rescale them to a safe size — keeps training stable
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()                        # 5. apply the changes

            running_loss += loss.item() * labels.size(0)
            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / len(train_rows)

        # ── PHASE 4: VALIDATION — grade on sentences it never trained on ──
        val_metrics = evaluate(model, val_loader, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        })
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_acc={val_metrics['accuracy']:.4f} "
            f"val_macro_f1={val_metrics['macro_f1']:.4f}"
        )

        # Keep only the BEST model, not the last one. Why? Late in training
        # the model can memorize the training set and get WORSE on new text.
        # The validation set is the referee: save whenever it gives a new
        # high score.
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),  # all learned numbers
                    "vocab_size": len(vocab),
                    "labels": LABELS,
                },
                output_dir / "best_model.pt",
            )
        # Early stopping: if validation hasn't improved for PATIENCE epochs
        # in a row, more training would only memorize — stop and keep the best.
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print("Early stopping: validation macro F1 did not improve.")
                break

    save_json(history, output_dir / "training_history.json")

    # ── PHASE 5: FINAL EXAM — the test set, used exactly once ───────────
    # Reload the best saved model, then score it on sentences it has NEVER
    # seen. This number is the honest performance claim.
    checkpoint = torch.load(output_dir / "best_model.pt", map_location=device, weights_only=False)
    best_model = EmotionTransformer(vocab_size=checkpoint["vocab_size"]).to(device)
    best_model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(best_model, test_loader, device)
    save_json(test_metrics, output_dir / "metrics.json")

    print("\nTest results")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Macro F1: {test_metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
