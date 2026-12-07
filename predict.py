import json

import torch

from config import OUTPUT_DIR
from dataset import encode_text
from model import EmotionTransformer


def load_artifacts(artifact_dir=OUTPUT_DIR):
    """Rebuild the trained model from the files train.py saved:
    best_model.pt (the learned weights) and vocab.json (the word→ID map)."""
    checkpoint = torch.load(
        f"{artifact_dir}/best_model.pt",
        map_location="cpu",      # load onto the CPU even if trained on GPU
        weights_only=False,     # the file holds settings too, not just weights
    )
    with open(f"{artifact_dir}/vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)

    # build an empty model with the same architecture as in training,
    # then copy the saved learned weights into it
    model = EmotionTransformer(vocab_size=checkpoint["vocab_size"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()   # prediction mode: dropout OFF → same input, same output
    return model, vocab, checkpoint["labels"]


def predict(text, model, vocab, labels):
    """Classify one sentence: text → IDs → model → probabilities → emotion."""
    # the SAME text→IDs pipeline used in training, so the model sees
    # numbers it recognizes
    input_ids = torch.tensor([encode_text(text, vocab)], dtype=torch.long)

    with torch.no_grad():   # prediction never learns; skip gradient tracking
        logits = model(input_ids)                     # 6 raw scores
        # softmax turns raw scores into probabilities that sum to 1.0
        probabilities = torch.softmax(logits, dim=1)[0]

    best = int(probabilities.argmax())   # highest probability wins
    return {
        "text": text,
        "emotion": labels[best],                     # e.g. "joy"
        "confidence": float(probabilities[best]),    # e.g. 0.94
        "probabilities": {labels[i]: float(probabilities[i]) for i in range(len(labels))},
    }


def main():
    # load the model ONCE, then classify as many sentences as you like
    model, vocab, labels = load_artifacts()

    print("Type a sentence to classify it (or 'exit' to quit).")
    while True:
        text = input("> ").strip()
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        print(json.dumps(
            predict(text, model, vocab, labels),
            indent=2,
            ensure_ascii=False,
        ))


if __name__ == "__main__":
    main()
