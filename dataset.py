import re
from collections import Counter

import torch
from torch.utils.data import Dataset
from datasets import load_dataset

from config import PAD_TOKEN, UNK_TOKEN, MAX_LENGTH, MIN_FREQ


# ══════════════════════════════════════════════════════════════════════
# This file turns human sentences into numbers the model can do math with:
#
#   "I am SO excited!"  →  ["i", "am", "so", "excited", "!"]   (tokenize)
#                       →  [2, 24, 15, 268, 1, 0, 0, ...]      (encode)
# ══════════════════════════════════════════════════════════════════════


def tokenize(text):
    """Split a sentence into words and punctuation, all lowercase."""
    # \w+      → a run of letters/digits (matches "excited")
    # [^\w\s]  → a single punctuation mark (matches "!")
    return re.findall(r"\w+|[^\w\s]", str(text).lower())


def build_vocab(texts):
    """Build the {word: ID} dictionary from the training sentences."""
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text))

    # IDs 0 and 1 are reserved for the special tokens. Real words start at 2,
    # most frequent first (so "i"=2, "feel"=3, "and"=4, ...).
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for word, count in counts.most_common():
        if count < MIN_FREQ:            # rare words (typos, one-offs) are
            break                       # skipped — they're mostly noise
        vocab[word] = len(vocab)
    return vocab


def encode_text(text, vocab):
    """Turn one sentence into exactly MAX_LENGTH integer IDs."""
    tokens = tokenize(text)[:MAX_LENGTH]                  # cut long sentences
    # unknown words are not an error — they become the <unk> ID (1)
    ids = [vocab.get(token, 1) for token in tokens] or [1]
    # pad short sentences with the <pad> ID (0) up to MAX_LENGTH,
    # so every sentence has the same size and can be stacked into batches
    return ids + [0] * (MAX_LENGTH - len(ids))


class EmotionDataset(Dataset):
    """A box of (sentence IDs, emotion number) pairs that PyTorch can
    iterate over in batches. DataLoader needs only __len__ and __getitem__."""

    def __init__(self, rows, vocab):
        self.items = [
            (torch.tensor(encode_text(row["text"], vocab)), int(row["label"]))
            for row in rows
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def load_emotion_dataset():
    """Download the Emotion dataset (cached locally after the first run).

    Three separate splits, kept strictly apart:
      train      (16,000) → the model LEARNS from these
      validation ( 2,000) → grades progress DURING training (best model kept)
      test      ( 2,000)  → final exam, used exactly once at the very end
    """
    dataset = load_dataset("dair-ai/emotion")
    return dataset["train"], dataset["validation"], dataset["test"]
