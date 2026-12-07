import torch
import torch.nn as nn

from config import D_MODEL, NUM_HEADS, NUM_LAYERS, DROPOUT, MAX_LENGTH


# ══════════════════════════════════════════════════════════════════════
# THE MODEL — a 4-stage assembly line:
#
#   word IDs ──→  vectors  ──→  words look at each other  ──→  6 scores
#             (embeddings)        (Transformer encoder)      (classifier)
#
# __init__ BUILDS the stages once; forward() RUNS them on each batch.
# ══════════════════════════════════════════════════════════════════════
class EmotionTransformer(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        # STAGE 1 — word ID → vector. A lookup table with one learned
        # D_MODEL-number vector per word. Starts random; training pulls
        # words used in similar contexts closer together.
        self.token_embedding = nn.Embedding(vocab_size, D_MODEL, padding_idx=0)

        # Position → vector. Attention alone can't tell word order apart
        # ("dog bites man" vs "man bites dog"), so each slot number also
        # gets a learned vector, added on top of the word vector.
        self.position_embedding = nn.Embedding(MAX_LENGTH, D_MODEL)

        # Dropout randomly blanks values while training — the model then
        # can't rely on any single value, which prevents memorization.
        self.embedding_dropout = nn.Dropout(DROPOUT)

        # STAGE 2 — self-attention. Each word looks at every other word
        # and pulls in context ("happy" means something different after
        # seeing "not"). One block = attention + a small per-word neural
        # net; NUM_LAYERS blocks are stacked, each refining the last.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=NUM_HEADS,
            dim_feedforward=D_MODEL * 2,
            dropout=DROPOUT,
            batch_first=True,   # tensor shape: (batch, words, D_MODEL)
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=NUM_LAYERS, enable_nested_tensor=False
        )

        # STAGE 4 — sentence vector → 6 raw scores ("logits").
        # The highest score is the predicted emotion.
        self.classifier = nn.Sequential(
            nn.LayerNorm(D_MODEL),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, 6),
        )

    def forward(self, input_ids):
        # input_ids shape: (batch, MAX_LENGTH) — a batch of ID sequences

        # <pad> slots hold ID 0, so the mask is simply "where is the ID 0?"
        # True marks the fake slots that attention and pooling must ignore.
        padding_mask = input_ids.eq(0)

        # STAGE 1: IDs become vectors, each combined with its slot vector.
        # positions = [0, 1, 2, ..., MAX_LENGTH-1]
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.embedding_dropout(x)

        # STAGE 2: every word absorbs context from every other word.
        x = self.encoder(x, src_key_padding_mask=padding_mask)

        # STAGE 3: collapse the sentence into ONE vector by averaging the
        # word vectors — only the real words, never the <pad> slots:
        #   valid = 1.0 for real words, 0.0 for padding
        valid = (~padding_mask).unsqueeze(-1).to(x.dtype)
        pooled = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

        # STAGE 4: the sentence vector becomes 6 raw scores.
        # (Raw scores, not probabilities — softmax is applied at prediction.)
        return self.classifier(pooled)
