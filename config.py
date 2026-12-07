# ══════════════════════════════════════════════════════════════════════
# ALL SETTINGS LIVE IN THIS FILE — the control panel of the project.
# Want to experiment? Change a value here and run `python train.py` again.
# ══════════════════════════════════════════════════════════════════════

# ── The task: classify a sentence into one of these 6 emotions ──────────
# The model outputs a NUMBER (0-5); this list translates it to a name.
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]

# Two special "words" that always occupy reserved IDs:
PAD_TOKEN = "<pad>"   # ID 0 — fills the empty slots of short sentences
UNK_TOKEN = "<unk>"   # ID 1 — stands in for words the model has never seen

# ── Text processing ─────────────────────────────────────────────────────
MAX_LENGTH = 32    # sentences are cut/padded to exactly 32 word slots
MIN_FREQ = 2       # words seen fewer than 2 times are replaced by <unk>

# ── Model size (bigger = smarter but slower) ────────────────────────────
D_MODEL = 128      # every vector inside the model has 128 numbers
NUM_HEADS = 4      # attention runs 4 "views" in parallel (must divide D_MODEL)
NUM_LAYERS = 2     # how many Transformer blocks are stacked
DROPOUT = 0.2      # randomly blanks 20% of values during training

# ── Training ───────────────────────────────────────────────────────────
EPOCHS = 10           # full passes over the training data
BATCH_SIZE = 32        # sentences processed per learning step
LEARNING_RATE = 3e-4   # how big each weight adjustment is
PATIENCE = 3           # stop early if validation hasn't improved for 3 epochs
SEED = 42              # randomness anchor: same seed → same results
OUTPUT_DIR = "artifacts"   # where trained files are saved
