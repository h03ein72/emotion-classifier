# Emotion Classifier — a Transformer built from scratch in PyTorch

This project reads an English sentence and tells you which of **6 emotions**
it expresses — sadness, joy, love, anger, fear or surprise.

There are no pretrained weights and no magic libraries doing the thinking:
you build the vocabulary, the embeddings, the Transformer and the training
loop yourself, and watch the model go from random guessing (~40% after one
epoch) to ~87% accuracy on sentences it has never seen.

It is deliberately small so you can read every line and understand it.

## Quick start

```powershell
# 1. activate the project's Python environment (Windows PowerShell)
.venv\Scripts\Activate.ps1

# 2. train the model (a few minutes on CPU; downloads the dataset once)
python train.py

# 3. type sentences and see the model classify them
python predict.py
```

> Getting `ModuleNotFoundError`? You are using the system Python instead of
> the project environment. Activate `.venv` first (step 1), or call it
> directly: `.venv\Scripts\python.exe train.py`.

Optional — serve predictions over HTTP:

```bash
uvicorn api:app --reload    # then open http://127.0.0.1:8000/docs
```

## How it works: the journey of one sentence

```
"I am SO excited!"
        │  tokenize + vocabulary lookup            (dataset.py)
        ▼
[2, 24, 15, 268, 1, 0, 0, ...]        word IDs, padded to 32 slots
        │  embeddings + attention + pooling       (model.py)
        ▼
[0.001, 0.94, 0.003, 0.001, 0.004, 0.000]         6 probabilities
        │  highest wins
        ▼
"joy"
```

Training (`train.py`) repeats one simple cycle thousands of times:

> show 32 sentences → measure how wrong the model is → nudge every weight
> slightly in the direction that reduces the error

After each full pass ("epoch") the model is graded on a validation set, and
only the best version is kept. The test set is used exactly once at the end
to report the honest final score.

## The files

| File | Job | Read it to learn |
|---|---|---|
| `config.py` | every setting in one place | what you can tweak |
| `dataset.py` | sentences → numbers | tokenizing, vocabularies, padding |
| `model.py` | the neural network | embeddings, attention, pooling |
| `train.py` | the learning loop | loss, backprop, early stopping |
| `utils.py` | grading helpers | accuracy, F1, reproducibility |
| `predict.py` | classify new sentences | loading a model, inference |
| `api.py` | predictions over HTTP | serving a model as a web API |

Training writes its results to `artifacts/`: `best_model.pt` (weights),
`vocab.json` (word→ID map), `training_history.json` (per-epoch stats) and
`metrics.json` (final test scores).

## Beginner advice

**Read the code in this order:** `config.py` → `dataset.py` → `model.py` →
`train.py`. Each file assumes you've read the ones before it. The comments
explain *why*, not just *what* — they are the tutorial.

**Experiment by editing `config.py`, not the code.** Change one value,
retrain, and compare the new `metrics.json` with the old one:

- `EPOCHS = 15` — train longer (if validation was still improving at the end
  of your last run, this usually helps)
- `NUM_LAYERS = 3` or `D_MODEL = 256` — a bigger model (slower, sometimes smarter)
- `DROPOUT = 0.3` — stronger anti-memorization (try if training loss is much
  lower than validation loss)
- `BATCH_SIZE = 16` — if you run out of memory

Change **one thing at a time**, or you won't know what caused the difference.

**How to get more accurate predictions** (in increasing order of effort):

1. Train for more epochs and keep the best checkpoint (already built in).
2. Grow the model via `config.py`.
3. Give rare emotions more weight in the loss — "surprise" and "love" have
   few examples and score worst (check `metrics.json` per-emotion F1).
4. Use a subword tokenizer so unknown/misspelled words aren't lost.
5. Start from a *pretrained* model (e.g. DistilBERT) and fine-tune it on
   this dataset — the standard real-world approach, usually ~93%+ macro-F1.

**Sanity checks while learning:**

- After training, open `artifacts/training_history.json`: `val_macro_f1`
  should rise epoch by epoch. If it plateaus or falls while `train_loss`
  keeps dropping, the model has started memorizing — that's what early
  stopping protects you from.
- `python predict.py` and try negation ("i am not happy"), intensifiers
  ("i am SO happy") and nonsense ("asdf qwerty") to feel how the model
  behaves at and outside its comfort zone.

## The 6 emotions

| ID | Emotion |
|---:|---|
| 0 | sadness |
| 1 | joy |
| 2 | love |
| 3 | anger |
| 4 | fear |
| 5 | surprise |

## Limitations

- The tokenizer is intentionally simple (lowercase words + punctuation).
- The model is trained from scratch on ~16k sentences — it will not match
  pretrained models, and that gap is the point of the exercise.
- It classifies English text into these 6 emotions only.
