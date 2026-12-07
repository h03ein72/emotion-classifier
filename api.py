# A tiny web service around the trained model:
#   GET  /health   → "is the server alive and the model loaded?"
#   POST /predict  → send {"text": "..."} → get the emotion prediction
#
# Run with:  uvicorn api:app --reload
# ("api:app" means "the `app` object inside api.py")
# Interactive docs: http://127.0.0.1:8000/docs
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from predict import load_artifacts, predict

app = FastAPI(title="PyTorch Emotion Transformer", version="1.0.0")

# placeholders — the real objects are loaded once at startup below
model = vocab = labels = None


# The shape of a valid request. FastAPI automatically REJECTS bad input
# (missing "text", empty string, over 5000 chars) before our code runs.
class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


# Runs ONCE when the server starts. Loading weights takes seconds, so we
# load them a single time and reuse them for every request.
@app.on_event("startup")
def startup():
    global model, vocab, labels
    try:
        model, vocab, labels = load_artifacts()
    except FileNotFoundError as exc:
        # artifacts/ only exists after `python train.py` has been run
        raise RuntimeError("Model artifacts not found. Run `python train.py` first.") from exc


# Cheap check for monitoring: is the server running AND is the model loaded?
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict_endpoint(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    # the same predict() function the command line uses — one code path,
    # two ways to reach it
    return predict(request.text, model, vocab, labels)
