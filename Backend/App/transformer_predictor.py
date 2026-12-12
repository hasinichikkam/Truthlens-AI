"""
transformer_predictor.py - runs the fine-tuned DistilBERT model on one article.

torch and transformers are imported only inside functions, so the backend still
starts (and the baseline still works) if they are missing or the model fails to load.
"""
import importlib.util
import re
import threading
from pathlib import Path

# Backend/App/transformer_predictor.py -> parents[2] is the Truthlens_AI folder
TRANSFORMER_DIR = Path(__file__).resolve().parents[2] / "ml" / "saved_model" / "transformer"
MAX_LEN = 256      # same as training
MAX_CHARS = 1500   # same trimming as export_for_colab.py

_lock = threading.Lock()
_tokenizer = None
_model = None


def is_available() -> bool:
    """True if the model files exist and the libraries are installed. Loads nothing."""
    files_ok = (TRANSFORMER_DIR / "config.json").exists() and (TRANSFORMER_DIR / "model.safetensors").exists()
    libs_ok = all(importlib.util.find_spec(name) is not None for name in ("torch", "transformers"))
    return files_ok and libs_ok


def _load():
    global _tokenizer, _model
    if _model is not None:
        return
    with _lock:
        if _model is not None:
            return
        if not is_available():
            raise RuntimeError("Transformer model is not available (files or libraries missing).")
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(str(TRANSFORMER_DIR))
            model = AutoModelForSequenceClassification.from_pretrained(str(TRANSFORMER_DIR))
            model.eval()
        except Exception as error:
            raise RuntimeError(f"Could not load the transformer model: {error}") from error
        _tokenizer, _model = tokenizer, model


def predict_transformer(text: str) -> dict:
    _load()
    import torch

    # Same cleaning as the training data: collapse whitespace, keep the first 1,500 characters
    clean = re.sub(r"\s+", " ", text).strip()[:MAX_CHARS]
    enc = _tokenizer(clean, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(_model(**enc).logits, dim=-1)[0]

    index = int(probs.argmax())
    label = str(_model.config.id2label[index]).strip().upper()   # "REAL" or "FAKE", saved by Colab
    if label not in {"REAL", "FAKE"}:
        raise RuntimeError("The transformer returned an unexpected label.")
    return {
        "label": label,
        "confidence": round(float(probs[index]) * 100, 2),   # percent, same as the baseline
        "explanation": None,   # DistilBERT has no simple word weights
    }