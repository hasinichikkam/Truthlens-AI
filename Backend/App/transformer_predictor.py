"""
transformer_predictor.py - runs the fine-tuned DistilBERT model on one article.

torch and transformers are imported only when they are needed, so the rest of the
backend still starts and works on a machine that does not have them installed.

Where the model comes from:
  1. the local folder  ml/saved_model/transformer  if it exists, otherwise
  2. the Hugging Face repo named in the TRANSFORMER_REPO environment variable (optional).
"""
import os
import threading
from importlib.util import find_spec
from pathlib import Path


def _find_project_root() -> Path:
    """Walk up from this file until a folder that contains 'ml' is found."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "ml").is_dir():
            return parent
    return here.parent.parent


MODEL_DIR = _find_project_root() / "ml" / "saved_model" / "transformer"
MAX_LEN = 256  # the same length the model was trained with

_model = None
_tokenizer = None
_device = None
_lock = threading.Lock()


def _model_source():
    """Local folder if it holds the model, else the optional Hugging Face repo, else None."""
    if (MODEL_DIR / "config.json").exists() and (MODEL_DIR / "model.safetensors").exists():
        return str(MODEL_DIR)
    repo = os.getenv("TRANSFORMER_REPO", "").strip()
    return repo or None


def is_available() -> bool:
    """True only if a model source exists AND torch and transformers are installed."""
    libs_ok = find_spec("torch") is not None and find_spec("transformers") is not None
    return libs_ok and _model_source() is not None


def _load():
    """Load the model once, the first time it is needed."""
    global _model, _tokenizer, _device
    with _lock:
        if _model is not None:
            return
        if not is_available():
            raise RuntimeError("The transformer model is not available on this server.")
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            source = _model_source()
            _tokenizer = AutoTokenizer.from_pretrained(source)
            model = AutoModelForSequenceClassification.from_pretrained(source)
            model.eval()
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(_device)
            _model = model
        except Exception as exc:
            raise RuntimeError(
                "The transformer model could not be loaded. "
                "Check that torch and transformers are installed in the backend environment."
            ) from exc


def predict_transformer(text: str) -> dict:
    """Return the label and the real softmax confidence (0-100) of the DistilBERT model."""
    _load()
    import torch

    encoded = _tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    # DistilBERT accepts only these two inputs. Some tokenizers also return token_type_ids,
    # which makes the model raise a TypeError, so we pass only what it understands.
    inputs = {name: tensor.to(_device) for name, tensor in encoded.items()
              if name in ("input_ids", "attention_mask")}

    with torch.no_grad():
        probabilities = torch.softmax(_model(**inputs).logits.float(), dim=-1)[0].cpu().numpy()

    index = int(probabilities.argmax())
    label = str(_model.config.id2label[index]).strip().upper()
    if label not in {"REAL", "FAKE"}:
        raise RuntimeError("The transformer model returned an unexpected label.")
    return {"label": label, "confidence": round(float(probabilities[index]) * 100.0, 2)}