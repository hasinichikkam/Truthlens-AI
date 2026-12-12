from pathlib import Path

import joblib
import numpy as np


def _find_project_root() -> Path:
    """Walk up from this file until a folder that contains 'ml' is found."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "ml").is_dir():
            return parent
    return here.parent.parent


MODEL_PATH = _find_project_root() / "ml" / "saved_model" / "baseline_pipeline.joblib"
_pipeline = None


def load_model():
    """Load the trained scikit-learn pipeline once when first needed."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    if not MODEL_PATH.exists():
        return None

    try:
        _pipeline = joblib.load(MODEL_PATH)
    except Exception as exc:
        raise RuntimeError(
            "The model file exists but could not be loaded. Re-train it with "
            "'python ml/train_baseline.py' using the same Python environment as the backend."
        ) from exc
    return _pipeline


def explain_prediction(model, text: str, top_n: int = 5):
    """
    Which words and phrases pushed the result towards REAL or FAKE?

    For TF-IDF + Logistic Regression this is exact, not a guess:
    score of a word = its TF-IDF value in this text x its learned weight.
    Returns None if the model has a different structure.
    """
    try:
        tfidf = model.named_steps["tfidf"]
        clf = model.named_steps["clf"]
        vector = tfidf.transform([text])
        if vector.nnz == 0:
            return None

        names = tfidf.get_feature_names_out()
        columns = vector.indices
        scores = vector.data * clf.coef_[0][columns]
        order = np.argsort(scores)

        # Positive weights point towards classes_[1], negative towards classes_[0].
        low_class, high_class = str(clf.classes_[0]), str(clf.classes_[1])
        towards_low = [names[columns[i]] for i in order[:top_n] if scores[i] < 0]
        towards_high = [names[columns[i]] for i in order[::-1][:top_n] if scores[i] > 0]

        sentences = []
        if towards_high:
            sentences.append(f"Words and phrases that pushed towards {high_class}: {', '.join(towards_high)}.")
        if towards_low:
            sentences.append(f"Words and phrases that pushed towards {low_class}: {', '.join(towards_low)}.")
        if not sentences:
            return None
        sentences.append("These come from the model's learned word weights. They show writing patterns, not whether the claims are true.")
        return " ".join(sentences)
    except Exception:
        return None  # an explanation is optional; never break the prediction


def predict_news(text: str) -> dict:
    model = load_model()
    if model is None:
        raise RuntimeError(
            "The ML model has not been trained yet. Add True.csv and Fake.csv to "
            "ml/data/raw and run 'python ml/train_baseline.py' from the project root."
        )

    predicted_label = str(model.predict([text])[0]).strip().upper()
    if predicted_label not in {"REAL", "FAKE"}:
        raise RuntimeError(
            "The model returned an unexpected label. Dataset labels must be REAL or FAKE."
        )

    confidence = 0.0
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([text])[0]
        confidence = float(max(probabilities)) * 100.0

    return {
        "label": predicted_label,
        "confidence": round(confidence, 2),
        "explanation": explain_prediction(model, text),
        "model": "baseline",
        "demo": False,
    }