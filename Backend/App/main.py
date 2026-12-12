import logging
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import NewsRequest, PredictionResponse
from .predictor import predict_news, MODEL_PATH

# The transformer part needs heavy libraries (torch, transformers). If they are not
# installed, for example on a small free server, the app still starts and the
# baseline model keeps working.
try:
    from .transformer_predictor import is_available as transformer_available, predict_transformer
except Exception:
    def transformer_available():
        return False

    def predict_transformer(text):
        raise RuntimeError("The transformer model is not available on this server.")

logger = logging.getLogger("truthlens")

# Extra website addresses allowed to call this API, for example your deployed frontend.
# Set on the server as:  FRONTEND_ORIGINS=https://your-site.onrender.com
FRONTEND_ORIGINS = [o.strip().rstrip("/") for o in os.getenv("FRONTEND_ORIGINS", "").split(",") if o.strip()]

app = FastAPI(
    title="TruthLens AI",
    description="AI-Powered Fake News Detection System",
    version="1.0.0"
)


# Frontend and backend connection (VS Code Live Server addresses).
# The regex line also allows Live Server if it picks a different local port.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5501",
        "http://localhost:5501",
        *FRONTEND_ORIGINS
    ],
    allow_origin_regex=r"http://(127\.0\.0\.1|localhost):[0-9]+",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"]
)


@app.get("/")
def home():
    return {
        "message": "Welcome to TruthLens AI Backend",
        "status": "running"
    }


@app.get("/health")
def health():
    baseline_ready = MODEL_PATH.exists()
    try:
        transformer_ready = bool(transformer_available())
    except Exception:
        transformer_ready = False
    return {
        "status": "healthy",
        "model_trained": baseline_ready,
        # The frontend can use this to offer only the models that really exist.
        "available_models": {
            "baseline": baseline_ready,
            "transformer": transformer_ready
        }
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: NewsRequest):

    if request.model == "transformer":
        try:
            result = predict_transformer(request.text)
            return PredictionResponse(
                label=result["label"],
                confidence=result["confidence"],
                explanation=None,
                model="transformer",
                demo=False
            )
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error))
        except Exception:
            logger.exception("Transformer prediction failed")
            raise HTTPException(
                status_code=500,
                detail="Transformer prediction failed. Check the backend terminal for details."
            )

    try:
        result = predict_news(request.text)

        return PredictionResponse(
            label=result["label"],
            confidence=result["confidence"],
            explanation=result.get("explanation"),
            model="baseline",
            demo=False
        )

    except RuntimeError as error:
        # predictor.py raises RuntimeError when the model is missing or cannot be loaded.
        raise HTTPException(
            status_code=503,
            detail=str(error)
        )

    except Exception:
        # Full details go to the terminal only, not to the browser.
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the backend terminal for details."
        )