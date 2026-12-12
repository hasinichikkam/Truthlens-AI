from pydantic import BaseModel, Field
from typing import Optional, Literal


class NewsRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=20,
        max_length=10000
    )

    model: Literal["baseline", "transformer"] = "baseline"


class PredictionResponse(BaseModel):
    label: Literal["REAL", "FAKE"]
    confidence: float = Field(..., ge=0, le=100)
    explanation: Optional[str] = None
    model: str
    demo: bool = False