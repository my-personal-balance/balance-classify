from pydantic import BaseModel
from src.predict import classify

from fastapi import APIRouter, Query

router = APIRouter()


class ClassifyRequest(BaseModel):
    text: str


class ClassifyResponse(BaseModel):
    category: str
    confidence_level: float


@router.get("/classify")
def classify_text_get(request: ClassifyRequest = Query(...)):
    """Classifies a transaction description and returns its predicted category and confidence level."""
    result = classify(request.text)
    return result


@router.post("/classify", response_model=ClassifyResponse)
def classify_text(request: ClassifyRequest):
    """Classifies a transaction description and returns its predicted category and confidence level."""
    result = classify(request.text)
    return result
