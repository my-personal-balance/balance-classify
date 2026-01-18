from pydantic import BaseModel
from src.trainning.predict import classify, pre_load

from fastapi import APIRouter, Query

router = APIRouter()


class ClassifyRequest(BaseModel):
    text: str


class ClassifyResponse(BaseModel):
    category: str
    confidence_level: float


@router.post("/{user_id}/classify/pre-load")
def post_pre_load(user_id: str):
    """Pre-loads the model for a specific user."""
    pre_load(int(user_id))
    return {"message": "Model pre-loaded successfully."}


@router.post("/{user_id}/classify")
def classify_text(user_id: str, request: ClassifyRequest):
    """Classifies a transaction description and returns its predicted category and confidence level."""
    result = classify(int(user_id), request.text)
    return result
