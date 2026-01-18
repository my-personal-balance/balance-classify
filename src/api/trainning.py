from src.trainning import start_trainning

from fastapi import APIRouter, Query
from pydantic import BaseModel

router = APIRouter()


class TrainningRequest(BaseModel):
    url: str


@router.post("/{user_id}/trainning")
def trainning(user_id: str, request: TrainningRequest):
    """Classifies a transaction description and returns its predicted category and confidence level."""
    start_trainning(int(user_id), request.url)
    return {"message": "Trainning finished"}, 201
