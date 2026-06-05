from pydantic import BaseModel


class PredictionResponse(BaseModel):

    comment: str
    detected_topic: str
    sentiment: str
    confidence: float