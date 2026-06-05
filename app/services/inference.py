from pydantic import BaseModel, Field
from app.services import model_loader
from fastapi import HTTPException
from app.utils import clean_text
from app.core.config import MAX_LENGTH, TOPIC_THRESHOLD, TOPIC_MAPPING, SENTIMENT_MAPPING
import torch.nn.functional as F
import torch


class PredictionResponse(BaseModel):
    comment: str
    detected_topic: str
    sentiment: str
    confidence: float

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def predict_single(
        text: str
) -> PredictionResponse:

    if model_loader.model_topic is None:
        raise HTTPException(
            status_code=503,
            detail="Model unavailable"
        )

    clean_txt = clean_text.clean_input_text(text)

    if not clean_txt:
        raise HTTPException(
            status_code=400,
            detail="Empty content"
        )

    inputs = model_loader.tokenizer(
        clean_txt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }

    # ---------------------------------
    # TOPIC
    # ---------------------------------

    with torch.no_grad():

        topic_outputs = model_loader.model_topic(
            **inputs
        )

        topic_probs = F.softmax(
            topic_outputs.logits,
            dim=1
        )

    topic_probs = (
        topic_probs
        .cpu()
        .numpy()[0]
    )

    topic_idx = int(
        topic_probs.argmax()
    )

    topic_name = TOPIC_MAPPING[
        topic_idx
    ]

    topic_score = float(
        topic_probs[topic_idx]
    )

    # ---------------------------------
    # ROUTING
    # ---------------------------------

    if (
        topic_name != "cars"
        or topic_score < TOPIC_THRESHOLD
    ):

        return PredictionResponse(
            comment=clean_txt,
            detected_topic="Ngành khác",
            sentiment="Neutral",
            confidence=round(
                topic_score * 100,
                2
            )
        )

    # ---------------------------------
    # SENTIMENT
    # ---------------------------------

    with torch.no_grad():

        sent_outputs = model_loader.model_car(
            **inputs
        )

        sent_probs = F.softmax(
            sent_outputs.logits,
            dim=1
        )

    sent_probs = (
        sent_probs
        .cpu()
        .numpy()[0]
    )

    sent_idx = int(
        sent_probs.argmax()
    )

    return PredictionResponse(
        comment=clean_txt,
        detected_topic="Ô tô",
        sentiment=SENTIMENT_MAPPING[
            sent_idx
        ],
        confidence=round(
            float(
                sent_probs[sent_idx]
            ) * 100,
            2
        )
    )