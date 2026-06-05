import os
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from app.core.config import logger

BASE_PATH = os.getenv("MODEL_PATH", "./model_storage")


PATH_MODEL_TOPIC = os.path.join(
    BASE_PATH,
    "car_topic"
)

PATH_MODEL_CAR = os.path.join(
    BASE_PATH,
    "car_sentiment"
)

tokenizer = None
model_topic = None
model_car = None
device = None


def load_models():

    global tokenizer
    global model_topic
    global model_car

    logger.info("Loading models...")

    tokenizer = AutoTokenizer.from_pretrained(
        "vinai/phobert-base-v2",
        use_fast=False
    )

    model_topic = (
        AutoModelForSequenceClassification
        .from_pretrained(PATH_MODEL_TOPIC)
        .to(device)
    )

    model_car = (
        AutoModelForSequenceClassification
        .from_pretrained(PATH_MODEL_CAR)
        .to(device)
    )

    model_topic.eval()
    model_car.eval()

    logger.info(
        f"Models loaded on {device}"
    )