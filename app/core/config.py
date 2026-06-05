import os
import logging
from dotenv import load_dotenv
load_dotenv()

API_KEY = os.getenv("API_KEY")

if not API_KEY:
    raise RuntimeError("API_KEY is required")

MAX_LENGTH = 256

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "./model_storage"
)

TOPIC_THRESHOLD = float(
    os.getenv(
        "TOPIC_THRESHOLD",
        "0.8"
    )
)

BASE_PATH = os.getenv("MODEL_PATH", "./model_storage")

PATH_MODEL_TOPIC = os.path.join(
    BASE_PATH,
    "car_topic"
)

PATH_MODEL_CAR = os.path.join(
    BASE_PATH,
    "car_sentiment"
)

TOPIC_MAPPING = {
    0: "others",
    1: "cars"
}

SENTIMENT_MAPPING = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger(__name__)