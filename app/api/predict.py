from fastapi import (
    APIRouter,
    Depends,
    HTTPException
)

from app.auth import get_api_key
from app.services.inference import predict_single

from app.schemas.requests import CommentRequest
from app.schemas.response import PredictionResponse

import logging

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/predict",
    tags=["Prediction"]
)


@router.post(
    "",
    response_model=PredictionResponse
)
def predict(
    request: CommentRequest,
    auth: str = Depends(get_api_key)
):
    try:
        return predict_single(
            request.text
        )

    except HTTPException:
        raise

    except Exception as e:

        logger.exception(
            "Prediction failed"
        )

        raise HTTPException(
            status_code=500,
            detail="Internal error"
        )