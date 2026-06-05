from fastapi import FastAPI
from contextlib import asynccontextmanager

from app.api.predict import router as predict_router
from app.services.model_loader import load_models


@asynccontextmanager
async def lifespan(app: FastAPI):

    load_models()

    yield


app = FastAPI(
    title="Social Listening API",
    lifespan=lifespan
)

app.include_router(
    predict_router
)