import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.health import router as health_router
from app.api.ml import router as ml_router
from app.api.openai import router as openai_router
from app.services import ml_pipeline

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if ml_pipeline.dataset_exists() and not ml_pipeline.model_exists():
        try:
            report = ml_pipeline.train_from_dataset()
            logger.info(
                "LightGBM trained on %s rows, validation MAE %s",
                report["samples"],
                report["validation_mae"],
            )
        except ml_pipeline.DatasetNotFoundError:
            logger.warning("Fare dataset is missing, forecast will fail until it is added.")
    yield


app = FastAPI(
    title="Diploma ML Service",
    description="Local FastAPI backend: OpenAI-compatible chat via Ollama and a LightGBM fare model.",
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(openai_router)
app.include_router(ml_router)
