from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.health import router as health_router
from app.api.ml import router as ml_router
from app.api.openai import router as openai_router

app = FastAPI(
    title="Diploma ML Service",
    description="Local FastAPI backend: OpenAI-compatible chat via Ollama and a LightGBM classifier.",
    version="0.1.0",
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
