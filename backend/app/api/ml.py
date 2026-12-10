from datetime import date
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services import ml_pipeline
from app.services.ollama_client import OllamaError, ollama_client

router = APIRouter(prefix="/api/v1", tags=["ml"])


class ForecastRequest(BaseModel):
    from_: str = Field(alias="from", min_length=3, max_length=8)
    to: str = Field(min_length=3, max_length=8)
    date: date

    model_config = {"populate_by_name": True}


@router.post("/train")
def train() -> dict:
    try:
        return ml_pipeline.train_from_dataset()
    except ml_pipeline.DatasetNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/forecast")
def forecast(body: ForecastRequest) -> dict:
    try:
        return ml_pipeline.forecast(body.from_, body.to, body.date)
    except ml_pipeline.UnknownRouteError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ml_pipeline.DatasetNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/ml/status")
def ml_status() -> dict:
    summary = ml_pipeline.dataset_summary()
    return {
        "trained": ml_pipeline.model_exists(),
        "target": "target_price_7d",
        "feature_names": list(ml_pipeline.FEATURE_NAMES),
        "path": str(ml_pipeline.resolve_model_path()),
        "dataset": summary,
    }


@router.get("/capabilities")
async def capabilities() -> dict[str, Any]:
    trained = ml_pipeline.model_exists()
    summary = ml_pipeline.dataset_summary()
    data: list[dict[str, Any]] = [
        {
            "id": "lightgbm",
            "object": "model",
            "type": "regressor",
            "owned_by": "backend",
            "ready": trained,
            "task": "fare_forecast_7d",
            "target": "target_price_7d",
            "n_features": len(ml_pipeline.FEATURE_NAMES),
            "feature_names": list(ml_pipeline.FEATURE_NAMES),
            "dataset_rows": summary["rows"],
            "routes": summary["routes"],
            "path": str(ml_pipeline.resolve_model_path()),
            "endpoints": {
                "status": "/api/v1/ml/status",
                "train": "/api/v1/train",
                "forecast": "/api/v1/forecast",
            },
        }
    ]

    ollama_status = "ok"
    try:
        models = await ollama_client.list_models()
    except OllamaError:
        ollama_status = "unavailable"
        models = []

    for item in models:
        name = item.get("model") or item.get("name")
        if not name:
            continue
        details = item.get("details") or {}
        data.append(
            {
                "id": name,
                "object": "model",
                "type": "llm",
                "owned_by": "ollama",
                "ready": True,
                "family": details.get("family"),
                "parameter_size": details.get("parameter_size"),
                "quantization": details.get("quantization_level"),
                "size_bytes": item.get("size"),
                "endpoints": {
                    "chat": "/v1/chat/completions",
                    "openai_models": "/v1/models",
                },
            }
        )

    return {
        "object": "list",
        "ollama": ollama_status,
        "data": data,
    }
