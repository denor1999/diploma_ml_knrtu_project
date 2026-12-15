import logging
import threading
from datetime import date as DateType
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services import broker, ml_pipeline
from app.services.broker import BrokerUnavailable
from app.services.ollama_client import OllamaError, ollama_client

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["ml"])


class ForecastRequest(BaseModel):
    from_: str = Field(alias="from", min_length=3, max_length=8)
    to: str = Field(min_length=3, max_length=8)
    date: DateType

    model_config = {"populate_by_name": True}


@router.post("/train")
def train() -> dict:
    try:
        return ml_pipeline.train_from_dataset()
    except ml_pipeline.DatasetNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


class ObservationRequest(BaseModel):
    from_: str = Field(alias="from", min_length=3, max_length=8)
    to: str = Field(min_length=3, max_length=8)
    date: DateType
    collected_on: DateType
    current_price: float = Field(gt=0)

    model_config = {"populate_by_name": True}

@router.post("/forecast")
def forecast(body: ForecastRequest) -> dict:
    try:
        quote = ml_pipeline.forecast(body.from_, body.to, body.date)
    except ml_pipeline.InvalidDepartureDateError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ml_pipeline.UnknownRouteError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ml_pipeline.DatasetNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    event = quote.pop("_event", None)
    if event is not None:
        threading.Thread(target=_publish_quietly, args=(event,), daemon=True).start()
    return quote


@router.post("/observations", status_code=202)
def observe(body: ObservationRequest) -> dict:
    payload = {
        "type": "observation",
        "origin": body.from_,
        "dest": body.to,
        "departure_date": body.date.isoformat(),
        "collected_on": body.collected_on.isoformat(),
        "current_price": body.current_price,
    }
    try:
        broker.publish(payload)
    except BrokerUnavailable as exc:
        raise HTTPException(status_code=503, detail="Очередь дообучения недоступна.") from exc
    return {"queued": True}


def _publish_quietly(payload: dict) -> None:
    try:
        broker.publish(payload)
    except BrokerUnavailable:
        logger.warning("Forecast was served, but the training queue is unavailable.")

@router.get("/ml/status")
def ml_status() -> dict:
    summary = ml_pipeline.dataset_summary()
    return {
        "trained": ml_pipeline.model_exists(),
        "target": ml_pipeline.TARGET_COLUMN,
        "horizon_days": ml_pipeline.FORECAST_HORIZON_DAYS,
        "feature_names": list(ml_pipeline.FEATURE_NAMES),
        "path": str(ml_pipeline.resolve_model_path()),
        "dataset": summary,
    }


@router.get("/capabilities")
async def capabilities() -> dict[str, Any]:
    trained = ml_pipeline.model_exists()
    summary = ml_pipeline.dataset_summary()
    horizon = ml_pipeline.FORECAST_HORIZON_DAYS
    data: list[dict[str, Any]] = [
        {
            "id": "lightgbm",
            "object": "model",
            "type": "regressor",
            "owned_by": "backend",
            "ready": trained,
            "task": f"fare_forecast_{horizon}d",
            "target": ml_pipeline.TARGET_COLUMN,
            "horizon_days": horizon,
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
