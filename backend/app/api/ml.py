from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services import ml_pipeline

router = APIRouter(prefix="/api/v1", tags=["ml"])


class TrainRequest(BaseModel):
    n_samples: int = Field(default=200, ge=20, le=5000)
    random_state: int = 42


class PredictRequest(BaseModel):
    features: list[list[float]] = Field(
        ...,
        description="Rows of numeric features. Each row must have 4 values: x1, x2, x3, x4.",
        min_length=1,
    )


@router.post("/train")
def train(body: TrainRequest | None = None) -> dict:
    request = body or TrainRequest()
    return ml_pipeline.train_stub(
        n_samples=request.n_samples,
        random_state=request.random_state,
    )


@router.post("/predict")
def predict(body: PredictRequest) -> dict:
    try:
        return ml_pipeline.predict(body.features)
    except ml_pipeline.ModelNotTrainedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ml_pipeline.FeatureShapeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/ml/status")
def ml_status() -> dict:
    return {
        "trained": ml_pipeline.model_exists(),
        "feature_names": list(ml_pipeline.FEATURE_NAMES),
        "path": str(ml_pipeline.resolve_path()),
    }
