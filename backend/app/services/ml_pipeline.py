from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import settings

FEATURE_NAMES = ("x1", "x2", "x3", "x4")
N_FEATURES = len(FEATURE_NAMES)


class ModelNotTrainedError(Exception):
    pass


class FeatureShapeError(Exception):
    pass


def resolve_path(path: Path | None = None) -> Path:
    return Path(path or settings.resolved_ml_model_path)


def model_exists(path: Path | None = None) -> bool:
    return resolve_path(path).is_file()


def load_pipeline(path: Path | None = None) -> Pipeline:
    model_path = resolve_path(path)
    if not model_path.is_file():
        raise ModelNotTrainedError(
            f"ML model is not trained yet. Expected file: {model_path}"
        )
    return joblib.load(model_path)


def save_pipeline(pipeline: Pipeline, path: Path | None = None) -> Path:
    model_path = resolve_path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return model_path


def _synthetic_dataset(
    n_samples: int = 200,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(random_state)
    x = rng.normal(size=(n_samples, N_FEATURES))
    y = (x[:, 0] + 0.5 * x[:, 1] - 0.3 * x[:, 2] > 0).astype(int)
    return x, y


def train_stub(
    n_samples: int = 200,
    random_state: int = 42,
    path: Path | None = None,
) -> dict[str, object]:
    x, y = _synthetic_dataset(n_samples=n_samples, random_state=random_state)
    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )
    pipeline.fit(x, y)
    saved_to = save_pipeline(pipeline, path)
    accuracy = float(pipeline.score(x, y))
    return {
        "samples": n_samples,
        "n_features": N_FEATURES,
        "feature_names": list(FEATURE_NAMES),
        "classes": [0, 1],
        "train_accuracy": accuracy,
        "path": str(saved_to),
    }


def predict(features: list[list[float]], path: Path | None = None) -> dict[str, object]:
    if not features:
        raise FeatureShapeError("features must contain at least one row")

    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or x.shape[1] != N_FEATURES:
        raise FeatureShapeError(
            f"each row must have {N_FEATURES} values: {list(FEATURE_NAMES)}"
        )

    pipeline = load_pipeline(path)
    labels = pipeline.predict(x)
    probabilities = pipeline.predict_proba(x)
    return {
        "n_features": N_FEATURES,
        "feature_names": list(FEATURE_NAMES),
        "predictions": [
            {
                "label": int(label),
                "probabilities": {
                    str(class_id): float(prob)
                    for class_id, prob in zip(pipeline.classes_, row, strict=True)
                },
            }
            for label, row in zip(labels, probabilities, strict=True)
        ],
    }
