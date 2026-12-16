from __future__ import annotations

import os
import threading
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from app.config import settings
from app.services.fare_explain import (
    build_factors,
    build_forecast_series,
    build_history,
    format_updated_at,
    recommendation,
)
from app.services.fare_features import (
    DEST_INDEX,
    FEATURE_NAMES,
    FORECAST_HORIZON_DAYS,
    ORIGIN_INDEX,
    TARGET_COLUMN,
    build_feature_vector,
    compute_horizon_days,
    features_for_request,
)
from app.services.fare_repository import (
    DatasetNotFoundError,
    data_signature as _data_signature,
    dataset_exists,
    read_rows as _read_rows,
    resolve_dsn as _resolve_dsn,
)

class ModelNotTrainedError(Exception):
    pass

class UnknownRouteError(Exception):
    pass

class InvalidDepartureDateError(Exception):
    pass

_model_lock = threading.Lock()
_train_lock = threading.Lock()

def resolve_model_path(path: Path | None = None) -> Path:
    return Path(path or settings.resolved_ml_model_path)

def model_exists(path: Path | None = None) -> bool:
    return resolve_model_path(path).is_file()

def load_bundle(path: Path | None = None) -> dict:
    model_path = resolve_model_path(path)
    with _model_lock:
        if not model_path.is_file():
            raise ModelNotTrainedError(f"ML model is not trained yet. Expected file: {model_path}")
        bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ModelNotTrainedError(f"Saved model at {model_path} does not match the fare dataset.")
    return bundle

def save_bundle(bundle: dict, path: Path | None = None) -> Path:
    model_path = resolve_model_path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = model_path.with_suffix(".joblib.tmp")
    with _model_lock:
        joblib.dump(bundle, temporary)
        os.replace(temporary, model_path)
    return model_path

def _vector(row: dict, codes: dict[str, int]) -> np.ndarray:
    origin = codes.get(row["origin"])
    dest = codes.get(row["dest"])
    if origin is None or dest is None:
        raise UnknownRouteError(f"No fare history for {row['origin']} → {row['dest']}.")
    return build_feature_vector(row, origin, dest)

def _matrix(rows: list[dict], codes: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    x = np.vstack([_vector(row, codes) for row in rows])
    y = np.asarray([row["target_price"] for row in rows], dtype=float)
    return x, y

def _regressor(random_state: int) -> LGBMRegressor:
    return LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        random_state=random_state,
        verbosity=-1,
    )

def _split_by_collected(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    collected = sorted({row["collected_on"] for row in rows})
    cut_at = collected[max(int(len(collected) * 0.75), 1)]
    train_rows = [row for row in rows if row["collected_on"] < cut_at]
    val_rows = [row for row in rows if row["collected_on"] >= cut_at]
    if not train_rows or not val_rows:
        split = max(len(rows) // 4, 1)
        train_rows, val_rows = rows[:-split], rows[-split:]
    return train_rows, val_rows

def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    residuals = y_true - y_pred
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 1),
        "mape": round(float(np.mean(np.abs(residuals) / np.clip(np.abs(y_true), 1.0, None)) * 100), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }

def _horizon_bucket(days: int) -> str:
    if days <= 7:
        return "1-7"
    if days <= 30:
        return "8-30"
    return "31-60"

def _metrics_by_horizon(val_rows: list[dict], y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    buckets: dict[str, dict[str, list[float]]] = {}
    for row, actual, predicted in zip(val_rows, y_true, y_pred, strict=True):
        name = _horizon_bucket(int(row["horizon_days"]))
        bucket = buckets.setdefault(name, {"y": [], "p": []})
        bucket["y"].append(float(actual))
        bucket["p"].append(float(predicted))
    return {
        name: {**_regression_metrics(np.asarray(item["y"]), np.asarray(item["p"])), "samples": len(item["y"])}
        for name, item in buckets.items()
    }

def train_from_dataset(
    dsn: str | None = None,
    model_path: Path | None = None,
    random_state: int = 42,
) -> dict[str, object]:
    db_dsn = _resolve_dsn(dsn)
    signature = _data_signature(db_dsn)
    base_rows = [row for row in _read_rows(db_dsn, source="base") if row["target_price"] is not None]
    if len(base_rows) < 20:
        raise DatasetNotFoundError("Table public.feature_rows does not contain enough rows to train.")

    online_rows = [row for row in _read_rows(db_dsn, source="online") if row["target_price"] is not None]
    rows = base_rows + online_rows
    train_rows, val_rows = _split_by_collected(rows)

    codes = {code: idx for idx, code in enumerate(sorted({r["origin"] for r in rows} | {r["dest"] for r in rows}))}
    x_train, y_train = _matrix(train_rows, codes)
    x_val, y_val = _matrix(val_rows, codes)

    holdout = _regressor(random_state)
    holdout.fit(x_train, y_train, categorical_feature=[ORIGIN_INDEX, DEST_INDEX])
    predicted = holdout.predict(x_val)
    residuals = y_val - predicted
    metrics = _regression_metrics(y_val, predicted)

    production = _regressor(random_state)
    x_all, y_all = _matrix(rows, codes)
    production.fit(x_all, y_all, categorical_feature=[ORIGIN_INDEX, DEST_INDEX])
    saved_to = save_bundle(
        {
            "model": production,
            "airports": codes,
            "residual_low": float(np.quantile(residuals, 0.1)),
            "residual_high": float(np.quantile(residuals, 0.9)),
            "feature_names": list(FEATURE_NAMES),
            "horizon_days": FORECAST_HORIZON_DAYS,
            "data_signature": signature,
        },
        model_path,
    )
    return {
        "model": "lightgbm",
        "task": "regression",
        "target": TARGET_COLUMN,
        "horizon_days": FORECAST_HORIZON_DAYS,
        "samples": len(rows),
        "online_samples": len(online_rows),
        "train_samples": len(train_rows),
        "validation_samples": len(val_rows),
        "validation_mae": metrics["mae"],
        "validation_mape": metrics["mape"],
        "validation_r2": metrics["r2"],
        "validation_by_horizon": _metrics_by_horizon(val_rows, y_val, predicted),
        "routes": sorted({f"{r['origin']}-{r['dest']}" for r in rows}),
        "feature_names": list(FEATURE_NAMES),
        "feature_importances": {
            name: int(score) for name, score in zip(FEATURE_NAMES, production.feature_importances_, strict=True)
        },
        "path": str(saved_to),
    }

def ensure_trained(force_retrain: bool = False, dsn: str | None = None) -> dict:
    db_dsn = _resolve_dsn(dsn)
    with _train_lock:
        current_signature = _data_signature(db_dsn)
        if not force_retrain:
            try:
                bundle = load_bundle()
                if (
                    bundle.get("data_signature") == current_signature
                    and bundle.get("horizon_days") == FORECAST_HORIZON_DAYS
                    and bundle.get("feature_names") == list(FEATURE_NAMES)
                ):
                    return bundle
            except ModelNotTrainedError:
                pass
        if current_signature[0] == 0:
            raise DatasetNotFoundError("Table public.feature_rows is empty.")
        train_from_dataset(dsn=db_dsn)
        return load_bundle()

def forecast(
    origin: str,
    destination: str,
    departure: date,
    today: date | None = None,
    dsn: str | None = None,
) -> dict[str, object]:
    current_day = today or date.today()
    if departure <= current_day:
        raise InvalidDepartureDateError(
            f"Departure date must be after {current_day.isoformat()}, got {departure.isoformat()}."
        )
    origin, destination = origin.strip().upper(), destination.strip().upper()
    if origin == destination:
        raise UnknownRouteError("Origin and destination must differ.")

    db_dsn = _resolve_dsn(dsn)
    base_rows = _read_rows(db_dsn, source="base", origin=origin, dest=destination)
    online_rows = _read_rows(db_dsn, source="online", origin=origin, dest=destination)
    if not base_rows:
        raise UnknownRouteError(f"No fare history for {origin} → {destination}.")

    route_rows = base_rows + online_rows
    matched = [row for row in route_rows if row["departure_date"] == departure]
    if matched:
        features = max(matched, key=lambda row: row["collected_on"])
        as_of, exact = features["collected_on"], True
    else:
        as_of = max(row["collected_on"] for row in route_rows)
        try:
            features, exact = features_for_request(route_rows, departure, as_of), False
        except ValueError as exc:
            raise UnknownRouteError(str(exc)) from exc

    days_left = max((departure - current_day).days, 0)
    horizon = compute_horizon_days(departure, current_day)
    features = {
        **features,
        "days_to_departure": days_left,
        "horizon_days": horizon,
    }

    bundle = load_bundle()
    if (
        bundle.get("horizon_days") != FORECAST_HORIZON_DAYS
        or bundle.get("feature_names") != list(FEATURE_NAMES)
    ):
        raise ModelNotTrainedError("Saved model is incompatible. Train again via POST /api/v1/train.")
    vector = _vector(features, bundle["airports"]).reshape(1, -1)
    model: LGBMRegressor = bundle["model"]
    current = int(round(features["current_price"]))
    expected = int(round(max(float(model.predict(vector)[0]), 1000)))
    base, factors = build_factors(
        model.predict(vector, pred_contrib=True)[0],
        features,
        departure,
        current_day,
        expected,
    )

    low = min(expected + int(round(bundle["residual_low"])), expected)
    high = max(expected + int(round(bundle["residual_high"])), expected)
    if high - low < 200:
        low, high = low - 100, high + 100
    low = max(low, 1000)
    horizon_date = current_day + timedelta(days=horizon)

    return {
        "from": origin,
        "to": destination,
        "date": departure.isoformat(),
        "current": current,
        "expected": expected,
        "low": low,
        "high": high,
        "base": base,
        "deltaDay": int(round((expected - current) / horizon)),
        "factors": factors,
        "rec": recommendation(current, expected, low, high, horizon),
        "exact": exact,
        "priceSource": "observed" if exact else "interpolated",
        "staleDays": max((current_day - as_of).days, 0),
        "forecastMode": "endpoint",
        "history": build_history(route_rows, departure, as_of, current),
        "forecast": build_forecast_series(current_day, current, expected, horizon),
        "updatedAt": format_updated_at(as_of),
        "horizonDate": horizon_date.isoformat(),
    }

def dataset_summary(dsn: str | None = None) -> dict[str, object]:
    db_dsn = _resolve_dsn(dsn)
    base_rows = _read_rows(db_dsn, source="base")
    online_rows = _read_rows(db_dsn, source="online")
    return {
        "present": bool(base_rows),
        "source": "public.feature_rows",
        "rows": len(base_rows),
        "online_rows": len(online_rows),
        "routes": sorted({f"{row['origin']}-{row['dest']}" for row in base_rows}),
    }
