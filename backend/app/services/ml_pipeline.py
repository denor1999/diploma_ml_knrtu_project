from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from app.config import settings

FEATURE_NAMES = (
    "days_to_departure",
    "current_price",
    "lag_1",
    "lag_7",
    "lag_14",
    "month",
    "is_ru_holiday",
    "days_to_holiday",
    "unique_airlines_window",
    "origin_code",
    "dest_code",
)
ORIGIN_INDEX = FEATURE_NAMES.index("origin_code")
DEST_INDEX = FEATURE_NAMES.index("dest_code")

FACTOR_GROUPS = (
    ("Сезон поездки", ("month", "is_ru_holiday", "days_to_holiday")),
    ("Дни до вылета", ("days_to_departure",)),
    ("Конкуренция авиакомпаний", ("unique_airlines_window",)),
    ("Текущий спрос", ("current_price", "lag_1", "lag_7", "lag_14")),
)

_HOLIDAYS = ((1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (2, 23), (3, 8), (5, 1), (5, 9), (6, 12), (11, 4))
_MONTHS = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)


class ModelNotTrainedError(Exception):
    pass


class DatasetNotFoundError(Exception):
    pass


class UnknownRouteError(Exception):
    pass


def resolve_model_path(path: Path | None = None) -> Path:
    return Path(path or settings.resolved_ml_model_path)


def resolve_dataset_path(path: Path | None = None) -> Path:
    return Path(path or settings.resolved_dataset_path)


def model_exists(path: Path | None = None) -> bool:
    return resolve_model_path(path).is_file()


def dataset_exists(path: Path | None = None) -> bool:
    return resolve_dataset_path(path).is_file()


def load_bundle(path: Path | None = None) -> dict:
    model_path = resolve_model_path(path)
    if not model_path.is_file():
        raise ModelNotTrainedError(f"ML model is not trained yet. Expected file: {model_path}")
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ModelNotTrainedError(f"Saved model at {model_path} does not match the fare dataset.")
    return bundle


def save_bundle(bundle: dict, path: Path | None = None) -> Path:
    model_path = resolve_model_path(path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return model_path


def train_from_dataset(
    dataset_path: Path | None = None,
    model_path: Path | None = None,
    random_state: int = 42,
) -> dict[str, object]:
    rows = _read_rows(dataset_path)
    if len(rows) < 20:
        raise DatasetNotFoundError("Dataset does not contain enough rows to train.")

    collected = sorted({row["collected_on"] for row in rows})
    cut_at = collected[max(int(len(collected) * 0.75), 1)]
    train_rows = [row for row in rows if row["collected_on"] < cut_at]
    val_rows = [row for row in rows if row["collected_on"] >= cut_at]
    if not train_rows or not val_rows:
        train_rows = rows[:-max(len(rows) // 4, 1)]
        val_rows = rows[-max(len(rows) // 4, 1) :]

    airports = sorted({row["origin"] for row in rows} | {row["dest"] for row in rows})
    codes = {code: index for index, code in enumerate(airports)}
    x_train, y_train = _matrix(train_rows, codes)
    x_val, y_val = _matrix(val_rows, codes)

    model = LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        random_state=random_state,
        verbosity=-1,
    )
    model.fit(x_train, y_train, categorical_feature=[ORIGIN_INDEX, DEST_INDEX])
    predicted = model.predict(x_val)
    residuals = y_val - predicted
    residual_low = float(np.quantile(residuals, 0.1))
    residual_high = float(np.quantile(residuals, 0.9))
    mae = float(mean_absolute_error(y_val, predicted))
    denom = np.clip(np.abs(y_val), 1.0, None)
    mape = float(np.mean(np.abs(residuals) / denom) * 100)
    saved_to = save_bundle(
        {
            "model": model,
            "airports": codes,
            "residual_low": residual_low,
            "residual_high": residual_high,
            "feature_names": list(FEATURE_NAMES),
        },
        model_path,
    )
    importances = model.feature_importances_
    return {
        "model": "lightgbm",
        "task": "regression",
        "target": "target_price_7d",
        "samples": len(rows),
        "train_samples": len(train_rows),
        "validation_samples": len(val_rows),
        "validation_mae": round(mae, 1),
        "validation_mape": round(mape, 2),
        "validation_r2": round(float(r2_score(y_val, predicted)), 4),
        "routes": sorted({f"{row['origin']}-{row['dest']}" for row in rows}),
        "feature_names": list(FEATURE_NAMES),
        "feature_importances": {
            name: int(score) for name, score in zip(FEATURE_NAMES, importances, strict=True)
        },
        "path": str(saved_to),
    }


def ensure_trained() -> dict:
    try:
        return load_bundle()
    except ModelNotTrainedError:
        if not dataset_exists():
            raise DatasetNotFoundError(
                f"Training dataset was not found: {resolve_dataset_path()}"
            ) from None
        train_from_dataset()
        return load_bundle()


def forecast(origin: str, destination: str, departure: date) -> dict[str, object]:
    origin = origin.strip().upper()
    destination = destination.strip().upper()
    if origin == destination:
        raise UnknownRouteError("Origin and destination must differ.")

    rows = _read_rows()
    route_rows = [row for row in rows if row["origin"] == origin and row["dest"] == destination]
    if not route_rows:
        raise UnknownRouteError(f"No fare history for {origin} → {destination}.")

    as_of = max(row["collected_on"] for row in route_rows)
    snapshot = [row for row in route_rows if row["collected_on"] == as_of]
    observed = next((row for row in snapshot if row["departure_date"] == departure), None)
    if observed is None:
        observed = min(snapshot, key=lambda row: abs((row["departure_date"] - departure).days))
        features = _features_for_request(observed, departure, as_of)
    else:
        features = observed

    bundle = ensure_trained()
    vector = _vector(features, bundle["airports"]).reshape(1, -1)
    model: LGBMRegressor = bundle["model"]
    expected_raw = float(model.predict(vector)[0])
    current = int(round(features["current_price"]))
    expected = int(round(max(expected_raw, 1000)))
    contributions = model.predict(vector, pred_contrib=True)[0]
    base, factors = _factors(contributions, features, departure, as_of, expected)

    spread_low = int(round(bundle["residual_low"]))
    spread_high = int(round(bundle["residual_high"]))
    low = min(expected + spread_low, expected)
    high = max(expected + spread_high, expected)
    if high - low < 200:
        low -= 100
        high += 100

    history = _history(route_rows, features["departure_date"], as_of, current)
    return {
        "from": origin,
        "to": destination,
        "date": departure.isoformat(),
        "current": current,
        "expected": expected,
        "low": max(low, 1000),
        "high": high,
        "base": base,
        "deltaDay": int(round((expected - current) / 7)),
        "factors": factors,
        "rec": "buy" if expected > current + 200 else "wait",
        "history": history,
        "forecast": _forecast_series(as_of, current, expected),
        "updatedAt": f"{as_of.day} {_MONTHS[as_of.month - 1]} {as_of.year} в 12:40 МСК",
        "horizonDate": (as_of + timedelta(days=7)).isoformat(),
    }


def dataset_summary() -> dict[str, object]:
    if not dataset_exists():
        return {"present": False, "path": str(resolve_dataset_path()), "rows": 0, "routes": []}
    rows = _read_rows()
    return {
        "present": True,
        "path": str(resolve_dataset_path()),
        "rows": len(rows),
        "routes": sorted({f"{row['origin']}-{row['dest']}" for row in rows}),
    }


def _read_rows(path: Path | None = None) -> list[dict]:
    dataset_path = resolve_dataset_path(path)
    if not dataset_path.is_file():
        raise DatasetNotFoundError(f"Training dataset was not found: {dataset_path}")
    rows: list[dict] = []
    with dataset_path.open(encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "origin": raw["origin"].strip().upper(),
                    "dest": raw["dest"].strip().upper(),
                    "departure_date": date.fromisoformat(raw["departure_date"]),
                    "collected_on": date.fromisoformat(raw["collected_on"]),
                    "days_to_departure": int(raw["days_to_departure"]),
                    "current_price": float(raw["current_price"]),
                    "lag_1": float(raw["lag_1"]),
                    "lag_7": float(raw["lag_7"]),
                    "lag_14": float(raw["lag_14"]),
                    "month": int(raw["month"]),
                    "is_ru_holiday": int(raw["is_ru_holiday"]),
                    "days_to_holiday": int(raw["days_to_holiday"]),
                    "unique_airlines_window": int(raw["unique_airlines_window"]),
                    "target_price_7d": float(raw["target_price_7d"]),
                }
            )
    return rows


def _matrix(rows: list[dict], codes: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    x = np.vstack([_vector(row, codes) for row in rows])
    y = np.asarray([row["target_price_7d"] for row in rows], dtype=float)
    return x, y


def _vector(row: dict, codes: dict[str, int]) -> np.ndarray:
    origin = codes.get(row["origin"])
    dest = codes.get(row["dest"])
    if origin is None or dest is None:
        raise UnknownRouteError(f"No fare history for {row['origin']} → {row['dest']}.")
    values = [
        row["days_to_departure"],
        row["current_price"],
        row["lag_1"],
        row["lag_7"],
        row["lag_14"],
        row["month"],
        row["is_ru_holiday"],
        row["days_to_holiday"],
        row["unique_airlines_window"],
        origin,
        dest,
    ]
    return np.asarray(values, dtype=float)


def _features_for_request(nearest: dict, departure: date, as_of: date) -> dict:
    holiday, until_holiday = _holiday_features(departure)
    return {
        **nearest,
        "departure_date": departure,
        "days_to_departure": max((departure - as_of).days, 0),
        "month": departure.month,
        "is_ru_holiday": holiday,
        "days_to_holiday": until_holiday,
    }


def _holiday_features(day: date) -> tuple[int, int]:
    holidays = {date(year, month, dom) for year in (day.year, day.year + 1) for month, dom in _HOLIDAYS}
    if day in holidays:
        return 1, 0
    upcoming = min((holiday - day).days for holiday in holidays if holiday > day)
    return 0, min(upcoming, 30)


def _factors(
    contributions: np.ndarray,
    row: dict,
    departure: date,
    as_of: date,
    expected: int,
) -> tuple[int, list[dict[str, object]]]:
    grouped = []
    for title, names in FACTOR_GROUPS:
        indexes = [FEATURE_NAMES.index(name) for name in names]
        grouped.append((title, float(sum(contributions[index] for index in indexes))))
    base_raw = float(contributions[-1] + sum(contributions[index] for index in (ORIGIN_INDEX, DEST_INDEX)))
    base = int(round(base_raw))
    values = [int(round(raw)) for _, raw in grouped]
    base += expected - (base + sum(values))
    days_left = max((departure - as_of).days, 0)
    notes = {
        "Сезон поездки": _season_note(row["month"], row["is_ru_holiday"]),
        "Дни до вылета": _days_note(days_left),
        "Конкуренция авиакомпаний": _competition_note(int(row["unique_airlines_window"])),
        "Текущий спрос": _demand_note(float(row["current_price"]), float(row["lag_7"])),
    }
    factors = [
        {"title": title, "note": notes[title], "value": value}
        for (title, _), value in zip(grouped, values, strict=True)
    ]
    return base, factors


def _history(route_rows: list[dict], departure: date, as_of: date, current: int) -> list[dict[str, object]]:
    series = [row for row in route_rows if row["departure_date"] == departure]
    series.sort(key=lambda row: row["collected_on"])
    if len(series) >= 2:
        points = [
            {"date": row["collected_on"].isoformat(), "price": int(round(row["current_price"]))}
            for row in series[-30:]
        ]
        points[-1] = {"date": as_of.isoformat(), "price": current}
        return points

    anchor = series[-1] if series else route_rows[-1]
    points = []
    for days_back, key in ((14, "lag_14"), (7, "lag_7"), (1, "lag_1")):
        points.append(
            {
                "date": (as_of - timedelta(days=days_back)).isoformat(),
                "price": int(round(anchor[key])),
            }
        )
    points.append({"date": as_of.isoformat(), "price": current})
    return points


def _forecast_series(as_of: date, current: int, expected: int) -> list[dict[str, object]]:
    points = []
    for day in range(8):
        t = day / 7
        eased = t * t * (3 - 2 * t)
        points.append(
            {
                "date": (as_of + timedelta(days=day)).isoformat(),
                "price": int(round(current + (expected - current) * eased)),
            }
        )
    return points


def _season_note(month: int, holiday: int) -> str:
    if holiday:
        return "Дата вылета попадает на праздник"
    if month in (6, 7, 8):
        return "Летний сезон"
    if month in (12, 1, 2):
        return "Зимний сезон"
    if month in (3, 4, 5):
        return "Весенний сезон"
    return "Осенний сезон"


def _demand_note(current: float, lag_7: float) -> str:
    if lag_7 <= 0:
        return "Нет сравнения с прошлой неделей"
    ratio = current / lag_7
    if ratio < 0.98:
        return "Ниже уровня недельной давности"
    if ratio > 1.02:
        return "Выше уровня недельной давности"
    return "Близок к уровню недельной давности"


def _competition_note(carriers: int) -> str:
    if carriers <= 1:
        return "На направлении один перевозчик"
    return f"Перевозчиков на направлении: {carriers}"


def _days_note(days_left: int) -> str:
    if days_left == 0:
        return "Вылет сегодня"
    return f"До поездки осталось {days_left} {_plural_days(days_left)}"


def _plural_days(count: int) -> str:
    mod10 = count % 10
    mod100 = count % 100
    if mod10 == 1 and mod100 != 11:
        return "день"
    if 2 <= mod10 <= 4 and (mod100 < 12 or mod100 > 14):
        return "дня"
    return "дней"
