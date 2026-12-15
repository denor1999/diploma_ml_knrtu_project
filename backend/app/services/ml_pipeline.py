from __future__ import annotations

import os
import threading
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import psycopg
from lightgbm import LGBMRegressor
from psycopg.rows import dict_row
from sklearn.metrics import mean_absolute_error, r2_score

from app.config import settings

FORECAST_HORIZON_DAYS = 60
TARGET_COLUMN = "target_price_60d"
FALLBACK_TARGET_COLUMN = "target_price_7d"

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

_HOLIDAYS = (
    (1, 1),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (1, 7),
    (1, 8),
    (2, 23),
    (3, 8),
    (5, 1),
    (5, 9),
    (6, 12),
    (11, 4),
)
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


class InvalidDepartureDateError(Exception):
    pass


_model_lock = threading.Lock()
_train_lock = threading.Lock()


def resolve_model_path(path: Path | None = None) -> Path:
    return Path(path or settings.resolved_ml_model_path)


def _resolve_dsn(dsn: str | None = None) -> str:
    raw = (
        dsn
        or getattr(settings, "database_url", None)
        or getattr(settings, "postgres_dsn", None)
        or getattr(settings, "db_dsn", None)
        or os.environ.get("DATABASE_URL")
    )
    if not raw:
        raise DatasetNotFoundError("PostgreSQL DSN is not configured (set DATABASE_URL).")
    return str(raw).replace("postgresql+psycopg://", "postgresql://").replace(
        "postgresql+asyncpg://", "postgresql://"
    )


def model_exists(path: Path | None = None) -> bool:
    return resolve_model_path(path).is_file()


def dataset_exists(dsn: str | None = None) -> bool:
    with psycopg.connect(_resolve_dsn(dsn)) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT EXISTS (SELECT 1 FROM public.feature_rows LIMIT 1)")
            row = cur.fetchone()
    return bool(row and row[0])


def _data_signature(dsn: str | None = None) -> tuple[int, int]:
    with psycopg.connect(_resolve_dsn(dsn)) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*)::BIGINT,
                    COALESCE(EXTRACT(EPOCH FROM MAX(updated_at)) * 1000000, 0)::BIGINT
                FROM public.feature_rows
                """
            )
            row = cur.fetchone()
    return (int(row[0]), int(row[1])) if row else (0, 0)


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

def train_from_dataset(
    dsn: str | None = None,
    model_path: Path | None = None,
    random_state: int = 42,
) -> dict[str, object]:
    db_dsn = _resolve_dsn(dsn)
    signature = _data_signature(db_dsn)

    base_rows = [
        row for row in _read_rows(db_dsn, source="base") if row["target_price"] is not None
    ]
    if len(base_rows) < 20:
        raise DatasetNotFoundError("Table public.feature_rows does not contain enough rows to train.")

    collected = sorted({row["collected_on"] for row in base_rows})
    cut_at = collected[max(int(len(collected) * 0.75), 1)]
    train_rows = [row for row in base_rows if row["collected_on"] < cut_at]
    val_rows = [row for row in base_rows if row["collected_on"] >= cut_at]
    if not train_rows or not val_rows:
        train_rows = base_rows[: -max(len(base_rows) // 4, 1)]
        val_rows = base_rows[-max(len(base_rows) // 4, 1) :]

    online_rows = [
        row for row in _read_rows(db_dsn, source="online") if row["target_price"] is not None
    ]
    train_rows = train_rows + online_rows
    rows = base_rows + online_rows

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
            "horizon_days": FORECAST_HORIZON_DAYS,
            "data_signature": signature,
        },
        model_path,
    )
    importances = model.feature_importances_
    return {
        "model": "lightgbm",
        "task": "regression",
        "target": TARGET_COLUMN,
        "horizon_days": FORECAST_HORIZON_DAYS,
        "samples": len(rows),
        "online_samples": len(online_rows),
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

    origin = origin.strip().upper()
    destination = destination.strip().upper()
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
        as_of = features["collected_on"]
        exact = True
    else:
        as_of = max(row["collected_on"] for row in base_rows)
        snapshot = [row for row in base_rows if row["collected_on"] == as_of]
        nearest = min(snapshot, key=lambda row: abs((row["departure_date"] - departure).days))
        features = _features_for_request(nearest, departure, as_of)
        exact = False

    bundle = ensure_trained(dsn=db_dsn)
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
        "deltaDay": int(round((expected - current) / FORECAST_HORIZON_DAYS)),
        "factors": factors,
        "rec": "buy" if expected > current + 200 else "wait",
        "history": history,
        "forecast": _forecast_series(as_of, current, expected),
        "updatedAt": f"{as_of.day} {_MONTHS[as_of.month - 1]} {as_of.year} в 12:40 МСК",
        "horizonDate": (as_of + timedelta(days=FORECAST_HORIZON_DAYS)).isoformat(),
        "_event": {
            "type": "forecast",
            "origin": origin,
            "dest": destination,
            "departure_date": departure.isoformat(),
            "collected_on": as_of.isoformat(),
            "current_price": current,
            "exact": exact,
        },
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
        "online_labeled": sum(row["target_price"] is not None for row in online_rows),
        "routes": sorted({f"{row['origin']}-{row['dest']}" for row in base_rows}),
    }


def _read_rows(
    dsn: str | None = None,
    *,
    source: str | None = None,
    origin: str | None = None,
    dest: str | None = None,
) -> list[dict]:
    conditions: list[str] = []
    params: list[object] = []
    if source is not None:
        conditions.append("source = %s")
        params.append(source)
    if origin is not None:
        conditions.append("origin = %s")
        params.append(origin.strip().upper())
    if dest is not None:
        conditions.append("dest = %s")
        params.append(dest.strip().upper())

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = f"""
        SELECT
            origin,
            dest,
            departure_date,
            collected_on,
            days_to_departure,
            current_price,
            lag_1,
            lag_7,
            lag_14,
            month,
            is_ru_holiday,
            days_to_holiday,
            unique_airlines_window,
            COALESCE({TARGET_COLUMN}, {FALLBACK_TARGET_COLUMN}) AS target_price
        FROM public.feature_rows
        {where_sql}
        ORDER BY collected_on ASC, departure_date ASC
    """
    rows: list[dict] = []
    with psycopg.connect(_resolve_dsn(dsn), row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            for raw in cur.fetchall():
                target = raw["target_price"]
                rows.append(
                    {
                        "origin": str(raw["origin"]).strip().upper(),
                        "dest": str(raw["dest"]).strip().upper(),
                        "departure_date": raw["departure_date"],
                        "collected_on": raw["collected_on"],
                        "days_to_departure": int(raw["days_to_departure"]),
                        "current_price": float(raw["current_price"]),
                        "lag_1": float(raw["lag_1"]),
                        "lag_7": float(raw["lag_7"]),
                        "lag_14": float(raw["lag_14"]),
                        "month": int(raw["month"]),
                        "is_ru_holiday": int(bool(raw["is_ru_holiday"])),
                        "days_to_holiday": int(raw["days_to_holiday"]),
                        "unique_airlines_window": int(raw["unique_airlines_window"]),
                        "target_price": float(target) if target is not None else None,
                    }
                )
    return rows


def _matrix(rows: list[dict], codes: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    x = np.vstack([_vector(row, codes) for row in rows])
    y = np.asarray([row["target_price"] for row in rows], dtype=float)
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
    for day in range(FORECAST_HORIZON_DAYS + 1):
        t = day / FORECAST_HORIZON_DAYS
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
