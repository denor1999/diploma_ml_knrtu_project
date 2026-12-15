from __future__ import annotations

import threading
from datetime import date, timedelta
from pathlib import Path

import psycopg

from app.services import ml_pipeline

_write_lock = threading.Lock()


def handle_message(payload: dict) -> dict[str, object]:
    kind = payload.get("type")
    if kind != "observation":
        return {"status": "ignored", "type": kind}
    return ingest(
        str(payload["origin"]),
        str(payload["dest"]),
        date.fromisoformat(payload["departure_date"]),
        date.fromisoformat(payload["collected_on"]),
        float(payload["current_price"]),
    )


def ingest(
    origin: str,
    dest: str,
    departure: date,
    collected_on: date,
    current_price: float,
    *,
    dsn: str | None = None,
    model_path: Path | None = None,
    today: date | None = None,
) -> dict[str, object]:
    current_day = today or date.today()
    if departure <= current_day:
        raise ml_pipeline.InvalidDepartureDateError(
            f"Departure date must be after {current_day.isoformat()}, got {departure.isoformat()}."
        )

    origin = origin.strip().upper()
    dest = dest.strip().upper()
    if origin == dest:
        raise ml_pipeline.UnknownRouteError("Origin and destination must differ.")
    if collected_on > departure:
        raise ValueError("Price date is after the departure.")
    if current_price <= 0:
        raise ValueError("Price must be positive.")

    db_dsn = ml_pipeline._resolve_dsn(dsn)
    base_rows = ml_pipeline._read_rows(db_dsn, source="base", origin=origin, dest=dest)
    if not base_rows:
        raise ml_pipeline.UnknownRouteError(f"No fare history for {origin} → {dest}.")

    with _write_lock:
        online_rows = ml_pipeline._read_rows(db_dsn, source="online", origin=origin, dest=dest)
        key = (origin, dest, departure, collected_on)
        known = base_rows + online_rows
        if any(_key(row) == key for row in known):
            return {"status": "duplicate", "retrained": False, "labeled": 0}

        new_row = _new_row(
            base_rows,
            online_rows,
            origin,
            dest,
            departure,
            collected_on,
            current_price,
        )
        _insert_online_row(db_dsn, new_row)
        labeled = _fill_targets_in_db(db_dsn, origin, dest)

    retrained = False
    if labeled:
        ml_pipeline.train_from_dataset(dsn=db_dsn, model_path=model_path)
        retrained = True
    return {"status": "stored", "retrained": retrained, "labeled": labeled}


def _key(row: dict) -> tuple[str, str, date, date]:
    return (row["origin"], row["dest"], row["departure_date"], row["collected_on"])


def _new_row(
    route_rows: list[dict],
    online_rows: list[dict],
    origin: str,
    dest: str,
    departure: date,
    collected_on: date,
    current_price: float,
) -> dict:
    same_departure = [
        row
        for row in route_rows + online_rows
        if row["departure_date"] == departure and row["collected_on"] < collected_on
    ]
    prices = {_key(row)[3]: row["current_price"] for row in same_departure}

    def lag(days_back: int) -> int:
        return int(round(float(prices.get(collected_on - timedelta(days=days_back), current_price))))

    nearest = min(route_rows, key=lambda row: abs((row["departure_date"] - departure).days))
    holiday, until_holiday = ml_pipeline._holiday_features(departure)
    return {
        "origin": origin,
        "dest": dest,
        "departure_date": departure,
        "collected_on": collected_on,
        "days_to_departure": max((departure - collected_on).days, 0),
        "current_price": int(round(float(current_price))),
        "lag_1": lag(1),
        "lag_7": lag(7),
        "lag_14": lag(14),
        "month": departure.month,
        "is_ru_holiday": bool(holiday),
        "days_to_holiday": until_holiday,
        "unique_airlines_window": int(nearest["unique_airlines_window"]),
    }

def _insert_online_row(dsn: str, row: dict) -> None:
    sql = """
        INSERT INTO public.feature_rows (
            source, origin, dest, departure_date, collected_on,
            days_to_departure, current_price, lag_1, lag_7, lag_14,
            month, is_ru_holiday, days_to_holiday, unique_airlines_window,
            target_price_7d, target_price_60d, updated_at
        )
        VALUES (
            'online', %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            NULL, NULL, now()
        )
        ON CONFLICT (source, origin, dest, departure_date, collected_on) DO NOTHING
    """
    params = (
        row["origin"],
        row["dest"],
        row["departure_date"],
        row["collected_on"],
        row["days_to_departure"],
        row["current_price"],
        row["lag_1"],
        row["lag_7"],
        row["lag_14"],
        row["month"],
        row["is_ru_holiday"],
        row["days_to_holiday"],
        row["unique_airlines_window"],
    )
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
        conn.commit()


def _fill_targets_in_db(dsn: str, origin: str, dest: str) -> int:
    sql_7d = """
        UPDATE public.feature_rows AS dst
        SET target_price_7d = src.current_price,
            updated_at = now()
        FROM (
            SELECT departure_date, collected_on, MAX(current_price) AS current_price
            FROM public.feature_rows
            WHERE origin = %s AND dest = %s
            GROUP BY departure_date, collected_on
        ) AS src
        WHERE dst.source = 'online'
          AND dst.origin = %s
          AND dst.dest = %s
          AND dst.target_price_7d IS NULL
          AND src.departure_date = dst.departure_date
          AND src.collected_on = dst.collected_on + INTERVAL '7 days'
    """
    sql_horizon = f"""
        UPDATE public.feature_rows AS dst
        SET {ml_pipeline.TARGET_COLUMN} = src.current_price,
            updated_at = now()
        FROM (
            SELECT departure_date, collected_on, MAX(current_price) AS current_price
            FROM public.feature_rows
            WHERE origin = %s AND dest = %s
            GROUP BY departure_date, collected_on
        ) AS src
        WHERE dst.source = 'online'
          AND dst.origin = %s
          AND dst.dest = %s
          AND dst.{ml_pipeline.TARGET_COLUMN} IS NULL
          AND src.departure_date = dst.departure_date
          AND src.collected_on = dst.collected_on + make_interval(days => %s)
    """
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_7d, (origin, dest, origin, dest))
            cur.execute(
                sql_horizon,
                (origin, dest, origin, dest, ml_pipeline.FORECAST_HORIZON_DAYS),
            )
            labeled_horizon = cur.rowcount or 0
        conn.commit()
    return int(labeled_horizon)
