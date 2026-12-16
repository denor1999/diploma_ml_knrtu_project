from __future__ import annotations

import threading
from datetime import date, timedelta
from pathlib import Path

import psycopg

from app.services import ml_pipeline
from app.services.fare_features import (
    TARGET_COLUMN,
    compute_horizon_days,
    holiday_features,
)
from app.services.fare_repository import read_rows, resolve_dsn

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

    db_dsn = resolve_dsn(dsn)
    base_rows = read_rows(db_dsn, source="base", origin=origin, dest=dest)
    if not base_rows:
        raise ml_pipeline.UnknownRouteError(f"No fare history for {origin} → {dest}.")

    with _write_lock:
        online_rows = read_rows(db_dsn, source="online", origin=origin, dest=dest)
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
    all_rows = route_rows + online_rows
    price_int = int(round(float(current_price)))
    same_departure = [
        row
        for row in all_rows
        if row["departure_date"] == departure and row["collected_on"] < collected_on
    ]
    prices_by_collected = {row["collected_on"]: row["current_price"] for row in same_departure}

    def lag(days_back: int) -> int:
        return int(round(float(prices_by_collected.get(collected_on - timedelta(days=days_back), price_int))))

    same_collected = {
        row["departure_date"]: row["current_price"]
        for row in all_rows
        if row["collected_on"] == collected_on
    }
    prev_price = int(round(float(same_collected.get(departure - timedelta(days=1), price_int))))
    next_price = int(round(float(same_collected.get(departure + timedelta(days=1), price_int))))
    neighbor_avg_diff = int(round(price_int - (prev_price + next_price) / 2.0))

    nearest = min(route_rows, key=lambda row: abs((row["departure_date"] - departure).days))
    base_threshold = float(nearest["current_price"]) * 0.98
    streak = 0
    for back in range(14):
        day_price = price_int if back == 0 else prices_by_collected.get(collected_on - timedelta(days=back))
        if day_price is None or float(day_price) <= base_threshold:
            break
        streak += 1

    holiday, until_holiday = holiday_features(departure)
    days_left = max((departure - collected_on).days, 0)
    return {
        "origin": origin,
        "dest": dest,
        "departure_date": departure,
        "collected_on": collected_on,
        "days_to_departure": days_left,
        "current_price": price_int,
        "lag_1": lag(1),
        "lag_7": lag(7),
        "lag_14": lag(14),
        "month": departure.month,
        "is_ru_holiday": bool(holiday),
        "days_to_holiday": until_holiday,
        "unique_airlines_window": int(nearest["unique_airlines_window"]),
        "flights_per_day": max(1, int(nearest["flights_per_day"])),
        "seat_load_proxy": float(nearest["seat_load_proxy"]),
        "min_fare_gone_streak": streak,
        "neighbor_prev_price": prev_price,
        "neighbor_next_price": next_price,
        "neighbor_avg_diff": neighbor_avg_diff,
        "horizon_days": compute_horizon_days(departure, collected_on),
    }

def _insert_online_row(dsn: str, row: dict) -> None:
    sql = """
        INSERT INTO public.feature_rows (
            source, origin, dest, departure_date, collected_on,
            days_to_departure, current_price, lag_1, lag_7, lag_14,
            month, is_ru_holiday, days_to_holiday, unique_airlines_window,
            flights_per_day, seat_load_proxy, min_fare_gone_streak,
            neighbor_prev_price, neighbor_next_price, neighbor_avg_diff,
            horizon_days, target_price, target_price_7d, target_price_60d,
            updated_at
        )
        VALUES (
            'online', %s, %s, %s, %s,
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s,
            %s, %s, %s,
            %s, %s, %s,
            %s, NULL, NULL, NULL,
            now()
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
        row["flights_per_day"],
        row["seat_load_proxy"],
        row["min_fare_gone_streak"],
        row["neighbor_prev_price"],
        row["neighbor_next_price"],
        row["neighbor_avg_diff"],
        row["horizon_days"],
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
    sql_target = f"""
        UPDATE public.feature_rows AS dst
        SET {TARGET_COLUMN} = src.current_price,
            target_price_60d = src.current_price,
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
          AND dst.{TARGET_COLUMN} IS NULL
          AND src.departure_date = dst.departure_date
          AND src.collected_on = dst.collected_on + make_interval(days => dst.horizon_days)
    """
    with psycopg.connect(dsn) as conn:
        with conn.cursor() as cur:
            cur.execute(sql_7d, (origin, dest, origin, dest))
            cur.execute(sql_target, (origin, dest, origin, dest))
            labeled = cur.rowcount or 0
        conn.commit()
    return int(labeled)
