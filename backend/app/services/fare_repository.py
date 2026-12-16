from __future__ import annotations

import os

import psycopg
from psycopg.rows import dict_row

from app.config import settings
from app.services.fare_features import (
    FALLBACK_TARGET_COLUMN,
    LEGACY_TARGET_COLUMN,
    TARGET_COLUMN,
)

class DatasetNotFoundError(Exception):
    pass

def resolve_dsn(dsn: str | None = None) -> str:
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

def dataset_exists(dsn: str | None = None) -> bool:
    with psycopg.connect(resolve_dsn(dsn)) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT EXISTS (SELECT 1 FROM public.feature_rows LIMIT 1)")
            row = cur.fetchone()
    return bool(row and row[0])

def data_signature(dsn: str | None = None) -> tuple[int, int]:
    with psycopg.connect(resolve_dsn(dsn)) as conn:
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

def read_rows(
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
            flights_per_day,
            seat_load_proxy,
            min_fare_gone_streak,
            COALESCE(neighbor_prev_price, current_price) AS neighbor_prev_price,
            COALESCE(neighbor_next_price, current_price) AS neighbor_next_price,
            neighbor_avg_diff,
            horizon_days,
            COALESCE({TARGET_COLUMN}, {FALLBACK_TARGET_COLUMN}, {LEGACY_TARGET_COLUMN}) AS target_price
        FROM public.feature_rows
        {where_sql}
        ORDER BY collected_on ASC, departure_date ASC
    """
    rows: list[dict] = []
    with psycopg.connect(resolve_dsn(dsn), row_factory=dict_row) as conn:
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
                        "flights_per_day": int(raw["flights_per_day"]),
                        "seat_load_proxy": float(raw["seat_load_proxy"]),
                        "min_fare_gone_streak": int(raw["min_fare_gone_streak"]),
                        "neighbor_prev_price": float(raw["neighbor_prev_price"]),
                        "neighbor_next_price": float(raw["neighbor_next_price"]),
                        "neighbor_avg_diff": float(raw["neighbor_avg_diff"]),
                        "horizon_days": int(raw["horizon_days"]),
                        "target_price": float(target) if target is not None else None,
                    }
                )
    return rows
