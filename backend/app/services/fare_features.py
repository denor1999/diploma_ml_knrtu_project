from __future__ import annotations

from datetime import date

import numpy as np

FORECAST_HORIZON_DAYS = 60
TARGET_COLUMN = "target_price"
FALLBACK_TARGET_COLUMN = "target_price_60d"
LEGACY_TARGET_COLUMN = "target_price_7d"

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
    "flights_per_day",
    "seat_load_proxy",
    "min_fare_gone_streak",
    "neighbor_prev_price",
    "neighbor_next_price",
    "neighbor_avg_diff",
    "horizon_days",
    "origin_code",
    "dest_code",
)
ORIGIN_INDEX = FEATURE_NAMES.index("origin_code")
DEST_INDEX = FEATURE_NAMES.index("dest_code")

FACTOR_GROUPS = (
    ("Сезон поездки", ("month", "is_ru_holiday", "days_to_holiday")),
    ("Дни до вылета", ("days_to_departure", "horizon_days")),
    (
        "Конкуренция и загрузка",
        ("unique_airlines_window", "flights_per_day", "seat_load_proxy", "min_fare_gone_streak"),
    ),
    (
        "Текущий спрос и соседние даты",
        (
            "current_price",
            "lag_1",
            "lag_7",
            "lag_14",
            "neighbor_prev_price",
            "neighbor_next_price",
            "neighbor_avg_diff",
        ),
    ),
)

_HOLIDAYS = (
    (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8),
    (2, 23), (3, 8), (5, 1), (5, 9), (6, 12), (11, 4),
)

def compute_horizon_days(departure: date, as_of: date) -> int:
    return max(1, min(FORECAST_HORIZON_DAYS, max((departure - as_of).days, 1)))

def holiday_features(day: date) -> tuple[int, int]:
    holidays = {
        date(year, month, dom)
        for year in (day.year, day.year + 1)
        for month, dom in _HOLIDAYS
    }
    if day in holidays:
        return 1, 0
    upcoming = min((holiday - day).days for holiday in holidays if holiday > day)
    return 0, min(upcoming, 30)

def features_for_request(nearest: dict, departure: date, as_of: date) -> dict:
    holiday, until_holiday = holiday_features(departure)
    days_left = max((departure - as_of).days, 0)
    return {
        **nearest,
        "departure_date": departure,
        "days_to_departure": days_left,
        "horizon_days": compute_horizon_days(departure, as_of),
        "month": departure.month,
        "is_ru_holiday": holiday,
        "days_to_holiday": until_holiday,
    }

def build_feature_vector(row: dict, origin_code: int, dest_code: int) -> np.ndarray:
    return np.asarray(
        [
            *[row[name] for name in FEATURE_NAMES[:-2]],
            origin_code,
            dest_code,
        ],
        dtype=float,
    )
