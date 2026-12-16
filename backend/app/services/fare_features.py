from __future__ import annotations

from datetime import date, timedelta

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

def price_lags(
    prices_by_collected: dict[date, float],
    collected_on: date,
    current_price: float,
) -> tuple[int, int, int]:
    def at(days_back: int) -> int:
        target_day = collected_on - timedelta(days=days_back)
        if target_day in prices_by_collected:
            return int(round(float(prices_by_collected[target_day])))
        earlier = [day for day in prices_by_collected if day <= target_day]
        if earlier:
            return int(round(float(prices_by_collected[max(earlier)])))
        return int(round(float(current_price)))

    return at(1), at(7), at(14)


def min_fare_gone_streak(
    prices_by_collected: dict[date, float],
    collected_on: date,
    current_price: float,
) -> int:
    history = dict(prices_by_collected)
    history[collected_on] = current_price
    min_fare = min(history.values())
    threshold = float(min_fare) * 1.02
    streak = 0
    for back in range(14):
        price = history.get(collected_on - timedelta(days=back))
        if price is None or float(price) <= threshold:
            break
        streak += 1
    return streak


def inventory_source(route_rows: list[dict], departure: date) -> dict:
    same_departure = [row for row in route_rows if row["departure_date"] == departure]
    pool = same_departure or route_rows
    return max(pool, key=lambda row: (row["collected_on"], row["departure_date"]))


def features_for_request(route_rows: list[dict], departure: date, as_of: date) -> dict:
    snapshot = [row for row in route_rows if row["collected_on"] == as_of]
    if not snapshot:
        raise ValueError(f"No fare snapshot on {as_of.isoformat()}.")

    prev_rows = [row for row in snapshot if row["departure_date"] < departure]
    next_rows = [row for row in snapshot if row["departure_date"] > departure]
    prev = max(prev_rows, key=lambda row: row["departure_date"]) if prev_rows else None
    nxt = min(next_rows, key=lambda row: row["departure_date"]) if next_rows else None
    if prev is None and nxt is None:
        raise ValueError(f"No neighboring departures on {as_of.isoformat()}.")

    if prev is not None and nxt is not None:
        span = (nxt["departure_date"] - prev["departure_date"]).days
        weight = (departure - prev["departure_date"]).days / span
        current = float(prev["current_price"]) + weight * (
            float(nxt["current_price"]) - float(prev["current_price"])
        )
        nearest = prev if weight <= 0.5 else nxt
    else:
        nearest = prev or nxt
        current = float(nearest["current_price"])

    prev_price = float(prev["current_price"]) if prev is not None else current
    next_price = float(nxt["current_price"]) if nxt is not None else current
    same_departure_prices = {
        row["collected_on"]: row["current_price"]
        for row in route_rows
        if row["departure_date"] == departure and row["collected_on"] < as_of
    }
    lag_1, lag_7, lag_14 = price_lags(same_departure_prices, as_of, current)
    holiday, until_holiday = holiday_features(departure)
    days_left = max((departure - as_of).days, 0)
    return {
        **nearest,
        "departure_date": departure,
        "collected_on": as_of,
        "days_to_departure": days_left,
        "current_price": current,
        "lag_1": lag_1,
        "lag_7": lag_7,
        "lag_14": lag_14,
        "horizon_days": compute_horizon_days(departure, as_of),
        "month": departure.month,
        "is_ru_holiday": holiday,
        "days_to_holiday": until_holiday,
        "min_fare_gone_streak": min_fare_gone_streak(same_departure_prices, as_of, current),
        "neighbor_prev_price": prev_price,
        "neighbor_next_price": next_price,
        "neighbor_avg_diff": current - (prev_price + next_price) / 2.0,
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
