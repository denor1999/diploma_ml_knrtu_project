from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from app.services.fare_features import (
    DEST_INDEX,
    FACTOR_GROUPS,
    FEATURE_NAMES,
    FORECAST_HORIZON_DAYS,
    ORIGIN_INDEX,
)

_MONTHS = (
    "января", "февраля", "марта", "апреля", "мая", "июня",
    "июля", "августа", "сентября", "октября", "ноября", "декабря",
)
_SEASONS = {
    12: "Зимний сезон", 1: "Зимний сезон", 2: "Зимний сезон",
    3: "Весенний сезон", 4: "Весенний сезон", 5: "Весенний сезон",
    6: "Летний сезон", 7: "Летний сезон", 8: "Летний сезон",
}

def format_updated_at(as_of: date) -> str:
    return f"{as_of.day} {_MONTHS[as_of.month - 1]} {as_of.year}"


def recommendation(
    current: int,
    expected: int,
    low: int,
    high: int,
    horizon_days: int,
) -> str:
    if current < low:
        return "buy"
    if current > high:
        return "wait"
    spread = max(high - low, 1)
    urgency = min(max(horizon_days, 1), FORECAST_HORIZON_DAYS) / FORECAST_HORIZON_DAYS
    threshold = (spread / 2) * urgency
    if (expected - current) > threshold:
        return "buy"
    return "wait"

def build_factors(
    contributions: np.ndarray,
    row: dict,
    departure: date,
    decision_day: date,
    expected: int,
) -> tuple[int, list[dict[str, object]]]:
    grouped = [
        (title, float(sum(contributions[FEATURE_NAMES.index(name)] for name in names)))
        for title, names in FACTOR_GROUPS
    ]
    base_raw = float(
        contributions[-1] + contributions[ORIGIN_INDEX] + contributions[DEST_INDEX]
    )
    base = int(round(base_raw))
    values = [int(round(raw)) for _, raw in grouped]
    base += expected - (base + sum(values))
    days_left = max((departure - decision_day).days, 0)
    notes = {
        "Сезон поездки": _season_note(row["month"], row["is_ru_holiday"]),
        "Дни до вылета": _days_note(days_left),
        "Конкуренция и загрузка": (
            f"Перевозчиков: {int(row['unique_airlines_window'])}, "
            f"прямых рейсов в день: {int(row['flights_per_day'])}"
        ),
        "Текущий спрос и соседние даты": _demand_note(float(row["current_price"]), float(row["lag_7"])),
    }
    factors = [
        {"title": title, "note": notes[title], "value": value}
        for (title, _), value in zip(grouped, values, strict=True)
    ]
    return base, factors

def build_history(
    route_rows: list[dict],
    departure: date,
    as_of: date,
    current: int,
) -> list[dict[str, object]]:
    series = sorted(
        (row for row in route_rows if row["departure_date"] == departure),
        key=lambda row: row["collected_on"],
    )
    points = [
        {"date": row["collected_on"].isoformat(), "price": int(round(row["current_price"]))}
        for row in series[-30:]
    ]
    stamp = as_of.isoformat()
    if not points:
        return [{"date": stamp, "price": current}]
    if points[-1]["date"] == stamp:
        points[-1] = {"date": stamp, "price": current}
    else:
        points.append({"date": stamp, "price": current})
    return points

def build_forecast_series(start: date, current: int, expected: int, horizon: int) -> list[dict[str, object]]:
    return [
        {"date": start.isoformat(), "price": current},
        {"date": (start + timedelta(days=horizon)).isoformat(), "price": expected},
    ]

def _season_note(month: int, holiday: int) -> str:
    if holiday:
        return "Дата вылета попадает на праздник"
    return _SEASONS.get(month, "Осенний сезон")

def _demand_note(current: float, lag_7: float) -> str:
    if lag_7 <= 0:
        return "Нет сравнения с прошлой неделей"
    ratio = current / lag_7
    if ratio < 0.98:
        return "Ниже уровня недельной давности"
    if ratio > 1.02:
        return "Выше уровня недельной давности"
    return "Близок к уровню недельной давности"

def _days_note(days_left: int) -> str:
    if days_left == 0:
        return "Вылет сегодня"
    mod10, mod100 = days_left % 10, days_left % 100
    if mod10 == 1 and mod100 != 11:
        word = "день"
    elif 2 <= mod10 <= 4 and (mod100 < 12 or mod100 > 14):
        word = "дня"
    else:
        word = "дней"
    return f"До поездки осталось {days_left} {word}"
