"""Compare LightGBM and a fine-tuned Chronos-2 on the same held-out dates.

Train on collection dates before the 75% cut. Score price 7 days ahead on the
later dates. The lower MAE decides which model the service keeps.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services import ml_pipeline  # noqa: E402

HORIZON = 7
HELD_OUT_FRACTION = 0.25
REPORT_PATH = BACKEND_DIR / "data" / "model_comparison.json"
CHRONOS_DIR = BACKEND_DIR / "models" / "chronos-2-finetuned"


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    mse = float(mean_squared_error(actual, predicted))
    return {
        "n": int(len(actual)),
        "mae": round(float(np.mean(np.abs(actual - predicted))), 2),
        "mse": round(mse, 2),
        "rmse": round(float(np.sqrt(mse)), 2),
        "r2": round(float(r2_score(actual, predicted)), 4),
    }


def split_rows(rows: list[dict]) -> tuple[object, list[dict], list[dict]]:
    collected = sorted({row["collected_on"] for row in rows})
    cut = collected[max(int(len(collected) * (1 - HELD_OUT_FRACTION)), 1)]
    train_rows = [row for row in rows if row["collected_on"] < cut]
    held_out = [row for row in rows if row["collected_on"] >= cut]
    return cut, train_rows, held_out


def series_key(row: dict) -> tuple[str, str, object]:
    return (row["origin"], row["dest"], row["departure_date"])


def prices_until(rows: list[dict], last_day) -> np.ndarray:
    selected = [row["current_price"] for row in rows if row["collected_on"] <= last_day]
    return np.asarray(selected, dtype=np.float32)


def lightgbm_predictions(held_out: list[dict]) -> np.ndarray:
    ml_pipeline.train_from_dataset()
    bundle = ml_pipeline.load_bundle()
    matrix = np.vstack([ml_pipeline._vector(row, bundle["airports"]) for row in held_out])
    return bundle["model"].predict(matrix)


def chronos_predictions(pipeline, contexts: list[np.ndarray]) -> np.ndarray:
    _quantiles, medians = pipeline.predict_quantiles(
        contexts,
        prediction_length=HORIZON,
        quantile_levels=[0.5],
        batch_size=8,
        context_length=32,
    )
    horizon = []
    for median in medians:
        values = median.detach().cpu().numpy().reshape(-1)
        horizon.append(float(values[HORIZON - 1]))
    return np.asarray(horizon, dtype=float)


def examples(held_out: list[dict], actual: np.ndarray, lightgbm: np.ndarray, chronos: np.ndarray) -> list[dict]:
    shown: set[tuple[str, str]] = set()
    rows = []
    for row, truth, gbm, chrono in zip(held_out, actual, lightgbm, chronos, strict=True):
        route = (row["origin"], row["dest"])
        if route in shown:
            continue
        shown.add(route)
        rows.append(
            {
                "route": f"{row['origin']}-{row['dest']}",
                "departure_date": row["departure_date"].isoformat(),
                "collected_on": row["collected_on"].isoformat(),
                "current_price": int(round(row["current_price"])),
                "actual_7d": int(round(truth)),
                "lightgbm": int(round(gbm)),
                "chronos2": int(round(chrono)),
            }
        )
    return rows


def main() -> None:
    from chronos import Chronos2Pipeline

    rows = ml_pipeline._read_rows()
    grouped: dict[tuple, list[dict]] = {}
    for row in rows:
        grouped.setdefault(series_key(row), []).append(row)
    for group in grouped.values():
        group.sort(key=lambda item: item["collected_on"])

    cut, train_rows, held_out = split_rows(rows)
    actual = np.asarray([row["target_price_7d"] for row in held_out], dtype=float)
    lightgbm = lightgbm_predictions(held_out)

    train_series = []
    for group in grouped.values():
        history = [row["current_price"] for row in group if row["collected_on"] < cut]
        if history:
            train_series.append(np.asarray(history, dtype=np.float32))

    pipeline = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    finetuned = pipeline.fit(
        inputs=train_series,
        prediction_length=HORIZON,
        finetune_mode="lora",
        context_length=32,
        learning_rate=1e-5,
        num_steps=100,
        batch_size=16,
        min_past=3,
        output_dir=CHRONOS_DIR,
        optim="adamw_torch",
        logging_steps=10,
    )
    contexts = [prices_until(grouped[series_key(row)], row["collected_on"]) for row in held_out]
    chronos = chronos_predictions(finetuned, contexts)

    lightgbm_metrics = regression_metrics(actual, lightgbm)
    chronos_metrics = regression_metrics(actual, chronos)
    selected = "lightgbm" if lightgbm_metrics["mae"] <= chronos_metrics["mae"] else "chronos2"
    report = {
        "split": {
            "train_before": cut.isoformat(),
            "held_out_rows": len(held_out),
            "target": "target_price_7d",
        },
        "lightgbm": lightgbm_metrics,
        "chronos2_lora": chronos_metrics,
        "examples": examples(held_out, actual, lightgbm, chronos),
        "selected": selected,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
