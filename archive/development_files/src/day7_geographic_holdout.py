"""Day 7: test whether models work in geographical areas excluded from training.

Plain-language summary:
- Split the map into four large areas.
- In each round, keep one area completely out of model training.
- Train using earlier months from the other three areas.
- Test on later months in the area the model has never seen during training.
- Compare Random Forest and LightGBM with a simple historical-rate baseline.

This is a stricter test than the earlier time-only split. It asks whether a
model can work in a new part of the map, not just in places it already knows.
"""
from __future__ import annotations

import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from config import PROJECT_ROOT, STUDY_REGION

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:
    raise ImportError(
        "LightGBM is missing. Activate the project .venv and run: "
        "python -m pip install lightgbm"
    ) from exc

GRID_DEGREES = 2.0
HORIZON_DAYS = 30
HISTORY_DAYS = 365
MIN_MAGNITUDE = 4.0
FEATURES = [
    "latitude_center", "longitude_center",
    "events_previous_30d", "events_previous_90d", "events_previous_365d",
    "mean_magnitude_previous_365d", "max_magnitude_previous_365d",
    "mean_depth_previous_365d", "days_since_last_event", "origin_month",
]
MODEL_NAMES = ["Random Forest", "LightGBM", "Historical-rate baseline"]


def find_catalogue():
    paths = [
        PROJECT_ROOT / "data" / "processed" / "earthquake_data_clean.csv",
        PROJECT_ROOT / "data" / "raw" / "usgs_india_region_raw.csv",
    ]
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find the cleaned or raw earthquake CSV. Complete Day 1 first."
    )


def build_dataset(events):
    region = STUDY_REGION
    min_lat, max_lat = region["min_latitude"], region["max_latitude"]
    min_lon, max_lon = region["min_longitude"], region["max_longitude"]

    df = events[
        events.latitude.between(min_lat, max_lat)
        & events.longitude.between(min_lon, max_lon)
    ].copy()
    df["cell_lat"] = min_lat + np.floor((df.latitude - min_lat) / GRID_DEGREES) * GRID_DEGREES
    df["cell_lon"] = min_lon + np.floor((df.longitude - min_lon) / GRID_DEGREES) * GRID_DEGREES
    df = df[
        df.cell_lat < max_lat
    ].copy()
    df = df[df.cell_lon < max_lon].copy()
    df["time_ns"] = df.event_time.astype("int64")

    cells = [
        (float(lat), float(lon))
        for lat in np.arange(min_lat, max_lat, GRID_DEGREES)
        for lon in np.arange(min_lon, max_lon, GRID_DEGREES)
    ]
    grouped = {
        (float(k[0]), float(k[1])): g.sort_values("time_ns")
        for k, g in df.groupby(["cell_lat", "cell_lon"])
    }

    first = df.event_time.min() + pd.Timedelta(days=HISTORY_DAYS)
    first = first.tz_convert("UTC").tz_localize(None).to_period("M").to_timestamp().tz_localize("UTC")
    last = df.event_time.max().floor("D") - pd.Timedelta(days=HORIZON_DAYS)
    origins = pd.date_range(first, last, freq="MS", tz="UTC")
    if len(origins) < 36:
        raise ValueError(f"Only {len(origins)} monthly dates are available; need at least 36.")

    day_ns = 86_400_000_000_000
    rows = []
    for cell_lat, cell_lon in cells:
        g = grouped.get((cell_lat, cell_lon))
        if g is None:
            times = np.array([], dtype=np.int64)
            mags = np.array([], dtype=float)
            depths = np.array([], dtype=float)
        else:
            times = g.time_ns.to_numpy(dtype=np.int64)
            mags = g.magnitude.to_numpy(dtype=float)
            depths = g.depth_km.to_numpy(dtype=float)
        target_times = times[mags >= MIN_MAGNITUDE]
        for origin in origins:
            t = origin.value
            p30 = np.searchsorted(times, t - 30*day_ns, side="left")
            p90 = np.searchsorted(times, t - 90*day_ns, side="left")
            p365 = np.searchsorted(times, t - HISTORY_DAYS*day_ns, side="left")
            end = np.searchsorted(times, t, side="left")
            hist_mag = mags[p365:end]
            hist_depth = depths[p365:end]
            valid_depth = hist_depth[np.isfinite(hist_depth)]
            last_event_days = (t-times[end-1])/day_ns if end > p365 else HISTORY_DAYS+1
            y0 = np.searchsorted(target_times, t, side="left")
            y1 = np.searchsorted(target_times, t + HORIZON_DAYS*day_ns, side="left")
            rows.append({
                "forecast_origin": origin,
                "cell_lat": cell_lat,
                "cell_lon": cell_lon,
                "latitude_center": cell_lat + GRID_DEGREES/2,
                "longitude_center": cell_lon + GRID_DEGREES/2,
                "events_previous_30d": int(end-p30),
                "events_previous_90d": int(end-p90),
                "events_previous_365d": int(end-p365),
                "mean_magnitude_previous_365d": float(np.nanmean(hist_mag)) if len(hist_mag) else 0.0,
                "max_magnitude_previous_365d": float(np.nanmax(hist_mag)) if len(hist_mag) else 0.0,
                "mean_depth_previous_365d": float(np.nanmean(valid_depth)) if len(valid_depth) else 0.0,
                "days_since_last_event": float(last_event_days),
                "origin_month": int(origin.month),
                "target": int(y1 > y0),
                # Large map blocks are used to hold out whole areas.
                "geo_block": f"{'N' if cell_lat + GRID_DEGREES/2 >= (min_lat+max_lat)/2 else 'S'}_"
                             f"{'E' if cell_lon + GRID_DEGREES/2 >= (min_lon+max_lon)/2 else 'W'}",
            })
    return pd.DataFrame(rows).sort_values(
        ["forecast_origin", "cell_lat", "cell_lon"]
    ).reset_index(drop=True)


def get_threshold(y_true, probabilities):
    """Choose the F1 threshold using validation data only."""
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    scores = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    return float(thresholds[int(np.nanargmax(scores))])


def score(y_true, probabilities, threshold):
    p = np.clip(np.asarray(probabilities), 1e-7, 1-1e-7)
    predicted = (p >= threshold).astype(int)
    result = {
        "threshold_from_validation": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, p)),
        "brier_score": float(brier_score_loss(y_true, p)),
        "log_loss": float(log_loss(y_true, p, labels=[0, 1])),
    }
    result["roc_auc"] = float(roc_auc_score(y_true, p)) if len(np.unique(y_true)) == 2 else None
    return result


def make_model(name):
    if name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=5,
            max_features="sqrt", n_jobs=-1, random_state=42,
        )
    else:
        estimator = LGBMClassifier(
            n_estimators=250, num_leaves=15, learning_rate=0.03,
            min_child_samples=60, objective="binary", verbosity=-1,
            n_jobs=-1, random_state=42,
        )
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ("model", estimator),
    ])


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    source = find_catalogue()
    events = pd.read_csv(source, parse_dates=["event_time"])
    events["event_time"] = pd.to_datetime(events.event_time, utc=True, errors="coerce")
    for column in ["latitude", "longitude", "magnitude", "depth_km"]:
        events[column] = pd.to_numeric(events[column], errors="coerce")
    events = events.dropna(subset=["event_time", "latitude", "longitude", "magnitude"])
    events = events.sort_values("event_time").reset_index(drop=True)

    print("Building the 2-degree / 30-day dataset...")
    data = build_dataset(events)
    origins = np.array(sorted(data.forecast_origin.unique()))
    validation_start = pd.Timestamp(origins[int(len(origins)*0.70)])
    test_start = pd.Timestamp(origins[int(len(origins)*0.80)])

    # Keep a 30-day gap before validation and test, so target periods do not overlap.
    train_end = validation_start - pd.Timedelta(days=HORIZON_DAYS)
    validation_end = test_start - pd.Timedelta(days=HORIZON_DAYS)

    output = PROJECT_ROOT / "outputs" / "evaluation"
    reports = PROJECT_ROOT / "outputs" / "reports"
    output.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    result_rows = []
    prediction_rows = []
    fold_rows = []
    blocks = sorted(data.geo_block.unique())

    for held_out in blocks:
        print(f"\n--- Holding out map area {held_out} ---")
        other_area = data.geo_block != held_out
        held_area = data.geo_block == held_out

        train = data[other_area & (data.forecast_origin <= train_end)].copy()
        validation = data[
            other_area
            & (data.forecast_origin >= validation_start)
            & (data.forecast_origin <= validation_end)
        ].copy()
        test = data[held_area & (data.forecast_origin >= test_start)].copy()

        if train.empty or validation.empty or test.empty:
            print("Skipping this area because a data section is empty.")
            continue
        if train.target.nunique() < 2 or validation.target.nunique() < 2 or test.target.nunique() < 2:
            print("Skipping this area because a data section has only one outcome type.")
            continue

        fold_rows.append({
            "held_out_area": held_out,
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "train_positive_rate": float(train.target.mean()),
            "validation_positive_rate": float(validation.target.mean()),
            "test_positive_rate": float(test.target.mean()),
            "test_start": test_start.isoformat(),
        })

        y_train = train.target.astype(int)
        y_val = validation.target.astype(int)
        y_test = test.target.astype(int)

        # Baseline: use only the past year's count of M4+ earthquakes in that cell.
        # Convert the count to a simple chance estimate for the next 30 days.
        for name in ["Random Forest", "LightGBM"]:
            print(f"Training {name}...")
            model = make_model(name)
            model.fit(train[FEATURES], y_train)
            val_p = model.predict_proba(validation[FEATURES])[:, 1]
            threshold = get_threshold(y_val, val_p)

            # Refit using all allowed earlier months from the three training areas.
            pre_test = data[
                other_area
                & (data.forecast_origin + pd.Timedelta(days=HORIZON_DAYS) <= test_start)
            ]
            final_model = make_model(name)
            final_model.fit(pre_test[FEATURES], pre_test.target.astype(int))
            test_p = final_model.predict_proba(test[FEATURES])[:, 1]
            metrics = score(y_test, test_p, threshold)
            result_rows.append({
                "held_out_area": held_out, "model": name,
                "test_rows": len(test), "test_positive_rate": float(y_test.mean()),
                **metrics,
            })
            for (_, row), probability in zip(test.iterrows(), test_p):
                prediction_rows.append({
                    "held_out_area": held_out,
                    "forecast_origin": row.forecast_origin,
                    "cell_lat": row.cell_lat, "cell_lon": row.cell_lon,
                    "actual_event": int(row.target),
                    "predicted_probability": float(probability),
                    "model": name,
                })
            print(f"  PR-AUC {metrics['pr_auc']:.4f}; F1 {metrics['f1']:.4f}")

        # Historical-rate baseline: based on M4+ event count in the previous year.
        # It does not learn from the held-out area's future labels.
        test_p = 1.0 - np.exp(
            -test["events_previous_365d"].to_numpy(dtype=float)
            * (HORIZON_DAYS / 365.0)
        )
        # Use the same validation-selected decision rule for a fair threshold comparison:
        # select it on the validation baseline for this fold.
        val_p = 1.0 - np.exp(
            -validation["events_previous_365d"].to_numpy(dtype=float)
            * (HORIZON_DAYS / 365.0)
        )
        baseline_threshold = get_threshold(y_val, val_p)
        metrics = score(y_test, test_p, baseline_threshold)
        result_rows.append({
            "held_out_area": held_out, "model": "Historical-rate baseline",
            "test_rows": len(test), "test_positive_rate": float(y_test.mean()),
            **metrics,
        })
        for (_, row), probability in zip(test.iterrows(), test_p):
            prediction_rows.append({
                "held_out_area": held_out,
                "forecast_origin": row.forecast_origin,
                "cell_lat": row.cell_lat, "cell_lon": row.cell_lon,
                "actual_event": int(row.target),
                "predicted_probability": float(probability),
                "model": "Historical-rate baseline",
            })
        print(f"  Historical baseline PR-AUC {metrics['pr_auc']:.4f}")

    results = pd.DataFrame(result_rows)
    if results.empty:
        raise RuntimeError(
            "No geographic area had enough positive and negative examples. "
            "See the printed messages; we may need to change the holdout design."
        )
    results.to_csv(output / "day7_geographic_holdout_results.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output / "day7_geographic_holdout_summary.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(output / "day7_geographic_holdout_predictions.csv", index=False)

    report = {
        "experiment": "Day 7 geographic holdout test",
        "source_catalogue": str(source),
        "grid_degrees": GRID_DEGREES,
        "forecast_horizon_days": HORIZON_DAYS,
        "target": "At least one earthquake of magnitude 4.0 or above in a grid cell in the next 30 days",
        "history_window_days": HISTORY_DAYS,
        "features": FEATURES,
        "geographic_holdout_method": "Four large map areas; one area excluded from training and validation in each round",
        "time_method": "Training uses earlier dates; validation uses a later period in the other three areas; test uses the final period in the held-out area",
        "purge_gap_days": HORIZON_DAYS,
        "validation_threshold": "F1 threshold chosen from validation predictions only",
        "folds": fold_rows,
        "results": result_rows,
        "important_limits": [
            "The study boundary is still a broad rectangle, not India's exact national boundary.",
            "The held-out areas are broad rectangular sections, not official Indian states or tectonic zones.",
            "This tests transfer to map areas not used for model fitting; it does not prove reliable earthquake prediction.",
            "The historical-rate baseline is a simple comparison, not a full physical earthquake model.",
            "Only four large geographic areas are tested, so results should be treated as an initial check."
        ],
    }
    (output / "day7_geographic_holdout_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("\nDAY 7 FINISHED")
    print(results[["held_out_area", "model", "pr_auc", "roc_auc", "f1", "brier_score"]].round(4).to_string(index=False))
    print(f"\nFiles saved in: {output}")


if __name__ == "__main__":
    main()
