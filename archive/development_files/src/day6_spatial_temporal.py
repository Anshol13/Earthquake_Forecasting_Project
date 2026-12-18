"""Day 6: spatial-resolution and forecast-horizon robustness experiments.

Tests grid sizes 1, 2 and 3 degrees against horizons 7, 30 and 90 days.
For every configuration, uses chronological train/validation/test blocks with
a purge gap equal to the forecast horizon. Validation chooses the F1 threshold;
the final test block is used only once for evaluation.

To keep the feature design non-redundant, each cell is represented by one
latitude-centre and one longitude-centre feature (not duplicated grid and
centre coordinates).
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
    precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from config import PROJECT_ROOT

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:
    raise ImportError(
        "LightGBM is required. Activate your .venv and run: "
        "python -m pip install lightgbm"
    ) from exc

GRID_SIZES = [1.0, 2.0, 3.0]
HORIZONS = [7, 30, 90]
TARGET_MAGNITUDE = 4.0
HISTORY_DAYS = 365
RANDOM_STATE = 42
FEATURES = [
    "latitude_center", "longitude_center",
    "events_previous_30d", "events_previous_90d", "events_previous_365d",
    "mean_magnitude_previous_365d", "max_magnitude_previous_365d",
    "mean_depth_previous_365d", "days_since_last_event", "origin_month",
]

def locate_catalogue():
    candidates = [
        PROJECT_ROOT / "data" / "processed" / "earthquake_data_clean.csv",
        PROJECT_ROOT / "data" / "raw" / "usgs_india_region_raw.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find earthquake_data_clean.csv in data/processed or "
        "usgs_india_region_raw.csv in data/raw. Complete Day 1 first."
    )

def make_forecast_dataset(catalogue, grid_deg, horizon_days, region):
    min_lat, max_lat = region["min_latitude"], region["max_latitude"]
    min_lon, max_lon = region["min_longitude"], region["max_longitude"]
    df = catalogue.copy()
    df = df[
        df.latitude.between(min_lat, max_lat)
        & df.longitude.between(min_lon, max_lon)
    ].copy()
    df["cell_lat"] = min_lat + np.floor((df.latitude - min_lat) / grid_deg) * grid_deg
    df["cell_lon"] = min_lon + np.floor((df.longitude - min_lon) / grid_deg) * grid_deg
    df = df[
        df.cell_lat.between(min_lat, max_lat-grid_deg)
        & df.cell_lon.between(min_lon, max_lon-grid_deg)
    ].copy()

    grid = [
        (float(lat), float(lon))
        for lat in np.arange(min_lat, max_lat, grid_deg)
        for lon in np.arange(min_lon, max_lon, grid_deg)
    ]
    groups = {}
    df["time_ns"] = df.event_time.astype("int64")
    for key, group in df.groupby(["cell_lat", "cell_lon"]):
        groups[(float(key[0]), float(key[1]))] = group.sort_values("time_ns")

    first_origin = (
        df.event_time.min() + pd.Timedelta(days=HISTORY_DAYS)
    ).tz_convert("UTC").tz_localize(None).to_period("M").to_timestamp().tz_localize("UTC")
    last_origin = df.event_time.max().floor("D") - pd.Timedelta(days=horizon_days)
    origins = pd.date_range(first_origin, last_origin, freq="MS", tz="UTC")
    if len(origins) < 36:
        raise ValueError(
            f"Only {len(origins)} monthly origins for grid={grid_deg}, "
            f"horizon={horizon_days}; at least 36 are required."
        )

    ns_day = 86_400_000_000_000
    rows = []
    for cell_lat, cell_lon in grid:
        group = groups.get((cell_lat, cell_lon))
        if group is None:
            times = np.array([], dtype=np.int64)
            mags = np.array([], dtype=float)
            depths = np.array([], dtype=float)
        else:
            times = group.time_ns.to_numpy(dtype=np.int64)
            mags = group.magnitude.to_numpy(dtype=float)
            depths = group.depth_km.to_numpy(dtype=float)
        target_times = times[mags >= TARGET_MAGNITUDE]

        for origin in origins:
            t = origin.value
            left30 = np.searchsorted(times, t-30*ns_day, side="left")
            left90 = np.searchsorted(times, t-90*ns_day, side="left")
            left365 = np.searchsorted(times, t-HISTORY_DAYS*ns_day, side="left")
            right = np.searchsorted(times, t, side="left")
            recent_mags = mags[left365:right]
            recent_depths = depths[left365:right]
            valid_depths = recent_depths[np.isfinite(recent_depths)]
            days_since = (
                (t-times[right-1])/ns_day if right > left365 else HISTORY_DAYS+1
            )
            y0 = np.searchsorted(target_times, t, side="left")
            y1 = np.searchsorted(
                target_times, t+horizon_days*ns_day, side="left"
            )
            rows.append({
                "forecast_origin": origin,
                "latitude_center": cell_lat + grid_deg/2,
                "longitude_center": cell_lon + grid_deg/2,
                "events_previous_30d": int(right-left30),
                "events_previous_90d": int(right-left90),
                "events_previous_365d": int(right-left365),
                "mean_magnitude_previous_365d": (
                    float(np.nanmean(recent_mags)) if len(recent_mags) else 0.0
                ),
                "max_magnitude_previous_365d": (
                    float(np.nanmax(recent_mags)) if len(recent_mags) else 0.0
                ),
                "mean_depth_previous_365d": (
                    float(np.nanmean(valid_depths)) if len(valid_depths) else 0.0
                ),
                "days_since_last_event": float(days_since),
                "origin_month": int(origin.month),
                "target": int(y1 > y0),
            })
    result = pd.DataFrame(rows).sort_values(
        ["forecast_origin", "latitude_center", "longitude_center"]
    ).reset_index(drop=True)
    return result

def split_chronologically(data, horizon_days):
    origins = np.array(sorted(data.forecast_origin.unique()))
    if len(origins) < 36:
        raise ValueError("Not enough monthly origins for chronological train/validation/test.")
    validation_start = pd.Timestamp(origins[int(len(origins)*0.70)])
    test_start = pd.Timestamp(origins[int(len(origins)*0.80)])
    train = data[
        data.forecast_origin + pd.Timedelta(days=horizon_days) <= validation_start
    ].copy()
    validation = data[
        (data.forecast_origin >= validation_start)
        & (data.forecast_origin + pd.Timedelta(days=horizon_days) <= test_start)
    ].copy()
    test = data[data.forecast_origin >= test_start].copy()
    if any(part.empty for part in [train, validation, test]):
        raise ValueError("A data partition is empty after applying the horizon-specific purge.")
    for name, part in [("training", train), ("validation", validation), ("test", test)]:
        if part.target.nunique() < 2:
            raise ValueError(
                f"{name} partition contains only one target class for this configuration. "
                "This is a data limitation; do not silently alter the split."
            )
    return train, validation, test, validation_start, test_start

def make_model(name):
    if name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=5,
            max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE
        )
    else:
        estimator = LGBMClassifier(
            n_estimators=250, num_leaves=15, learning_rate=0.03,
            min_child_samples=60, objective="binary", verbosity=-1,
            n_jobs=-1, random_state=RANDOM_STATE
        )
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ("model", estimator),
    ])

def choose_f1_threshold(y, probability):
    precision, recall, thresholds = precision_recall_curve(y, probability)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2*precision[:-1]*recall[:-1] / (precision[:-1]+recall[:-1]+1e-12)
    return float(thresholds[int(np.nanargmax(f1))])

def evaluate(y, probability, threshold):
    probability = np.clip(np.asarray(probability), 1e-7, 1-1e-7)
    predicted = (probability >= threshold).astype(int)
    return {
        "threshold_selected_on_validation": float(threshold),
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0,1])),
    }

def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    from config import STUDY_REGION
    catalogue_path = locate_catalogue()
    catalogue = pd.read_csv(catalogue_path, parse_dates=["event_time"])
    catalogue["event_time"] = pd.to_datetime(
        catalogue.event_time, utc=True, errors="coerce"
    )
    for col in ["latitude", "longitude", "magnitude", "depth_km"]:
        catalogue[col] = pd.to_numeric(catalogue[col], errors="coerce")
    catalogue = catalogue.dropna(
        subset=["event_time", "latitude", "longitude", "magnitude"]
    ).sort_values("event_time").reset_index(drop=True)

    output = PROJECT_ROOT / "outputs" / "evaluation"
    figures = PROJECT_ROOT / "outputs" / "figures"
    reports = PROJECT_ROOT / "outputs" / "reports"
    datasets = PROJECT_ROOT / "data" / "processed" / "day6_sensitivity"
    for folder in [output, figures, reports, datasets]:
        folder.mkdir(parents=True, exist_ok=True)

    all_results = []
    fold_summary = []
    for grid_deg in GRID_SIZES:
        for horizon in HORIZONS:
            label = f"grid_{grid_deg:g}deg_horizon_{horizon}d"
            print(f"\n{'='*68}\nBuilding {label}\n{'='*68}")
            dataset = make_forecast_dataset(catalogue, grid_deg, horizon, STUDY_REGION)
            dataset_path = datasets / f"{label}.csv"
            dataset.to_csv(dataset_path, index=False)
            train, validation, test, val_start, test_start = split_chronologically(
                dataset, horizon
            )
            y_train = train.target.astype(int)
            y_val = validation.target.astype(int)
            y_test = test.target.astype(int)
            print(
                f"Rows train/validation/test: {len(train):,}/"
                f"{len(validation):,}/{len(test):,}; "
                f"test starts {test_start}; prevalence {y_test.mean():.4f}"
            )
            fold_summary.append({
                "grid_degrees": grid_deg, "horizon_days": horizon,
                "rows_total": len(dataset), "train_rows": len(train),
                "validation_rows": len(validation), "test_rows": len(test),
                "validation_start": val_start.isoformat(),
                "test_start": test_start.isoformat(),
                "train_prevalence": float(y_train.mean()),
                "validation_prevalence": float(y_val.mean()),
                "test_prevalence": float(y_test.mean()),
            })

            for model_name in ["Random Forest", "LightGBM"]:
                print(f"Training {model_name} for {label}")
                model = make_model(model_name)
                model.fit(train[FEATURES], y_train)
                val_probability = model.predict_proba(validation[FEATURES])[:,1]
                threshold = choose_f1_threshold(y_val, val_probability)

                # Refit on all pre-test rows that pass the horizon purge.
                pre_test = dataset[
                    dataset.forecast_origin + pd.Timedelta(days=horizon) <= test_start
                ].copy()
                final_model = make_model(model_name)
                final_model.fit(pre_test[FEATURES], pre_test.target.astype(int))
                test_probability = final_model.predict_proba(test[FEATURES])[:,1]
                metrics = evaluate(y_test, test_probability, threshold)
                all_results.append({
                    "grid_degrees": grid_deg,
                    "forecast_horizon_days": horizon,
                    "model": model_name,
                    "feature_count": len(FEATURES),
                    "test_prevalence": float(y_test.mean()),
                    **metrics,
                })
                print(
                    f"PR-AUC={metrics['pr_auc_average_precision']:.4f} | "
                    f"ROC-AUC={metrics['roc_auc']:.4f} | "
                    f"F1={metrics['f1']:.4f} | "
                    f"Brier={metrics['brier_score']:.4f}"
                )

    results = pd.DataFrame(all_results)
    results.to_csv(output / "day6_spatial_temporal_comparison.csv", index=False)
    pd.DataFrame(fold_summary).to_csv(
        output / "day6_dataset_partition_summary.csv", index=False
    )
    report = {
        "experiment": "Day 6 spatial-resolution and forecast-horizon sensitivity",
        "source_catalogue": str(catalogue_path),
        "study_region": STUDY_REGION,
        "grid_resolutions_degrees": GRID_SIZES,
        "forecast_horizons_days": HORIZONS,
        "target_magnitude_threshold": TARGET_MAGNITUDE,
        "history_window_days": HISTORY_DAYS,
        "features": FEATURES,
        "models": ["Random Forest", "LightGBM"],
        "split_method": "Chronological 70% train / next 10% validation / final 20% test by monthly origins",
        "purge_gap": "Each partition boundary uses a purge equal to the relevant forecast horizon",
        "threshold_selection": "F1 threshold selected on validation predictions; final test used only for evaluation",
        "partitions": fold_summary,
        "results": all_results,
        "limitations": [
            "The study area remains the India-centred rectangle defined in config.py, not an exact India political boundary.",
            "This experiment tests future periods in the same set of grid locations; it is not a spatially held-out geographic generalisation test.",
            "The grid-cell observations share time periods and are not statistically independent.",
            "A single final temporal holdout per configuration does not establish performance across all possible future periods.",
            "This is retrospective academic forecasting, not an operational earthquake warning system."
        ],
    }
    (output / "day6_spatial_temporal_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    try:
        import matplotlib.pyplot as plt
        for metric, title, filename in [
            ("pr_auc_average_precision", "PR-AUC across grid sizes and forecast horizons", "day6_pr_auc_sensitivity.png"),
            ("roc_auc", "ROC-AUC across grid sizes and forecast horizons", "day6_roc_auc_sensitivity.png"),
            ("brier_score", "Brier score across grid sizes and forecast horizons", "day6_brier_sensitivity.png"),
        ]:
            for model_name in ["Random Forest", "LightGBM"]:
                subset = results[results.model == model_name]
                pivot = subset.pivot(
                    index="grid_degrees", columns="forecast_horizon_days", values=metric
                )
                ax = pivot.plot(kind="bar", figsize=(10,6))
                ax.set_title(f"{title} – {model_name}")
                ax.set_ylabel(metric)
                ax.set_xlabel("Grid resolution (degrees)")
                ax.legend(title="Horizon (days)")
                plt.tight_layout()
                safe = model_name.lower().replace(" ", "_")
                plt.savefig(figures / f"{filename.replace('.png','')}_{safe}.png", dpi=180)
                plt.close()
    except Exception as exc:
        print(f"Chart generation skipped: {exc}")

    print("\nDAY 6 COMPLETED")
    print(results[[
        "grid_degrees", "forecast_horizon_days", "model",
        "pr_auc_average_precision", "roc_auc", "f1", "brier_score"
    ]].round(4).to_string(index=False))
    print(f"\nResults saved in: {output}")

if __name__ == "__main__":
    main()
