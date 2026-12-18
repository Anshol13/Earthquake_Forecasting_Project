"""Day 5: feature ablation study for Random Forest and LightGBM.

All experiments use the same chronological test period and a 30-day purge
between the training label windows and test period. The test set is used only
for final evaluation; no feature group is selected using test results.
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from config import PROJECT_ROOT

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:
    raise ImportError(
        "LightGBM is not installed. Activate .venv and run: "
        "python -m pip install lightgbm"
    ) from exc

TARGET = "target_event_m4_next_30d"
HORIZON_DAYS = 30
RANDOM_STATE = 42

GEO_FEATURES = [
    "grid_lat", "grid_lon", "latitude_center", "longitude_center"
]
HISTORY_FEATURES = [
    "events_previous_30d", "events_previous_90d", "events_previous_365d",
    "mean_magnitude_previous_365d", "max_magnitude_previous_365d",
    "mean_depth_previous_365d", "days_since_last_event"
]
TIME_FEATURES = ["origin_month"]
ALL_FEATURES = GEO_FEATURES + HISTORY_FEATURES + TIME_FEATURES

FEATURE_GROUPS = {
    "Full model": ALL_FEATURES,
    "Without geography": HISTORY_FEATURES + TIME_FEATURES,
    "Without historical seismicity": GEO_FEATURES + TIME_FEATURES,
    "Historical seismicity only": HISTORY_FEATURES,
    "Geography only": GEO_FEATURES,
}

def locate_dataset():
    candidates = [
        PROJECT_ROOT / "data" / "processed" / "forecasting_dataset.csv",
        PROJECT_ROOT / "forecasting_dataset.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "forecasting_dataset.csv not found. Expected data/processed/forecasting_dataset.csv "
        "or a copy in the project root."
    )

def make_model(model_name):
    if model_name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    elif model_name == "LightGBM":
        estimator = LGBMClassifier(
            n_estimators=250,
            num_leaves=15,
            learning_rate=0.03,
            min_child_samples=60,
            objective="binary",
            verbosity=-1,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ("model", estimator),
    ])

def calculate_metrics(y_true, probability):
    probability = np.clip(np.asarray(probability, dtype=float), 1e-7, 1 - 1e-7)
    predicted = (probability >= 0.5).astype(int)
    return {
        "accuracy_at_0_5": float(accuracy_score(y_true, predicted)),
        "precision_at_0_5": float(precision_score(y_true, predicted, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_true, predicted, zero_division=0)),
        "f1_at_0_5": float(f1_score(y_true, predicted, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "brier_score": float(brier_score_loss(y_true, probability)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "mean_predicted_probability": float(probability.mean()),
        "positive_prevalence": float(np.mean(y_true)),
    }

def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    data_path = locate_dataset()
    output_dir = PROJECT_ROOT / "outputs" / "evaluation"
    model_dir = PROJECT_ROOT / "models"
    figures_dir = PROJECT_ROOT / "outputs" / "figures"
    reports_dir = PROJECT_ROOT / "outputs" / "reports"
    for folder in (output_dir, model_dir, figures_dir, reports_dir):
        folder.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, parse_dates=["forecast_origin"])
    df["forecast_origin"] = pd.to_datetime(df["forecast_origin"], utc=True)
    required = ALL_FEATURES + [TARGET, "forecast_origin"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Forecast dataset is missing columns: {missing}")
    df = df.dropna(subset=["forecast_origin", TARGET]).sort_values(
        ["forecast_origin", "grid_lat", "grid_lon"]
    ).reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)

    origins = np.array(sorted(df["forecast_origin"].unique()))
    if len(origins) < 20:
        raise ValueError("Not enough monthly forecast origins for this chronological experiment.")
    test_start = pd.Timestamp(origins[int(len(origins) * 0.80)])
    # Purge the last 30 days of training origins because their target windows
    # could overlap the beginning of the test period.
    train = df[
        df["forecast_origin"] + pd.Timedelta(days=HORIZON_DAYS) <= test_start
    ].copy()
    test = df[df["forecast_origin"] >= test_start].copy()

    if train.empty or test.empty:
        raise ValueError("Training or test partition is empty after applying the 30-day purge.")
    y_train = train[TARGET].astype(int)
    y_test = test[TARGET].astype(int)
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Training and test partitions must each contain both target classes.")

    print(f"Dataset: {data_path}")
    print(f"Test period starts: {test_start}")
    print(f"Training rows after 30-day purge: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Training prevalence: {y_train.mean():.4%}")
    print(f"Test prevalence: {y_test.mean():.4%}")
    print("\nRunning feature ablation experiments...")

    rows = []
    prediction_rows = []
    for model_name in ["Random Forest", "LightGBM"]:
        for group_name, features in FEATURE_GROUPS.items():
            print(f"\n{model_name} | {group_name} | {len(features)} features")
            model = make_model(model_name)
            model.fit(train[features], y_train)
            probabilities = model.predict_proba(test[features])[:, 1]
            metrics = calculate_metrics(y_test, probabilities)
            row = {
                "model": model_name,
                "feature_group": group_name,
                "number_of_features": len(features),
                "features": ";".join(features),
                **metrics,
            }
            rows.append(row)
            print(
                f"PR-AUC={metrics['pr_auc_average_precision']:.4f} | "
                f"ROC-AUC={metrics['roc_auc']:.4f} | "
                f"F1={metrics['f1_at_0_5']:.4f} | "
                f"Brier={metrics['brier_score']:.4f}"
            )

            # Save per-experiment predictions to permit later spatial/time analysis.
            subset = test[["forecast_origin", "grid_lat", "grid_lon"]].copy()
            subset["actual"] = y_test.to_numpy()
            subset["model"] = model_name
            subset["feature_group"] = group_name
            subset["predicted_probability"] = probabilities
            subset["predicted_class_at_0_5"] = (probabilities >= 0.5).astype(int)
            prediction_rows.append(subset)

    comparison = pd.DataFrame(rows)
    comparison.to_csv(output_dir / "day5_ablation_comparison.csv", index=False)
    pd.concat(prediction_rows, ignore_index=True).to_csv(
        output_dir / "day5_ablation_predictions.csv", index=False
    )

    # Compare each reduced feature set with that model's full-feature result.
    deltas = []
    for model_name in ["Random Forest", "LightGBM"]:
        full = comparison[
            (comparison.model == model_name) & (comparison.feature_group == "Full model")
        ].iloc[0]
        for _, item in comparison[comparison.model == model_name].iterrows():
            deltas.append({
                "model": model_name,
                "feature_group": item.feature_group,
                "pr_auc_change_vs_full": float(item.pr_auc_average_precision - full.pr_auc_average_precision),
                "roc_auc_change_vs_full": float(item.roc_auc - full.roc_auc),
                "f1_change_vs_full": float(item.f1_at_0_5 - full.f1_at_0_5),
                "brier_change_vs_full": float(item.brier_score - full.brier_score),
            })
    pd.DataFrame(deltas).to_csv(output_dir / "day5_ablation_deltas.csv", index=False)

    report = {
        "experiment": "Day 5 feature ablation",
        "dataset": str(data_path),
        "target": TARGET,
        "test_start_utc": test_start.isoformat(),
        "purge_gap_days": HORIZON_DAYS,
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "training_prevalence": float(y_train.mean()),
        "test_prevalence": float(y_test.mean()),
        "feature_groups": FEATURE_GROUPS,
        "models": ["Random Forest", "LightGBM"],
        "metrics": rows,
        "interpretation_cautions": [
            "Ablation measures predictive contribution within this dataset and split; it does not establish causation.",
            "Geographical and historical feature groups can contain correlated or overlapping information.",
            "A single chronological holdout does not establish robustness across all future periods.",
            "The broad study area is an India-centred rectangle, not the exact political boundary of India.",
            "This is retrospective academic forecasting, not an operational earthquake warning system."
        ],
    }
    (output_dir / "day5_ablation_metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    try:
        import matplotlib.pyplot as plt
        for metric, title, filename in [
            ("pr_auc_average_precision", "PR-AUC by feature group", "day5_ablation_pr_auc.png"),
            ("roc_auc", "ROC-AUC by feature group", "day5_ablation_roc_auc.png"),
            ("brier_score", "Brier score by feature group (lower is better)", "day5_ablation_brier.png"),
        ]:
            pivot = comparison.pivot(index="feature_group", columns="model", values=metric)
            ax = pivot.plot(kind="bar", figsize=(11, 6))
            ax.set_title(title)
            ax.set_ylabel(metric)
            ax.set_xlabel("")
            plt.xticks(rotation=20, ha="right")
            plt.tight_layout()
            plt.savefig(figures_dir / filename, dpi=180)
            plt.close()
    except Exception as exc:
        print(f"Chart generation skipped: {exc}")

    print("\nDAY 5 FEATURE ABLATION COMPLETE")
    print(comparison[[
        "model", "feature_group", "pr_auc_average_precision",
        "roc_auc", "f1_at_0_5", "brier_score"
    ]].round(4).to_string(index=False))
    print(f"\nSaved results to: {output_dir}")

if __name__ == "__main__":
    main()
