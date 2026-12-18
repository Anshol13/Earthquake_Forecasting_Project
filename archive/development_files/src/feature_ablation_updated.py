"""Updated feature ablation using the corrected forecasting dataset.

Run from the project root:
    python -m src.feature_ablation_updated

This script does not overwrite the original Day 5 results.
"""
import json
import warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from config import PROJECT_ROOT

DATA = PROJECT_ROOT / "data" / "processed" / "forecasting_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "research_results" / "feature_ablation"

TARGET = "target_event_m4_next_30d"
HORIZON_DAYS = 30
RANDOM_STATE = 42

# These are the same 10 input features used by the corrected main model.
GEOGRAPHY_FEATURES = ["latitude_center", "longitude_center"]
HISTORY_FEATURES = [
    "events_previous_30d",
    "events_previous_90d",
    "events_previous_365d",
    "mean_magnitude_previous_365d",
    "max_magnitude_previous_365d",
    "mean_depth_previous_365d",
    "days_since_last_event",
]
TIME_FEATURES = ["origin_month"]

FEATURE_GROUPS = {
    "Full model": GEOGRAPHY_FEATURES + HISTORY_FEATURES + TIME_FEATURES,
    "Without geography": HISTORY_FEATURES + TIME_FEATURES,
    "Without historical seismicity": GEOGRAPHY_FEATURES + TIME_FEATURES,
    "Historical seismicity only": HISTORY_FEATURES,
    "Geography only": GEOGRAPHY_FEATURES,
}


def make_model():
    """Use the same Random Forest settings as the corrected main model."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            max_features="sqrt",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )),
    ])


def calculate_metrics(y_true, probabilities):
    probabilities = np.clip(
        np.asarray(probabilities, dtype=float), 1e-7, 1 - 1e-7
    )
    predicted = (probabilities >= 0.5).astype(int)
    return {
        "accuracy_at_0_5": float(accuracy_score(y_true, predicted)),
        "precision_at_0_5": float(
            precision_score(y_true, predicted, zero_division=0)
        ),
        "recall_at_0_5": float(
            recall_score(y_true, predicted, zero_division=0)
        ),
        "f1_at_0_5": float(f1_score(y_true, predicted, zero_division=0)),
        "pr_auc_average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "mean_predicted_probability": float(np.mean(probabilities)),
        "positive_prevalence": float(np.mean(y_true)),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(
            y_true, predicted, labels=[0, 1]
        ).ravel().tolist(),
    }


def main():
    if not DATA.exists():
        raise FileNotFoundError(
            f"Corrected dataset not found: {DATA}\n"
            "Run python -m src.forecast_dataset first."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA, parse_dates=["forecast_origin"])
    df["forecast_origin"] = pd.to_datetime(
        df["forecast_origin"], utc=True
    )

    all_features = sorted({
        feature
        for feature_list in FEATURE_GROUPS.values()
        for feature in feature_list
    })
    required = all_features + [TARGET, "forecast_origin", "grid_lat", "grid_lon"]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.dropna(subset=["forecast_origin", TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    df = df.sort_values(
        ["forecast_origin", "grid_lat", "grid_lon"]
    ).reset_index(drop=True)

    origins = np.array(sorted(df["forecast_origin"].unique()))
    if len(origins) < 20:
        raise ValueError("Not enough monthly forecast dates for a time-based split.")

    # Match the corrected main model's 80% chronological split.
    test_start = pd.Timestamp(origins[int(len(origins) * 0.80)])

    # Remove training rows whose 30-day future target window reaches the test.
    train = df[
        df["forecast_origin"] + pd.Timedelta(days=HORIZON_DAYS) <= test_start
    ].copy()
    test = df[df["forecast_origin"] >= test_start].copy()

    if train.empty or test.empty:
        raise ValueError("Training or test period is empty after the 30-day gap.")

    y_train = train[TARGET].astype(int)
    y_test = test[TARGET].astype(int)
    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError("Both training and test data must contain positive and negative cases.")

    print(f"Dataset: {DATA}")
    print(f"Test period starts: {test_start}")
    print(f"Last training forecast date: {train.forecast_origin.max()}")
    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Training positive rate: {y_train.mean():.4%}")
    print(f"Test positive rate: {y_test.mean():.4%}")
    print("\nRunning updated Random Forest feature ablation...")

    result_rows = []
    prediction_frames = []

    for group_name, features in FEATURE_GROUPS.items():
        print(f"\n{group_name}: {len(features)} features")
        model = make_model()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(train[features], y_train)

        probabilities = model.predict_proba(test[features])[:, 1]
        metrics = calculate_metrics(y_test, probabilities)

        result_rows.append({
            "model": "Random Forest",
            "feature_group": group_name,
            "number_of_features": len(features),
            "features": ";".join(features),
            **metrics,
        })

        predictions = test[
            ["forecast_origin", "grid_lat", "grid_lon"]
        ].copy()
        predictions["actual"] = y_test.to_numpy()
        predictions["feature_group"] = group_name
        predictions["predicted_probability"] = probabilities
        predictions["predicted_class_at_0_5"] = (
            probabilities >= 0.5
        ).astype(int)
        prediction_frames.append(predictions)

        print(
            f"PR-AUC={metrics['pr_auc_average_precision']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']:.4f} | "
            f"F1={metrics['f1_at_0_5']:.4f} | "
            f"Brier={metrics['brier_score']:.4f}"
        )

    comparison = pd.DataFrame(result_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)

    comparison.to_csv(
        OUTPUT_DIR / "updated_feature_ablation_comparison.csv", index=False
    )
    predictions.to_csv(
        OUTPUT_DIR / "updated_feature_ablation_predictions.csv", index=False
    )

    full = comparison[
        comparison["feature_group"] == "Full model"
    ].iloc[0]
    delta_rows = []
    for _, row in comparison.iterrows():
        delta_rows.append({
            "feature_group": row["feature_group"],
            "pr_auc_change_vs_full": float(
                row["pr_auc_average_precision"]
                - full["pr_auc_average_precision"]
            ),
            "roc_auc_change_vs_full": float(
                row["roc_auc"] - full["roc_auc"]
            ),
            "f1_change_vs_full": float(
                row["f1_at_0_5"] - full["f1_at_0_5"]
            ),
            "brier_change_vs_full": float(
                row["brier_score"] - full["brier_score"]
            ),
        })
    pd.DataFrame(delta_rows).to_csv(
        OUTPUT_DIR / "updated_feature_ablation_deltas.csv", index=False
    )

    report = {
        "experiment": "Updated feature ablation on corrected forecasting dataset",
        "dataset": str(DATA),
        "target": TARGET,
        "grid_resolution_degrees": 2.0,
        "forecast_horizon_days": HORIZON_DAYS,
        "test_start_utc": test_start.isoformat(),
        "last_training_origin_utc": train.forecast_origin.max().isoformat(),
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "training_prevalence": float(y_train.mean()),
        "test_prevalence": float(y_test.mean()),
        "purge_gap_days": HORIZON_DAYS,
        "model": {
            "name": "Random Forest",
            "n_estimators": 200,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "random_state": RANDOM_STATE,
        },
        "feature_groups": FEATURE_GROUPS,
        "results": result_rows,
        "interpretation_cautions": [
            "Feature ablation measures predictive contribution within this dataset and split; it does not establish cause and effect.",
            "The geographic and historical groups may contain related information.",
            "A single chronological test period does not establish performance across every future period.",
            "The study area is a broad India-centred rectangle, not the exact political boundary of India.",
            "This is retrospective academic forecasting, not an operational earthquake warning system.",
        ],
    }

    (OUTPUT_DIR / "updated_feature_ablation_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nUPDATED FEATURE ABLATION COMPLETE")
    print(comparison[[
        "feature_group",
        "number_of_features",
        "pr_auc_average_precision",
        "roc_auc",
        "f1_at_0_5",
        "brier_score",
    ]].round(5).to_string(index=False))
    print(f"\nSaved results to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
