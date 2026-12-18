"""Updated SHAP analysis for the corrected Random Forest model.

Run from the project root:
    python -m src.shap_analysis_updated

This script recreates the corrected chronological split and Random Forest settings.
It saves new results separately and does not overwrite the original Day 4 outputs.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from config import PROJECT_ROOT

DATA = PROJECT_ROOT / "data" / "processed" / "forecasting_dataset.csv"
OUT = PROJECT_ROOT / "research_results" / "shap_analysis_updated"
FEATURES = [
    "latitude_center",
    "longitude_center",
    "events_previous_30d",
    "events_previous_90d",
    "events_previous_365d",
    "mean_magnitude_previous_365d",
    "max_magnitude_previous_365d",
    "mean_depth_previous_365d",
    "days_since_last_event",
    "origin_month",
]
TARGET = "target_event_m4_next_30d"
HORIZON_DAYS = 30
SHAP_SAMPLE_SIZE = 600
RANDOM_STATE = 42


def get_positive_class_shap_values(shap_values, feature_count):
    """Handle different SHAP versions' binary-class output formats."""
    if isinstance(shap_values, list):
        values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        values = np.asarray(shap_values)
        if values.ndim == 3:
            # Common layouts: rows x features x classes, or classes x rows x features.
            if values.shape[-1] == 2:
                values = values[:, :, 1]
            elif values.shape[0] == 2:
                values = values[1, :, :]
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != feature_count:
        raise ValueError(f"Unexpected SHAP result shape: {values.shape}")
    return values


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not DATA.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA}\nRun: python -m src.forecast_dataset"
        )

    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "The SHAP package is not installed. Activate your .venv and run:\n"
            "python -m pip install shap"
        ) from exc

    df = pd.read_csv(DATA, parse_dates=["forecast_origin"])
    df["forecast_origin"] = pd.to_datetime(df["forecast_origin"], utc=True)
    df = df.dropna(subset=["forecast_origin", TARGET]).sort_values(
        ["forecast_origin", "grid_lat", "grid_lon"]
    ).reset_index(drop=True)

    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    origins = np.array(sorted(df["forecast_origin"].unique()))
    if len(origins) < 10:
        raise ValueError("Not enough forecast dates to create the chronological split.")

    test_start = pd.Timestamp(origins[int(len(origins) * 0.80)])
    train = df[
        df["forecast_origin"] + pd.Timedelta(days=HORIZON_DAYS) <= test_start
    ].copy()
    test = df[df["forecast_origin"] >= test_start].copy()

    if train.empty or test.empty:
        raise ValueError("Training or test data is empty after applying the 30-day gap.")

    X_train = train[FEATURES]
    y_train = train[TARGET].astype(int)
    X_test = test[FEATURES]
    y_test = test[TARGET].astype(int)

    print(f"Training rows: {len(train):,}")
    print(f"Test rows: {len(test):,}")
    print(f"Test starts: {test_start}")
    print(f"Test positive rate: {y_test.mean():.4%}")

    # Match the corrected main model's Random Forest settings exactly.
    model = Pipeline([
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

    print("\nTraining the corrected Random Forest model...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train, y_train)

    rng = np.random.default_rng(RANDOM_STATE)
    sample_n = min(SHAP_SAMPLE_SIZE, len(X_test))
    positions = np.sort(rng.choice(len(X_test), size=sample_n, replace=False))
    X_sample = X_test.iloc[positions].copy()

    imputer = model.named_steps["imputer"]
    estimator = model.named_steps["model"]
    X_explained = pd.DataFrame(
        imputer.transform(X_sample),
        columns=FEATURES,
        index=X_sample.index,
    )

    print(f"\nCalculating SHAP values for {sample_n:,} sampled test rows...")
    explainer = shap.TreeExplainer(estimator)
    raw_values = explainer.shap_values(X_explained)
    values = get_positive_class_shap_values(raw_values, len(FEATURES))

    importance = np.abs(values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": FEATURES,
        "mean_absolute_shap": importance,
    }).sort_values("mean_absolute_shap", ascending=False)
    importance_df.to_csv(OUT / "updated_shap_feature_importance.csv", index=False)

    # SHAP summary plot: shows both importance and whether feature values push
    # the model's output up or down.
    plt.figure()
    shap.summary_plot(
        values,
        X_explained,
        show=False,
        max_display=len(FEATURES),
    )
    plt.title("Updated SHAP Summary – Corrected Random Forest")
    plt.tight_layout()
    plt.savefig(OUT / "updated_shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()

    # Simple bar chart for easy comparison of feature importance.
    plot_df = importance_df.sort_values("mean_absolute_shap", ascending=True)
    plt.figure(figsize=(9, 6))
    plt.barh(plot_df["feature"], plot_df["mean_absolute_shap"])
    plt.xlabel("Average size of SHAP contribution")
    plt.ylabel("Feature")
    plt.title("Which Features Influenced the Random Forest Most?")
    plt.tight_layout()
    plt.savefig(OUT / "updated_shap_feature_importance.png", dpi=180)
    plt.close()

    report = {
        "analysis": "Updated SHAP explanation for corrected Random Forest",
        "dataset": str(DATA.relative_to(PROJECT_ROOT)),
        "test_start_utc": test_start.isoformat(),
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_positive_rate": float(y_test.mean()),
        "training_positive_rate": float(y_train.mean()),
        "purge_gap_days": HORIZON_DAYS,
        "features": FEATURES,
        "random_forest_settings": {
            "n_estimators": 200,
            "max_depth": 12,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "random_state": RANDOM_STATE,
        },
        "shap_test_sample_size": int(sample_n),
        "shap_package_version": getattr(shap, "__version__", "unknown"),
        "top_features_by_mean_absolute_shap": importance_df.head(5).to_dict(orient="records"),
        "interpretation_notes": [
            "SHAP describes how the fitted model used each feature when making predictions.",
            "SHAP does not show that a feature causes an earthquake.",
            "Explanations were calculated for a reproducible random sample of held-out test rows.",
            "The model and chronological split match the corrected main Random Forest analysis.",
            "The study area is a broad India-centred rectangle, not the exact political boundary of India.",
            "This is retrospective academic forecasting, not an operational earthquake warning system."
        ],
    }
    (OUT / "updated_shap_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nUPDATED SHAP ANALYSIS COMPLETED")
    print("\nTop 5 features by average SHAP contribution:")
    print(importance_df.head(5).to_string(index=False))
    print(f"\nFiles saved in: {OUT}")
    print("- updated_shap_feature_importance.csv")
    print("- updated_shap_summary.json")
    print("- updated_shap_summary.png")
    print("- updated_shap_feature_importance.png")


if __name__ == "__main__":
    main()
