"""Day 4: explainability and probability reliability analysis.

Loads Day 3 tree models, recreates the same chronological test period,
then produces SHAP explanations and calibration diagnostics.
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss
from config import PROJECT_ROOT

DATA = PROJECT_ROOT / "data" / "processed" / "forecasting_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
OUT = PROJECT_ROOT / "outputs" / "evaluation"
FIG = PROJECT_ROOT / "outputs" / "figures"
REPORTS = PROJECT_ROOT / "outputs" / "reports"

FEATURES = [
    "grid_lat", "grid_lon", "latitude_center", "longitude_center",
    "events_previous_30d", "events_previous_90d", "events_previous_365d",
    "mean_magnitude_previous_365d", "max_magnitude_previous_365d",
    "mean_depth_previous_365d", "days_since_last_event", "origin_month",
]
TARGET = "target_event_m4_next_30d"
HORIZON_DAYS = 30
SHAP_SAMPLE_SIZE = 600
RANDOM_STATE = 42

def main():
    for folder in (OUT, FIG, REPORTS):
        folder.mkdir(parents=True, exist_ok=True)
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    df = pd.read_csv(DATA, parse_dates=["forecast_origin"])
    df["forecast_origin"] = pd.to_datetime(df["forecast_origin"], utc=True)
    df = df.dropna(subset=["forecast_origin", TARGET]).sort_values(
        ["forecast_origin", "grid_lat", "grid_lon"]
    ).reset_index(drop=True)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    origins = np.array(sorted(df.forecast_origin.unique()))
    test_start = pd.Timestamp(origins[int(len(origins) * 0.80)])
    test = df[df.forecast_origin >= test_start].copy()
    # Match Day 3's final training boundary: exclude training rows whose
    # 30-day outcome windows would extend into the test period.
    final_train = df[df.forecast_origin + pd.Timedelta(days=HORIZON_DAYS) <= test_start].copy()
    X_test = test[FEATURES]
    y_test = test[TARGET].astype(int).to_numpy()

    print(f"Day 3 test start: {test_start}")
    print(f"Final training rows: {len(final_train):,}; test rows: {len(test):,}")
    print(f"Test positive prevalence: {y_test.mean():.4f}")

    # Load Day 3 artifacts. Model file contains model, feature order and threshold.
    model_specs = {
        "Random Forest": MODEL_DIR / "random_forest_day3.joblib",
        "XGBoost": MODEL_DIR / "xgboost_day3.joblib",
        "LightGBM": MODEL_DIR / "lightgbm_day3.joblib",
    }
    loaded = {}
    for name, path in model_specs.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run Day 3 successfully first and ensure its model files are in models/."
            )
        artifact = joblib.load(path)
        if artifact.get("features") != FEATURES:
            raise ValueError(f"Feature order in {path.name} differs from Day 4 configuration.")
        loaded[name] = artifact

    # Calibration analysis on held-out test data.
    calibration_rows = []
    plt.figure(figsize=(8, 7))
    plt.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    for name, artifact in loaded.items():
        model = artifact["model"]
        prob = np.clip(model.predict_proba(X_test)[:, 1], 1e-7, 1 - 1e-7)
        frac_positive, mean_predicted = calibration_curve(
            y_test, prob, n_bins=10, strategy="quantile"
        )
        plt.plot(mean_predicted, frac_positive, marker="o", label=name)
        calibration_rows.append({
            "model": name,
            "brier_score": float(brier_score_loss(y_test, prob)),
            "log_loss": float(log_loss(y_test, prob, labels=[0, 1])),
            "test_prevalence": float(y_test.mean()),
            "mean_predicted_probability": float(prob.mean()),
        })
        curve = pd.DataFrame({
            "mean_predicted_probability": mean_predicted,
            "observed_event_fraction": frac_positive,
        })
        curve.to_csv(OUT / f"calibration_curve_{name.lower().replace(' ', '_')}.csv", index=False)

    plt.xlabel("Mean predicted probability")
    plt.ylabel("Observed event frequency")
    plt.title("Probability calibration on chronological test set")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "day4_calibration_curves.png", dpi=180)
    plt.close()
    pd.DataFrame(calibration_rows).to_csv(OUT / "day4_calibration_metrics.csv", index=False)

    # SHAP explanations for tree models, using a fixed random sample from test rows.
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "SHAP is not installed. Activate .venv and run: python -m pip install shap"
        ) from exc

    rng = np.random.default_rng(RANDOM_STATE)
    sample_n = min(SHAP_SAMPLE_SIZE, len(X_test))
    sample_positions = np.sort(rng.choice(len(X_test), size=sample_n, replace=False))
    X_sample = X_test.iloc[sample_positions].copy()
    shap_summary = []

    for name, artifact in loaded.items():
        print(f"Calculating SHAP values for {name} ({sample_n} test rows)...")
        pipeline = artifact["model"]
        estimator = pipeline.named_steps["model"]
        # Day 3 pipelines use a constant-zero imputer; transform before TreeExplainer.
        imputer = pipeline.named_steps["imputer"]
        X_transformed = pd.DataFrame(
            imputer.transform(X_sample), columns=FEATURES, index=X_sample.index
        )
        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer.shap_values(X_transformed)

        # Binary classifiers may return a list [class0, class1] or a 3D array.
        if isinstance(shap_values, list):
            values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        else:
            values = np.asarray(shap_values)
            if values.ndim == 3:
                values = values[:, :, 1]
        values = np.asarray(values)
        if values.ndim != 2 or values.shape[1] != len(FEATURES):
            raise ValueError(f"Unexpected SHAP output shape for {name}: {values.shape}")

        mean_abs = np.abs(values).mean(axis=0)
        for feature, importance in zip(FEATURES, mean_abs):
            shap_summary.append({
                "model": name,
                "feature": feature,
                "mean_absolute_shap": float(importance),
            })

        safe = name.lower().replace(" ", "_")
        plt.figure()
        shap.summary_plot(values, X_transformed, show=False, max_display=len(FEATURES))
        plt.title(f"SHAP feature impact – {name}")
        plt.tight_layout()
        plt.savefig(FIG / f"day4_shap_{safe}.png", dpi=180, bbox_inches="tight")
        plt.close()

    shap_df = pd.DataFrame(shap_summary).sort_values(
        ["model", "mean_absolute_shap"], ascending=[True, False]
    )
    shap_df.to_csv(OUT / "day4_shap_feature_importance.csv", index=False)

    report = {
        "stage": "Day 4 explainability and calibration",
        "test_start_utc": test_start.isoformat(),
        "test_rows": int(len(test)),
        "test_positive_prevalence": float(y_test.mean()),
        "shap_sample_size": int(sample_n),
        "models_explained": list(loaded.keys()),
        "notes": [
            "SHAP values explain model behaviour; they do not establish causal relationships.",
            "Calibration curves compare predicted probabilities with observed event frequencies.",
            "All diagnostics use the chronological held-out test period.",
            "The study region remains a broad India-centred rectangle, not an exact national boundary.",
            "This is retrospective academic forecasting, not an operational earthquake warning system."
        ],
    }
    (OUT / "day4_analysis_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nDAY 4 COMPLETED")
    print("Created: day4_calibration_metrics.csv")
    print("Created: day4_shap_feature_importance.csv")
    print("Created: day4_calibration_curves.png")
    print("Created: SHAP plots for Random Forest, XGBoost and LightGBM")
    print(f"Outputs: {OUT}")

if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
