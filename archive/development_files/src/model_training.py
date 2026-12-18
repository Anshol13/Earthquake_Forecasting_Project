"""Chronological model comparison for the earthquake forecasting dataset."""
import json
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from config import PROJECT_ROOT

DATA = PROJECT_ROOT / "data" / "processed" / "forecasting_dataset.csv"
MODEL_DIR = PROJECT_ROOT / "models"
OUT = PROJECT_ROOT / "outputs" / "evaluation"

# The grid coordinates and centre coordinates describe the same cell.
# Keep only the centre coordinates to avoid duplicate location inputs.
FEATURES = [
    "latitude_center", "longitude_center",
    "events_previous_30d", "events_previous_90d", "events_previous_365d",
    "mean_magnitude_previous_365d", "max_magnitude_previous_365d",
    "mean_depth_previous_365d", "days_since_last_event", "origin_month",
]
TARGET = "target_event_m4_next_30d"
HORIZON_DAYS = 30


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if not DATA.exists():
        raise FileNotFoundError(f"{DATA} not found. Run python -m src.forecast_dataset first.")

    df = pd.read_csv(DATA, parse_dates=["forecast_origin"])
    df["forecast_origin"] = pd.to_datetime(df.forecast_origin, utc=True)
    dates = np.array(sorted(df.forecast_origin.unique()))
    if len(dates) < 10:
        raise ValueError("Insufficient forecast-origin dates for chronological evaluation.")

    split_date = pd.Timestamp(dates[int(len(dates) * 0.8)])
    # Remove any training row whose 30-day target window reaches the test period.
    train = df[df.forecast_origin + pd.Timedelta(days=HORIZON_DAYS) <= split_date].copy()
    test = df[df.forecast_origin >= split_date].copy()
    if train.empty or test.empty:
        raise ValueError("Training or testing data is empty after applying the gap.")

    X_train, y_train = train[FEATURES], train[TARGET].astype(int)
    X_test, y_test = test[FEATURES], test[TARGET].astype(int)
    if y_train.nunique() < 2:
        raise ValueError("Training data has only one target class. Revisit threshold, grid or study period.")
    if y_test.nunique() < 2:
        raise ValueError("Testing data has only one target class; ROC-AUC cannot be meaningfully calculated.")

    last_train_end = train.forecast_origin.max() + pd.Timedelta(days=HORIZON_DAYS)
    print(f"Train rows: {len(train):,}; test rows: {len(test):,}")
    print(f"Test starts: {split_date}; last training origin: {train.forecast_origin.max()}")
    print(f"Days from last training target end to test start: {(split_date - last_train_end).days}")
    print(f"Train positive prevalence: {y_train.mean():.6f}; test: {y_test.mean():.6f}")

    models = {
        "Historical prevalence baseline": DummyClassifier(strategy="prior"),
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1500, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("model", RandomForestClassifier(
                n_estimators=200, max_depth=12, min_samples_leaf=5,
                max_features="sqrt", n_jobs=-1, random_state=42,
            )),
        ]),
    }

    results, prediction_rows = {}, []
    for name, model in models.items():
        print(f"\nTraining {name}...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        metrics = {
            "accuracy_at_0_5": float(accuracy_score(y_test, pred)),
            "precision_at_0_5": float(precision_score(y_test, pred, zero_division=0)),
            "recall_at_0_5": float(recall_score(y_test, pred, zero_division=0)),
            "f1_at_0_5": float(f1_score(y_test, pred, zero_division=0)),
            "pr_auc_average_precision": float(average_precision_score(y_test, prob)),
            "roc_auc": float(roc_auc_score(y_test, prob)),
            "brier_score": float(brier_score_loss(y_test, prob)),
            "log_loss": float(log_loss(y_test, np.clip(prob, 1e-7, 1-1e-7), labels=[0, 1])),
            "confusion_matrix_tn_fp_fn_tp": confusion_matrix(y_test, pred, labels=[0, 1]).ravel().tolist(),
        }
        results[name] = metrics
        print(json.dumps(metrics, indent=2))
        for i, (_, row) in enumerate(test.iterrows()):
            prediction_rows.append({
                "forecast_origin": row.forecast_origin,
                "grid_lat": row.grid_lat, "grid_lon": row.grid_lon,
                "actual": int(y_test.iloc[i]), "model": name,
                "predicted_probability": float(prob[i]),
                "predicted_class_at_0_5": int(pred[i]),
            })
        if name != "Historical prevalence baseline":
            model_name = name.lower().replace(" ", "_") + ".joblib"
            joblib.dump({"model": model, "features": FEATURES, "target": TARGET}, MODEL_DIR / model_name)

    report = {
        "target": "At least one M>=4.0 event in next 30 days within a 2x2 degree cell",
        "chronological_test_start_utc": split_date.isoformat(),
        "training_rows": len(train), "testing_rows": len(test),
        "training_positive_prevalence": float(y_train.mean()),
        "testing_positive_prevalence": float(y_test.mean()),
        "purge_gap_days": HORIZON_DAYS,
        "features": FEATURES,
        "models": results,
        "note": "Classification metrics use probability threshold 0.5. PR-AUC, Brier score and log loss are also reported. Retrospective academic experiment, not operational warning.",
    }
    (OUT / "model_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(results).T.to_csv(OUT / "model_comparison.csv")
    pd.DataFrame(prediction_rows).to_csv(OUT / "test_predictions.csv", index=False)
    print("\nMODEL COMPARISON")
    print(pd.DataFrame(results).T.round(5).to_string())
    print(f"\nSaved evaluation outputs in {OUT}")
    print(f"Saved trained models in {MODEL_DIR}")


if __name__ == "__main__":
    main()
