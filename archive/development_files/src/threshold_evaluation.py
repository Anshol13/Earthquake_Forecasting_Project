"""Reproduce validation-based threshold selection for earthquake forecasting.

Run from the project root:
    python -m src.threshold_evaluation

The final test period is kept separate from threshold selection.
"""
import json
import warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score, recall_score,
    roc_auc_score, precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import PROJECT_ROOT

DATA = PROJECT_ROOT / "data" / "processed" / "forecasting_dataset.csv"
OUT = PROJECT_ROOT / "research_results" / "threshold_evaluation"
FEATURES = [
    "latitude_center", "longitude_center",
    "events_previous_30d", "events_previous_90d", "events_previous_365d",
    "mean_magnitude_previous_365d", "max_magnitude_previous_365d",
    "mean_depth_previous_365d", "days_since_last_event", "origin_month",
]
TARGET = "target_event_m4_next_30d"
HORIZON_DAYS = 30


def make_models():
    return {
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


def choose_f1_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )
    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-15)
    )
    best_index = int(np.nanargmax(f1_values))
    return float(thresholds[best_index]), {
        "validation_f1_at_selected_threshold": float(f1_values[best_index]),
        "validation_precision_at_selected_threshold": float(precision[best_index]),
        "validation_recall_at_selected_threshold": float(recall[best_index]),
    }


def evaluate_at_threshold(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(
            y_true, predictions, labels=[0, 1]
        ).ravel().tolist(),
    }


def main():
    if not DATA.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA}")

    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA, parse_dates=["forecast_origin"])
    df["forecast_origin"] = pd.to_datetime(df.forecast_origin, utc=True)
    dates = np.array(sorted(df.forecast_origin.unique()))

    if len(dates) < 20:
        raise ValueError("Not enough monthly forecast dates for this evaluation.")

    # Match the project design: validation begins at 64% of all forecast dates;
    # final test begins at 80%.
    validation_start = pd.Timestamp(dates[int(len(dates) * 0.64)])
    test_start = pd.Timestamp(dates[int(len(dates) * 0.80)])

    # Training examples must have their full future target window before
    # the validation or final test period begins.
    validation_train = df[
        df.forecast_origin + pd.Timedelta(days=HORIZON_DAYS)
        <= validation_start
    ].copy()
    validation = df[
        (df.forecast_origin >= validation_start)
        & (df.forecast_origin < test_start)
    ].copy()
    final_train = df[
        df.forecast_origin + pd.Timedelta(days=HORIZON_DAYS)
        <= test_start
    ].copy()
    final_test = df[df.forecast_origin >= test_start].copy()

    if min(len(validation_train), len(validation), len(final_train), len(final_test)) == 0:
        raise ValueError("One of the chronological data periods is empty.")

    y_val = validation[TARGET].astype(int).to_numpy()
    y_test = final_test[TARGET].astype(int).to_numpy()
    if len(np.unique(y_val)) < 2 or len(np.unique(y_test)) < 2:
        raise ValueError("Validation and final test periods must contain both target classes.")

    validation_records = []
    final_records = []
    summary_models = {}

    for name, model in make_models().items():
        print(f"Fitting {name} for validation threshold selection...")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(validation_train[FEATURES], validation_train[TARGET].astype(int))

        validation_prob = model.predict_proba(validation[FEATURES])[:, 1]
        threshold, validation_metrics = choose_f1_threshold(y_val, validation_prob)

        for i, (_, row) in enumerate(validation.iterrows()):
            validation_records.append({
                "forecast_origin": row.forecast_origin,
                "grid_lat": row.grid_lat,
                "grid_lon": row.grid_lon,
                "actual": int(y_val[i]),
                "model": name,
                "predicted_probability": float(validation_prob[i]),
            })

        print(f"Selected threshold for {name}: {threshold:.6f}")

        # Refit on all eligible pre-test rows, then evaluate once on final test.
        final_model = make_models()[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            final_model.fit(final_train[FEATURES], final_train[TARGET].astype(int))

        test_prob = final_model.predict_proba(final_test[FEATURES])[:, 1]
        selected_metrics = evaluate_at_threshold(y_test, test_prob, threshold)
        default_metrics = evaluate_at_threshold(y_test, test_prob, 0.5)

        for i, (_, row) in enumerate(final_test.iterrows()):
            final_records.append({
                "forecast_origin": row.forecast_origin,
                "grid_lat": row.grid_lat,
                "grid_lon": row.grid_lon,
                "actual": int(y_test[i]),
                "model": name,
                "predicted_probability": float(test_prob[i]),
                "selected_threshold": threshold,
                "predicted_at_selected_threshold": int(test_prob[i] >= threshold),
                "predicted_at_0_5": int(test_prob[i] >= 0.5),
            })

        summary_models[name] = {
            "threshold_selected_on_validation": threshold,
            **validation_metrics,
            "validation_rows": int(len(validation)),
            "validation_prevalence": float(y_val.mean()),
            "final_test_rows": int(len(final_test)),
            "final_test_prevalence": float(y_test.mean()),
            "final_test_at_selected_threshold": selected_metrics,
            "final_test_at_0_5": default_metrics,
            "final_test_pr_auc": float(average_precision_score(y_test, test_prob)),
            "final_test_roc_auc": float(roc_auc_score(y_test, test_prob)),
            "final_test_brier_score": float(brier_score_loss(y_test, test_prob)),
            "final_test_log_loss": float(log_loss(
                y_test, np.clip(test_prob, 1e-7, 1 - 1e-7), labels=[0, 1]
            )),
        }

    pd.DataFrame(validation_records).to_csv(
        OUT / "validation_predictions_for_threshold_selection.csv", index=False
    )
    pd.DataFrame(final_records).to_csv(
        OUT / "final_test_predictions_with_thresholds.csv", index=False
    )

    comparison_rows = []
    for name, result in summary_models.items():
        comparison_rows.append({
            "model": name,
            "selected_threshold": result["threshold_selected_on_validation"],
            "test_precision_selected": result["final_test_at_selected_threshold"]["precision"],
            "test_recall_selected": result["final_test_at_selected_threshold"]["recall"],
            "test_f1_selected": result["final_test_at_selected_threshold"]["f1"],
            "test_accuracy_selected": result["final_test_at_selected_threshold"]["accuracy"],
            "test_precision_at_0_5": result["final_test_at_0_5"]["precision"],
            "test_recall_at_0_5": result["final_test_at_0_5"]["recall"],
            "test_f1_at_0_5": result["final_test_at_0_5"]["f1"],
            "test_pr_auc": result["final_test_pr_auc"],
            "test_roc_auc": result["final_test_roc_auc"],
            "test_brier_score": result["final_test_brier_score"],
            "test_log_loss": result["final_test_log_loss"],
        })
    pd.DataFrame(comparison_rows).to_csv(
        OUT / "reproduced_threshold_comparison.csv", index=False
    )

    report = {
        "method": (
            "Threshold maximising F1 was selected on a separate validation period. "
            "Models were then refitted on all eligible pre-test rows and evaluated "
            "once on the untouched final test period."
        ),
        "validation_start": validation_start.isoformat(),
        "validation_end": validation.forecast_origin.max().isoformat(),
        "validation_training_last_origin": validation_train.forecast_origin.max().isoformat(),
        "final_test_start": test_start.isoformat(),
        "final_test_end": final_test.forecast_origin.max().isoformat(),
        "validation_training_rows": int(len(validation_train)),
        "validation_rows": int(len(validation)),
        "final_training_rows": int(len(final_train)),
        "final_test_rows": int(len(final_test)),
        "purge_gap_days": HORIZON_DAYS,
        "features": FEATURES,
        "models": summary_models,
        "caution": (
            "F1-based threshold selection balances precision and recall. "
            "It is not automatically an operational threshold. This is retrospective "
            "academic analysis, not an earthquake early-warning system."
        ),
    }
    (OUT / "reproduced_threshold_evaluation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("\nThreshold evaluation completed.")
    print(f"Validation: {validation_start.date()} to {validation.forecast_origin.max().date()}")
    print(f"Final test: {test_start.date()} to {final_test.forecast_origin.max().date()}")
    print(f"Saved reproducible results to: {OUT}")


if __name__ == "__main__":
    main()
