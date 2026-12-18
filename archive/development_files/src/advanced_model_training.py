"""Day 3: fair comparison of baseline, linear, bagging and boosting models.

Uses a chronological holdout and a 30-day purge gap so training labels do not
look into the test period. Hyperparameter selection uses an earlier,
chronological validation block with the same purge principle.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, log_loss, precision_score,
    recall_score, roc_auc_score, precision_recall_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import PROJECT_ROOT

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError(
        "XGBoost is not installed. Activate your project .venv and run: "
        "python -m pip install xgboost"
    ) from exc

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:
    raise ImportError(
        "LightGBM is not installed. Activate your project .venv and run: "
        "python -m pip install lightgbm"
    ) from exc

FEATURES = [
    "grid_lat", "grid_lon", "latitude_center", "longitude_center",
    "events_previous_30d", "events_previous_90d", "events_previous_365d",
    "mean_magnitude_previous_365d", "max_magnitude_previous_365d",
    "mean_depth_previous_365d", "days_since_last_event", "origin_month",
]
TARGET = "target_event_m4_next_30d"
HORIZON_DAYS = 30
RANDOM_STATE = 42

def locate_dataset() -> Path:
    candidates = [
        PROJECT_ROOT / "data" / "processed" / "forecasting_dataset.csv",
        PROJECT_ROOT / "forecasting_dataset.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find forecasting_dataset.csv. Expected it in "
        "'data/processed/' or the project root."
    )

def metrics_for(y_true, probability, threshold):
    probability = np.clip(np.asarray(probability, dtype=float), 1e-7, 1 - 1e-7)
    predicted = (probability >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)) if pd.Series(y_true).nunique() == 2 else None,
        "brier_score": float(brier_score_loss(y_true, probability)),
        "log_loss": float(log_loss(y_true, probability, labels=[0, 1])),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(
            y_true, predicted, labels=[0, 1]
        ).ravel().tolist(),
    }

def best_f1_threshold(y_true, probability):
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    if len(thresholds) == 0:
        return 0.5
    f1_values = 2 * precision[:-1] * recall[:-1] / (
        precision[:-1] + recall[:-1] + 1e-12
    )
    # Ignore thresholds that predict virtually no positives.
    valid = np.where(np.isfinite(f1_values))[0]
    return float(thresholds[valid[np.argmax(f1_values[valid])]]) if len(valid) else 0.5

def chronological_blocks(df):
    dates = np.array(sorted(df["forecast_origin"].dropna().unique()))
    if len(dates) < 30:
        raise ValueError("Not enough monthly origins for train/validation/test evaluation.")
    test_start = pd.Timestamp(dates[int(len(dates) * 0.80)])
    development = df[df.forecast_origin < test_start].copy()
    test = df[df.forecast_origin >= test_start].copy()

    dev_dates = np.array(sorted(development.forecast_origin.unique()))
    validation_start = pd.Timestamp(dev_dates[int(len(dev_dates) * 0.80)])
    train = development[development.forecast_origin < validation_start].copy()
    validation = development[development.forecast_origin >= validation_start].copy()

    # Purge rows whose 30-day outcome window overlaps the next block.
    train = train[train.forecast_origin + pd.Timedelta(days=HORIZON_DAYS) <= validation_start]
    final_train = development[
        development.forecast_origin + pd.Timedelta(days=HORIZON_DAYS) <= test_start
    ].copy()

    if train.empty or validation.empty or final_train.empty or test.empty:
        raise ValueError("A chronological block is empty after applying the 30-day purge.")
    return train, validation, final_train, test, validation_start, test_start

def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    data_path = locate_dataset()
    model_dir = PROJECT_ROOT / "models"
    output_dir = PROJECT_ROOT / "outputs" / "evaluation"
    figure_dir = PROJECT_ROOT / "outputs" / "figures"
    report_dir = PROJECT_ROOT / "outputs" / "reports"
    for folder in (model_dir, output_dir, figure_dir, report_dir):
        folder.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, parse_dates=["forecast_origin"])
    df["forecast_origin"] = pd.to_datetime(df["forecast_origin"], utc=True)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Forecast dataset is missing required columns: {missing}")
    df = df.dropna(subset=["forecast_origin", TARGET]).sort_values(
        ["forecast_origin", "grid_lat", "grid_lon"]
    ).reset_index(drop=True)
    df[TARGET] = df[TARGET].astype(int)

    train, validation, final_train, test, val_start, test_start = chronological_blocks(df)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = validation[FEATURES], validation[TARGET]
    X_final, y_final = final_train[FEATURES], final_train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    if min(y_train.nunique(), y_val.nunique(), y_final.nunique(), y_test.nunique()) < 2:
        raise ValueError("At least one chronological block contains only one target class.")

    print(f"Dataset: {data_path}")
    print(f"Training rows for tuning: {len(train):,}")
    print(f"Validation rows: {len(validation):,} | starts {val_start}")
    print(f"Final training rows: {len(final_train):,}")
    print(f"Test rows: {len(test):,} | starts {test_start}")
    print(f"Purged validation boundary: 30 days; purged test boundary: 30 days")
    print(f"Train/validation/test prevalence: {y_train.mean():.4f} / {y_val.mean():.4f} / {y_test.mean():.4f}")

    # Imputation is fitted within each model pipeline using training data only.
    def make_lr():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, class_weight=None, random_state=RANDOM_STATE)),
        ])

    def make_rf():
        return Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("model", RandomForestClassifier(
                n_estimators=200, max_depth=12, min_samples_leaf=5,
                max_features="sqrt", n_jobs=-1, random_state=RANDOM_STATE,
                class_weight=None
            )),
        ])

    # Small, CPU-manageable candidate grids. Select by validation average precision.
    xgb_candidates = [
        {"n_estimators": 250, "max_depth": 3, "learning_rate": 0.05, "min_child_weight": 5},
        {"n_estimators": 350, "max_depth": 4, "learning_rate": 0.04, "min_child_weight": 5},
        {"n_estimators": 250, "max_depth": 5, "learning_rate": 0.04, "min_child_weight": 8},
    ]
    lgb_candidates = [
        {"n_estimators": 250, "num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 30},
        {"n_estimators": 350, "num_leaves": 31, "learning_rate": 0.04, "min_child_samples": 40},
        {"n_estimators": 250, "num_leaves": 15, "learning_rate": 0.03, "min_child_samples": 60},
    ]

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    def make_xgb(params):
        return Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("model", XGBClassifier(
                **params, objective="binary:logistic", eval_metric="logloss",
                subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
                scale_pos_weight=scale_pos_weight, tree_method="hist",
                n_jobs=-1, random_state=RANDOM_STATE
            )),
        ])
    def make_lgb(params):
        return Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("model", LGBMClassifier(
                **params, objective="binary", class_weight=None,
                subsample=0.85, colsample_bytree=0.85, reg_lambda=1.0,
                verbosity=-1, n_jobs=-1, random_state=RANDOM_STATE
            )),
        ])

    chosen = {}
    tuning_log = []
    for model_name, candidates, factory in [
        ("XGBoost", xgb_candidates, make_xgb),
        ("LightGBM", lgb_candidates, make_lgb),
    ]:
        best_score, best_params = -np.inf, None
        print(f"\nTuning {model_name} using validation PR-AUC...")
        for index, params in enumerate(candidates, start=1):
            candidate = factory(params)
            candidate.fit(X_train, y_train)
            val_prob = candidate.predict_proba(X_val)[:, 1]
            score = average_precision_score(y_val, val_prob)
            tuning_log.append({
                "model": model_name, "candidate": index,
                "parameters": json.dumps(params, sort_keys=True),
                "validation_pr_auc": float(score),
            })
            print(f"  Candidate {index}: validation PR-AUC={score:.5f} | {params}")
            if score > best_score:
                best_score, best_params = score, params
        chosen[model_name] = best_params
        print(f"Selected {model_name} parameters: {best_params}")

    model_factories = {
        "Historical prevalence baseline": lambda: DummyClassifier(strategy="prior"),
        "Logistic Regression": make_lr,
        "Random Forest": make_rf,
        "XGBoost": lambda: make_xgb(chosen["XGBoost"]),
        "LightGBM": lambda: make_lgb(chosen["LightGBM"]),
    }

    results, prediction_frames, importance_rows = {}, [], []
    for name, factory in model_factories.items():
        print(f"\nFinal training: {name}")
        model = factory()
        model.fit(X_final, y_final)
        test_prob = model.predict_proba(X_test)[:, 1]

        if name == "Historical prevalence baseline":
            threshold = 0.5
        else:
            # Threshold is selected on validation data, never on the test set.
            val_model = factory()
            val_model.fit(X_train if name in ("XGBoost", "LightGBM", "Logistic Regression", "Random Forest") else X_train, y_train)
            val_prob = val_model.predict_proba(X_val)[:, 1]
            threshold = best_f1_threshold(y_val, val_prob)

        model_metrics = metrics_for(y_test, test_prob, threshold)
        results[name] = model_metrics
        print(json.dumps(model_metrics, indent=2))

        pred_df = test[["forecast_origin", "grid_lat", "grid_lon"]].copy()
        pred_df["actual"] = y_test.to_numpy()
        pred_df["model"] = name
        pred_df["predicted_probability"] = test_prob
        pred_df["predicted_class"] = (test_prob >= threshold).astype(int)
        prediction_frames.append(pred_df)

        if name != "Historical prevalence baseline":
            safe_name = name.lower().replace(" ", "_")
            joblib.dump(
                {"model": model, "features": FEATURES, "target": TARGET,
                 "selected_threshold": threshold, "model_name": name},
                model_dir / f"{safe_name}_day3.joblib"
            )

        if name in ("Random Forest", "XGBoost", "LightGBM"):
            fitted_estimator = model.named_steps["model"]
            if hasattr(fitted_estimator, "feature_importances_"):
                values = fitted_estimator.feature_importances_
                for feature, value in zip(FEATURES, values):
                    importance_rows.append({
                        "model": name, "feature": feature, "importance": float(value)
                    })

    comparison = pd.DataFrame(results).T
    comparison.to_csv(output_dir / "all_models_comparison_day3.csv")
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        output_dir / "all_models_test_predictions_day3.csv", index=False
    )
    pd.DataFrame(tuning_log).to_csv(output_dir / "boosting_tuning_results.csv", index=False)
    if importance_rows:
        importance = pd.DataFrame(importance_rows).sort_values(
            ["model", "importance"], ascending=[True, False]
        )
        importance.to_csv(output_dir / "feature_importance_day3.csv", index=False)
    else:
        importance = pd.DataFrame()

    report = {
        "experiment": "Day 3 advanced model comparison",
        "dataset": str(data_path),
        "target": TARGET,
        "features": FEATURES,
        "forecast_horizon_days": HORIZON_DAYS,
        "validation_start_utc": val_start.isoformat(),
        "test_start_utc": test_start.isoformat(),
        "purge_gap_days": HORIZON_DAYS,
        "training_rows_for_tuning": len(train),
        "validation_rows": len(validation),
        "final_training_rows": len(final_train),
        "test_rows": len(test),
        "prevalence": {
            "training_for_tuning": float(y_train.mean()),
            "validation": float(y_val.mean()),
            "final_training": float(y_final.mean()),
            "test": float(y_test.mean()),
        },
        "selected_boosting_parameters": chosen,
        "metrics": results,
        "interpretation_note": (
            "Classification thresholds for learned models were selected using validation data "
            "by maximising F1; test data was not used for threshold selection. "
            "The 30-day purge prevents training target windows from extending into the next block. "
            "This is a retrospective academic experiment, not an operational earthquake warning system."
        ),
    }
    (output_dir / "day3_model_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save a compact plot if matplotlib is installed (it is already in project requirements).
    try:
        import matplotlib.pyplot as plt
        plot_metrics = comparison[["pr_auc_average_precision", "roc_auc", "f1"]].astype(float)
        ax = plot_metrics.plot(kind="bar", figsize=(11, 6))
        ax.set_title("Day 3 model comparison")
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1)
        ax.set_xlabel("")
        ax.legend(loc="best")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(figure_dir / "day3_model_comparison.png", dpi=180)
        plt.close()
    except Exception as exc:
        print(f"Chart generation skipped: {exc}")

    print("\nFINAL MODEL COMPARISON")
    print(comparison.round(5).to_string())
    print(f"\nOutputs saved to: {output_dir}")
    print(f"Models saved to: {model_dir}")

if __name__ == "__main__":
    main()
