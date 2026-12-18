"""Day 9: check whether model comparisons are stable across test months.

Uses Day 8 predictions. It does not retrain the models.
The bootstrap resamples whole forecast months, keeping all grid cells from
each selected month together. This is safer than randomly resampling rows,
because rows from the same month are related.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss

def find_project_root():
    here = Path(__file__).resolve()
    for p in [here.parent, *here.parents]:
        if (p / "outputs" / "evaluation").exists():
            return p
    # script is expected under project/src
    return here.parents[1]

def safe_pr_auc(y, p):
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return np.nan
    return float(average_precision_score(y, np.asarray(p, dtype=float)))

def month_metric(frame, model):
    f = frame[frame["model"] == model]
    if f.empty:
        return np.nan, np.nan, int(f["actual_event"].sum()) if not f.empty else 0
    y = f["actual_event"].to_numpy(dtype=int)
    p = f["predicted_probability"].to_numpy(dtype=float)
    return safe_pr_auc(y, p), float(brier_score_loss(y, p)), int(y.sum())

def bootstrap_area(area_frame, area, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    models = [
        "Random Forest",
        "LightGBM",
        "Matched M4+ historical-rate baseline",
    ]
    months = sorted(area_frame["forecast_origin"].dt.to_period("M").astype(str).unique())
    rows = []
    for month in months:
        for model in models:
            pr, brier, positives = month_metric(
                area_frame[area_frame["forecast_origin"].dt.to_period("M").astype(str) == month],
                model
            )
            rows.append({
                "held_out_area": area, "month": month, "model": model,
                "monthly_pr_auc": pr, "monthly_brier_score": brier,
                "positive_cases": positives
            })
    monthly = pd.DataFrame(rows)

    # Paired month bootstrap: all methods are evaluated on the same sampled months.
    boot_records = []
    month_values = np.array(months, dtype=object)
    if len(month_values) < 2:
        return monthly, pd.DataFrame(), pd.DataFrame()

    for comparison in [
        ("Random Forest", "LightGBM"),
        ("Random Forest", "Matched M4+ historical-rate baseline"),
        ("LightGBM", "Matched M4+ historical-rate baseline"),
    ]:
        a, b = comparison
        for metric in ["monthly_pr_auc", "monthly_brier_score"]:
            pivot = monthly.pivot(index="month", columns="model", values=metric)
            paired = pivot[[a, b]].dropna()
            valid_months = paired.index.to_numpy()
            if len(valid_months) < 2:
                continue
            diffs = (paired[a] - paired[b]).to_numpy(dtype=float)
            observed = float(np.mean(diffs))
            samples = []
            for _ in range(n_boot):
                take = rng.integers(0, len(diffs), size=len(diffs))
                samples.append(float(np.mean(diffs[take])))
            lo, hi = np.quantile(samples, [0.025, 0.975])
            boot_records.append({
                "held_out_area": area,
                "metric": metric,
                "model_A": a,
                "model_B": b,
                "mean_monthly_difference_A_minus_B": observed,
                "bootstrap_95pct_low": float(lo),
                "bootstrap_95pct_high": float(hi),
                "months_used": len(diffs),
                "interpretation": (
                    "A higher PR-AUC is better" if metric == "monthly_pr_auc"
                    else "A lower Brier score is better"
                )
            })

    # Overall metrics across all test records are retained for context.
    overall = []
    for model in models:
        pr, brier, positives = month_metric(area_frame, model)
        count = len(area_frame[area_frame["model"] == model])
        overall.append({
            "held_out_area": area, "model": model, "test_rows": count,
            "positive_cases": positives, "overall_pr_auc": pr,
            "overall_brier_score": brier
        })
    return monthly, pd.DataFrame(boot_records), pd.DataFrame(overall)

def main():
    root = find_project_root()
    out = root / "outputs" / "evaluation"
    pred_path = out / "day8_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(
            f"Missing {pred_path}. First run Day 8 and make sure "
            "day8_predictions.csv is in outputs/evaluation."
        )
    df = pd.read_csv(pred_path)
    required = {
        "held_out_area", "forecast_origin", "actual_event",
        "predicted_probability", "model"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Day 8 predictions file is missing columns: {sorted(missing)}")

    df["forecast_origin"] = pd.to_datetime(df["forecast_origin"], utc=True, errors="coerce")
    df["actual_event"] = pd.to_numeric(df["actual_event"], errors="coerce")
    df["predicted_probability"] = pd.to_numeric(df["predicted_probability"], errors="coerce")
    df = df.dropna(subset=["held_out_area", "forecast_origin", "actual_event", "predicted_probability", "model"])
    df = df[df["actual_event"].isin([0, 1])].copy()
    df["predicted_probability"] = df["predicted_probability"].clip(0, 1)

    monthly_all, bootstrap_all, overall_all = [], [], []
    for area in sorted(df["held_out_area"].unique()):
        part = df[df["held_out_area"] == area].copy()
        monthly, boot, overall = bootstrap_area(part, area)
        monthly_all.append(monthly)
        if not boot.empty:
            bootstrap_all.append(boot)
        if not overall.empty:
            overall_all.append(overall)

    monthly_df = pd.concat(monthly_all, ignore_index=True) if monthly_all else pd.DataFrame()
    boot_df = pd.concat(bootstrap_all, ignore_index=True) if bootstrap_all else pd.DataFrame()
    overall_df = pd.concat(overall_all, ignore_index=True) if overall_all else pd.DataFrame()

    monthly_df.to_csv(out / "day9_monthly_stability.csv", index=False)
    boot_df.to_csv(out / "day9_bootstrap_comparisons.csv", index=False)
    overall_df.to_csv(out / "day9_overall_metrics.csv", index=False)

    print("\\nDAY 9 COMPLETE")
    print("Saved:")
    print(" - outputs/evaluation/day9_monthly_stability.csv")
    print(" - outputs/evaluation/day9_bootstrap_comparisons.csv")
    print(" - outputs/evaluation/day9_overall_metrics.csv")
    print("\\nImportant: bootstrap intervals describe variation across the available test months.")
    print("They do not prove that one model is universally better or establish earthquake predictability.")

if __name__ == "__main__":
    main()
