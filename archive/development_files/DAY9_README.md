# Day 9 — Reliability check

## Purpose
Day 9 checks whether the Day 8 model comparison stays similar across different test months. It uses the saved Day 8 predictions, so it does not retrain the models or download new data.

It compares:
- Random Forest
- LightGBM
- The matched M4+ historical-rate baseline

The script resamples whole months rather than individual rows. This keeps the records from a month together and gives a more cautious estimate of how much the comparison changes over time.

## Before running
You must have already run Day 8 successfully. Check that this file exists:

`outputs/evaluation/day8_predictions.csv`

The script expects these columns in that file:
`held_out_area, forecast_origin, actual_event, predicted_probability, model`

## Run in PowerShell
Open the existing project folder, activate the virtual environment, then run:

```powershell
.\.venv\Scripts\Activate.ps1
python run_day9.py
```

No new packages should be required beyond the packages used in Day 8.

## Output files
The script creates these files inside `outputs/evaluation/`:

1. `day9_monthly_stability.csv` — performance for each test month and model.
2. `day9_bootstrap_comparisons.csv` — estimated ranges for paired differences between models.
3. `day9_overall_metrics.csv` — overall PR-AUC and Brier score for each model and area.

## How to read the comparison
- For PR-AUC, higher is better.
- For Brier score, lower is better.
- If the 95% range for a difference crosses zero, the observed difference is not clearly separated from zero in this month-resampling check.
- A very small number of positive cases can make monthly scores unstable. Do not interpret a missing monthly PR-AUC as zero; it means that month had only one class.

## Important limitation
The test period and available months are limited. This is a stability check, not proof that one model is always better. The S_W area has very few positive examples and should remain a cautionary result.
