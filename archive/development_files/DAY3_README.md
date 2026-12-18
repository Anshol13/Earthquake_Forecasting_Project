# Day 3 – XGBoost and LightGBM

## What this adds
- XGBoost and LightGBM, tuned on a chronological validation block.
- Re-evaluation of the historical prevalence baseline, Logistic Regression,
  Random Forest, XGBoost and LightGBM on one common chronological test block.
- A 30-day purge gap at validation and test boundaries to reduce overlap between
  training outcome windows and the next evaluation period.
- Validation-selected F1 thresholds for learned models (the test set is not used
  to select thresholds).
- Metrics, predictions, boosting tuning results, feature importance and a chart.

## 1. Copy the files
Extract this ZIP into your existing `india_seismic_intelligence_day1` project
folder, preserving the `src` folder structure. Allow the new files to be added.
Do not delete or replace your existing Day 1 or Day 2 files.

## 2. Activate the existing virtual environment
In VS Code PowerShell, from the project folder:

```powershell
.\.venv\Scripts\Activate.ps1
```

The terminal should show `(.venv)`.

## 3. Install the two additional libraries
```powershell
python -m pip install xgboost lightgbm
```

If you prefer to install all project requirements as well:
```powershell
python -m pip install -r requirements.txt
```

## 4. Run Day 3
```powershell
python run_day3.py
```

The script searches for the forecasting dataset in either:
- `data\processed\forecasting_dataset.csv` (the normal project location), or
- `forecasting_dataset.csv` in the project root (the location in the supplied ZIP).

## 5. New outputs
Under `outputs\evaluation`:
- `all_models_comparison_day3.csv`
- `all_models_test_predictions_day3.csv`
- `boosting_tuning_results.csv`
- `feature_importance_day3.csv`
- `day3_model_metrics.json`

Under `models`:
- `logistic_regression_day3.joblib`
- `random_forest_day3.joblib`
- `xgboost_day3.joblib`
- `lightgbm_day3.joblib`

Under `outputs\figures`:
- `day3_model_comparison.png`

## Important methodology notes
- This script does not overwrite the original Day 2 evaluation files.
- All five models are evaluated on the same final test block.
- The validation block is earlier than the test block.
- A 30-day purge is applied because the target describes events in the 30 days
  after each forecast origin. This avoids training labels whose outcome windows
  extend into the next block.
- The threshold for each learned model is selected on validation data by F1;
  test data is used only for final evaluation.
- The broad study area is still the India-centred rectangular bounding box,
  not an exact India political boundary.
- Results are retrospective research outputs, not an operational earthquake
  prediction or early-warning service.

## If something fails
Copy the complete error from the terminal and send it with the last command you ran.
Do not delete your existing project outputs.
