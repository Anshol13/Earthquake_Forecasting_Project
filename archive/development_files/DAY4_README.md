# Day 4 – Explainability and Probability Reliability

## In simple terms
- SHAP helps show which input information influenced the model's output.
- Calibration checks whether the probabilities the model gives are close to
  the event frequencies that actually occur.
- This stage explains and checks the Day 3 tree models. It does not train a new
  model or prove that earthquake events can be predicted deterministically.

## Requirements
Run from the existing project folder with its `.venv` activated.

```powershell
python -m pip install shap
```

If matplotlib is not already installed:
```powershell
python -m pip install matplotlib
```

## Copy
Extract this ZIP into the existing project folder, preserving folders. It adds:
- `src/day4_explainability.py`
- `run_day4.py`
- `DAY4_README.md`

## Run
```powershell
python run_day4.py
```

Day 3 must have completed successfully and these files must exist:
- `models/random_forest_day3.joblib`
- `models/xgboost_day3.joblib`
- `models/lightgbm_day3.joblib`

## Outputs
`outputs/evaluation/`:
- `day4_calibration_metrics.csv`
- `day4_shap_feature_importance.csv`
- `day4_analysis_summary.json`
- one calibration curve CSV per model

`outputs/figures/`:
- `day4_calibration_curves.png`
- `day4_shap_random_forest.png`
- `day4_shap_xgboost.png`
- `day4_shap_lightgbm.png`

## Interpretation cautions
- SHAP explains how a fitted model uses features; it does not prove causation or
  identify physical earthquake mechanisms.
- Calibration plots on one held-out test period are diagnostic, not proof of
  calibration in all future periods.
- The test set is reused for diagnostics after model selection. Do not tune
  models based on these plots and then report the same test results as unbiased.
- The study region remains an India-centred rectangular bounding region.
- This is retrospective research, not an earthquake early-warning system.
