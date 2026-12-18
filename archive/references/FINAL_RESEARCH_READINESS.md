# Final Project Consistency Review — 3 December 2026

## Status
The project is ready to move into research-paper writing, subject to the reporting cautions below. No additional model experiment is recommended solely to increase the number of experiments.

## Authoritative main forecasting results
- Clean earthquake catalogue: 20,740 records
- Study rectangle: latitude 5°–38°, longitude 67°–100°
- Nominal grid: up to 2° × 2°; final north/east edge cells are clipped
- Grid cells: 289
- Forecast origins: 310
- Forecast dataset: 89,590 rows (6,842 positive; 82,748 negative)
- Historical feature window: 365 days
- Forecast horizon: 30 days
- Target: at least one M4.0+ event in the same cell during the next 30 days
- Main chronological test: 17,918 rows, September 2021–October 2026, positive prevalence 8.282%

## Main model comparison at threshold 0.5
Use `outputs/evaluation/model_metrics.json` and `outputs/evaluation/model_comparison.csv`.
- Random Forest: PR-AUC 0.5322; ROC-AUC 0.8888; F1 0.3609; Brier 0.0540.
- Logistic Regression: PR-AUC 0.5056; ROC-AUC 0.8736; F1 0.3116; Brier 0.0562.
- Historical prevalence baseline: PR-AUC 0.0828; ROC-AUC 0.5000; F1 0; Brier 0.0760.

## Corrected threshold evaluation
The authoritative files are:
- `research_results/threshold_evaluation/reproduced_threshold_evaluation.json`
- `research_results/threshold_evaluation/reproduced_threshold_comparison.csv`
- `research_results/threshold_evaluation/final_test_predictions_with_thresholds.csv`

Selected thresholds: Logistic Regression 0.192769; Random Forest 0.247075. The final test prevalence is 8.282%, matching the main model report. The two older inconsistent summary files are retained under `research_results/threshold_evaluation/archive_older_inconsistent_run/` and must not be quoted.

## Supporting analyses
- Feature ablation and SHAP use the corrected main dataset/split.
- Day 9 monthly/geographic holdout outputs are a separate experiment with 18,207 rows and a different test-period setup. Report them separately, not as if they came from the main 17,918-row test set.
- Day 9 south-west results are highly uncertain because there are only 13 positive cases across 63 months.
- Day 10 event-level boundary classification is supplementary. Its grid classification was corrected to clip edge cells to the study rectangle.
- ISC/USGS matching is a catalogue comparison, not independent model validation.

## Interpretation limits
This is retrospective, probability-based earthquake-occurrence forecasting. It does not predict the exact date, location or magnitude of an earthquake and is not an operational early-warning system. The rectangular study area is India-centred, not identical to India's political boundary. SHAP and feature ablation describe model behaviour and predictive contribution, not physical causation.

## Notebook status
`Earthquake_Project_Complete_EDA_Updated.ipynb` now reads the corrected reproduced threshold report, describes the corrected Day 10 edge cells, and has cleared stored cell outputs. All code cells pass Python syntax parsing. The notebook has not been represented as fully executed end-to-end in this review; run it from top to bottom in the project's configured Python environment before exporting the final HTML report.
