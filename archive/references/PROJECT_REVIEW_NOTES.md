# Project review notes

The EDA notebook has been updated to include a dedicated Day 9 monthly stability and bootstrap section.

Important verification issue found in the supplied archive:
- outputs/evaluation/model_metrics.json reports a final-test positive prevalence of 0.0828217 (8.28%) across 17,918 rows.
- research_results/threshold_evaluation/threshold_evaluation_summary.json reports a final-test positive prevalence of 0.0728876 (7.29%) across 17,918 rows.
- These values do not agree, so the threshold evaluation should be rerun from the current data/processed/forecasting_dataset.csv before its results are used in the research paper.

The revised notebook's code-cell outputs have been cleared. Run the notebook from the project root to regenerate its tables and charts from the included files.
