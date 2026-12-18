# Day 6 – Spatial and Temporal Robustness

## In simple terms
We check whether the model's performance changes when:
- A map cell is smaller (1°), the original size (2°), or larger (3°).
- The forecast asks about the next 7, 30, or 90 days.

This creates nine dataset configurations. Random Forest and LightGBM are
evaluated on each configuration.

## Important design choices
- The feature list uses one latitude-centre and one longitude-centre column,
  removing the duplicated grid/centre coordinate representation.
- The data is divided chronologically into training (first 70%), validation
  (next 10%) and test (final 20%) monthly-origin blocks.
- Each boundary has a purge gap equal to the forecast horizon.
- Classification thresholds are selected on validation data, not test data.
- The same model settings are used across configurations; this is a sensitivity
  experiment, not a full hyperparameter search.

## 1. Add the files
Extract this ZIP into the existing project folder. It adds:
- `src/day6_spatial_temporal.py`
- `run_day6.py`
- `DAY6_README.md`

Do not delete Day 1–5 files.

## 2. Activate the existing virtual environment
```powershell
.\.venv\Scripts\Activate.ps1
```

## 3. Confirm required libraries
```powershell
python -m pip install lightgbm scikit-learn pandas numpy matplotlib
```

## 4. Run Day 6
```powershell
python run_day6.py
```

The script uses `data\processed\earthquake_data_clean.csv` or, if that is
missing, `data\raw\usgs_india_region_raw.csv`.

## 5. Outputs
`outputs\evaluation`:
- `day6_spatial_temporal_comparison.csv`
- `day6_dataset_partition_summary.csv`
- `day6_spatial_temporal_metrics.json`

`outputs\figures`:
- PR-AUC, ROC-AUC and Brier sensitivity charts for both models.

`data\processed\day6_sensitivity`:
- Nine generated datasets, one for each grid-size/horizon combination.

## Runtime
This stage builds nine forecasting datasets and trains 18 models. It may take
several minutes or longer depending on the computer. Let it finish; do not
interrupt unless it is clearly stuck for an extended period.

## Interpretation limitations
- The rectangular study window includes neighbouring countries and ocean areas.
  It is not an exact India political boundary.
- This is temporal testing in the same geography, not testing on unseen regions.
- Grid-cell rows share time periods and are not independent observations.
- This is retrospective academic research, not an operational earthquake
  prediction or early-warning system.
