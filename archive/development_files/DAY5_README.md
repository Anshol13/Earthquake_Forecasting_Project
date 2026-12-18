# Day 5 – Feature Ablation Study

## In simple terms
This experiment checks which information is useful to the models:
- Geography (where the grid cell is)
- Historical seismic activity (what earthquakes happened there before)
- Both together

It retrains Random Forest and LightGBM using five feature groups. Every run uses
the same chronological test period and the same 30-day purge gap.

## 1. Add the files
Extract this ZIP into the existing `india_seismic_intelligence_day1` project
folder. Preserve the existing `src` folder and files. This package adds:
- `src/day5_feature_ablation.py`
- `run_day5.py`
- `DAY5_README.md`

## 2. Activate the virtual environment
In VS Code PowerShell, from the project folder:
```powershell
.\.venv\Scripts\Activate.ps1
```
Confirm that `(.venv)` appears at the start of the prompt.

## 3. Check LightGBM is installed
```powershell
python -m pip install lightgbm
```
The project should already have pandas, scikit-learn, joblib and matplotlib from
the earlier stages. If matplotlib is missing:
```powershell
python -m pip install matplotlib
```

## 4. Run
```powershell
python run_day5.py
```

## 5. Main outputs
In `outputs\evaluation`:
- `day5_ablation_comparison.csv` – main comparison table
- `day5_ablation_metrics.json` – detailed experiment information
- `day5_ablation_deltas.csv` – change versus each model's full-feature result
- `day5_ablation_predictions.csv` – probabilities for every feature group

In `outputs\figures`:
- `day5_ablation_pr_auc.png`
- `day5_ablation_roc_auc.png`
- `day5_ablation_brier.png`

## Important
- Day 5 does not overwrite Day 1–4 files.
- This is feature ablation, not causal inference.
- We do not select a final feature set by looking at test performance.
- The study region remains an India-centred rectangle rather than an exact India
  political boundary.
- Results are retrospective academic research, not operational earthquake warnings.
