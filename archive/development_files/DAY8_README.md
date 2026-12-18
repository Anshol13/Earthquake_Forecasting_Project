# Day 8 – Fixing the comparison and checking sparse areas

## In simple terms
In Day 7, the simple comparison method counted all earthquakes in the previous
year, even though our target is specifically earthquakes of magnitude 4 or
above. Day 8 fixes that mismatch: the comparison now counts only M4+ events.

It also reports how many actual M4+ events occurred in each held-out area.
This helps us recognise when a score is based on very few examples.

## Add the files
Extract this ZIP into the existing project folder. It adds:
- `src/day8_corrected_baseline.py`
- `run_day8.py`
- `DAY8_README.md`

Do not delete any earlier project files.

## Run
Activate your existing environment:
```powershell
.\.venv\Scripts\Activate.ps1
```
Install/check libraries:
```powershell
python -m pip install lightgbm scikit-learn pandas numpy
```
Run:
```powershell
python run_day8.py
```

## Outputs
Inside `outputs/evaluation`:
- `day8_corrected_baseline_results.csv`
- `day8_area_event_counts.csv`
- `day8_predictions.csv`
- `day8_corrected_baseline_metrics.json`

## Important
The corrected comparison is still a simple method, not a complete earthquake
physics model. Scores in areas with very few positive examples are uncertain.
The study region is still a rectangle around India, not an exact national
boundary. This is retrospective research, not an earthquake warning system.
