# Day 7 – Testing the model in new map areas

## In simple terms
Until now, we tested the model on later dates, but it could still have seen
the same map locations during training. Day 7 holds out whole parts of the
map. The model is trained on three parts and tested on the fourth, using
later dates for the test.

We also compare the machine-learning models with a simple rule based on how
many M4+ earthquakes happened in each cell during the previous year.

## Files added
- `src/day7_geographic_holdout.py`
- `run_day7.py`
- `DAY7_README.md`

Copy/extract these into your existing project folder. Do not delete earlier files.

## Run
1. Open the existing project folder in VS Code.
2. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. Install any missing packages:
   ```powershell
   python -m pip install lightgbm scikit-learn pandas numpy
   ```
4. Run:
   ```powershell
   python run_day7.py
   ```

The script reads the existing cleaned catalogue. It uses the 2-degree grid
and 30-day forecast so the question stays consistent with the main project.

## Files created
Inside `outputs/evaluation`:
- `day7_geographic_holdout_results.csv`
- `day7_geographic_holdout_summary.csv`
- `day7_geographic_holdout_predictions.csv`
- `day7_geographic_holdout_metrics.json`

## What the experiment means
A map area held out from training is not used to teach the model. The model
then makes estimates for that area using only information available before
each forecast date. This is a harder test than testing later dates in places
already seen during training.

## Important note
The current map is still a broad rectangle around India, not an exact India
boundary. The four test areas are broad map sections, not official states.
This is an academic experiment, not an earthquake warning service.
