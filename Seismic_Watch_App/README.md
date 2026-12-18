# Seismic Watch — Earthquake Forecasting Application

A Streamlit application built around the project's saved Random Forest pipeline.

## Quick start (Windows)

1. Extract this ZIP.
2. Open the extracted `Seismic_Watch_App` folder in VS Code.
3. Open Terminal → New Terminal.
4. Run:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

5. The application opens in your browser. Choose a data source and forecast origin, then click **Generate forecast**.

If PowerShell blocks activation, use:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Data options

- **Live USGS API:** retrieves earthquake records for the 365-day history window preceding the selected forecast origin. Requires an internet connection.
- **Included historical catalogue:** uses the CSV bundled in `data/`. This is useful for offline testing, but dates outside its coverage cannot produce a valid historical forecast.

## Deployment dependency versions

The application requirements pin the numerical and machine-learning libraries used to load the saved Random Forest pipeline. If deploying on Streamlit Community Cloud, set the app's **Main file path** to `Seismic_Watch_App/app.py` so Cloud installs `Seismic_Watch_App/requirements.txt`.

After changing dependencies, allow Streamlit Cloud to rebuild the app. If it continues using an old environment, use the app menu to reboot/redeploy and inspect the deployment logs.

## Model and feature consistency

The app loads `models/random_forest.joblib` and supplies the ten features in the same order used in the notebook:
`latitude_center`, `longitude_center`, `events_previous_30d`, `events_previous_90d`, `events_previous_365d`, `mean_magnitude_previous_365d`, `max_magnitude_previous_365d`, `mean_depth_previous_365d`, `days_since_last_event`, `origin_month`.

The feature calculations use the same 365-day lookback, 30-day and 90-day counts, cell definitions, clipped boundary cells, and 30-day forecast target as the research notebook.

## Important scientific limitations

- This is an academic research prototype, not an official earthquake warning or early-warning system.
- It estimates the probability of at least one M4.0+ event in each cell during a 30-day period. It does not predict exact event time, magnitude or epicentre.
- The selected classification threshold (0.247075) is a validation-selected operating point from the research. The displayed probabilities are continuous model outputs; threshold flags are a separate classification aid.
- The model was trained retrospectively on historical catalogue data through 2026-10. Live data does not automatically retrain it. Prospective validation, calibration checks, catalogue completeness review and monitoring for model drift are needed before any operational use.
- USGS query limits are checked. If the query hits the 20,000-event limit, the app stops rather than silently generating a forecast from incomplete records.
- Forecast origins should be interpreted as UTC dates. Live records are retrieved only up to the selected origin, not from the future.

## Troubleshooting

- If model loading fails, use a Python environment compatible with the scikit-learn version used to train the supplied model. Check `pip show scikit-learn`.
- If the live source fails, check internet access and try again, or select the included catalogue for offline testing.
- If the selected origin is outside the included catalogue's supported period, use Live USGS mode.
