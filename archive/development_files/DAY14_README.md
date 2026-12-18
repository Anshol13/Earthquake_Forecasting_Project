# Day 14 – ISC magnitude review

## Purpose
This step examines the ISC magnitude measurements and compares them with USGS magnitudes only for the candidate event pairs created on Day 13.

**Important:** It does not select the largest ISC magnitude, merge the catalogues, retrain a model, or assume that different magnitude scales are interchangeable.

## Required files
Place these files in the existing project:

- `data/processed/isc_reviewed/isc_clean_events.csv`
- `data/processed/isc_reviewed/isc_magnitude_measurements.csv`
- `data/processed/earthquake_data_clean.csv`
- `outputs/day13_isc_usgs_comparison/day13_candidate_matches.csv`

The script also checks a few simpler alternative locations for the CSV files.

## Run
Open PowerShell in the existing project folder, activate the virtual environment, and run:

```powershell
.\.venv\Scripts\Activate.ps1
python run_day14.py
```

Pandas should already be installed from the earlier project steps. If not:

```powershell
python -m pip install pandas
```

## Outputs
Created in `outputs/day14_magnitude_review/`:

- `day14_magnitude_review_summary.json`
- `day14_isc_magnitude_type_summary.csv`
- `day14_isc_magnitude_agency_summary.csv`
- `day14_measurements_per_event_summary.csv`
- `day14_usgs_isc_magnitude_type_overlap.csv`
- `day14_matched_events_all_magnitude_readings.csv`
- `day14_same_type_magnitude_comparison.csv`
- `day14_all_isc_magnitude_measurements.csv`

## Interpretation
The same magnitude type label is used as a first-pass filter only. It does not guarantee that two values are perfectly comparable, because agency and processing choices may differ. Keep the original values and types. Do not choose the largest magnitude automatically.
