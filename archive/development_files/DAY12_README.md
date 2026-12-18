# Day 12 – ISC Catalogue Validation and Cleaning

## Purpose
This step checks the downloaded ISC Reviewed Bulletin files and separates event details from magnitude measurements. It does not merge ISC with USGS and does not retrain any model.

## Before running
1. Extract this ZIP into your existing project folder:
   `india_seismic_intelligence_day1`
2. Make sure your downloaded yearly ISC files are here:
   `data/raw/isc_reviewed/`
   For example: `isc_reviewed_2000.csv`, `isc_reviewed_2001.csv`, etc.
3. Keep your original ISC files unchanged.

## Run in VS Code PowerShell
```powershell
.\.venv\Scripts\Activate.ps1
python run_day12.py
```
No new Python packages are required.

## Files created
Inside `data/processed/isc_reviewed/`:
- `isc_clean_events.csv` – one row per valid earthquake, with event details.
- `isc_magnitude_measurements.csv` – one row per magnitude measurement, linked by event ID.
- `isc_yearly_event_counts.csv` – valid event counts by year.
- `isc_validation_report.json` – checks, warnings, invalid rows and duplicate IDs.

## Important
The script keeps all magnitude types. It does not choose a single magnitude for each event, because mb, ML, MD, MS and Mw are not automatically interchangeable. We will decide the comparison rule only after checking the full catalogue and the USGS magnitude fields.

The script treats the first 9 fields as event information and all following groups of 3 fields as magnitude agency, magnitude type and magnitude value. It ignores the STOP marker and agency/footer text.

The geographical rectangle checks are flags only. No records are automatically removed for being outside the rectangle.
