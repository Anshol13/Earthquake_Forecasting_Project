# Day 13 – ISC and USGS Catalogue Comparison

## Purpose
Compare the ISC Reviewed catalogue with the USGS catalogue during their shared date range. This is a preliminary matching exercise. It does not merge the catalogues or decide which magnitude value is correct.

## Folder setup
Extract this package into your existing project folder. Create a folder named `data` beside `run_day13.py`, then copy these three files into it:

- `isc_clean_events.csv`
- `isc_magnitude_measurements.csv`
- `earthquake_data_clean.csv`

The folder layout should be:

```text
india_seismic_intelligence_day1/
  run_day13.py
  DAY13_README.md
  data/
    isc_clean_events.csv
    isc_magnitude_measurements.csv
    earthquake_data_clean.csv
```

## Run in Windows PowerShell

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install pandas numpy
python run_day13.py
```

## Matching rule used
The script searches for possible pairs within 120 seconds and 50 km. It then keeps one-to-one pairs, prioritising the smallest time difference and then the smallest distance. This is a candidate-matching rule only. It does not prove that every pair is the same physical earthquake.

## Output files
Saved in `outputs/day13_isc_usgs_comparison/`:

- `day13_comparison_summary.json` – overall counts and matching settings.
- `day13_candidate_matches.csv` – candidate event pairs and their differences.
- `day13_matching_threshold_sensitivity.csv` – how match counts change with stricter limits.
- `day13_usgs_unmatched.csv` – USGS events without a candidate match.
- `day13_isc_unmatched.csv` – ISC events without a candidate match.
- `day13_matched_magnitude_readings.csv` – all ISC magnitude readings for matched events alongside the USGS magnitude; no magnitude is selected automatically.

## Important cautions
- The USGS file extends beyond the ISC end date. Only the shared time period is compared.
- A 50 km / 120 second match can include nearby but different earthquakes, especially in busy earthquake sequences. Review the threshold-sensitivity output and matched records.
- Different magnitude types are not automatically interchangeable. Do not combine the catalogues or retrain models based only on this preliminary result.
