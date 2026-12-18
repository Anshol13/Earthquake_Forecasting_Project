# Day 15 – Match quality review

## Purpose
This step reviews the quality of the possible ISC–USGS event matches created on Day 13. It does not merge catalogues, confirm every pair as the same earthquake, or retrain models.

## Required input files
The script locates these files automatically if they are in the listed locations or anywhere beneath the project folder:

- `day13_candidate_matches.csv`
- `day14_same_type_magnitude_comparison.csv`

Preferred locations:
- `outputs/day13_isc_usgs_comparison/day13_candidate_matches.csv`
- `outputs/day14_magnitude_review/day14_same_type_magnitude_comparison.csv`

You can also place both CSV files in the project root.

## Run
Open PowerShell in the existing project folder:

```powershell
.\.venv\Scripts\Activate.ps1
python run_day15.py
```

Pandas and NumPy are used. If they are missing:

```powershell
python -m pip install pandas numpy
```

## Outputs
Saved in `outputs/day15_match_quality/`:

- `day15_match_quality_summary.json`
- `day15_threshold_sensitivity.csv`
- `day15_origin_agency_summary.csv`
- `day15_magnitude_agency_summary.csv`
- `day15_exact_match_agency_check.csv`

## How to read the results
- Strict: up to 10 seconds and 10 km.
- Moderate: up to 30 seconds and 25 km.
- Broad: up to 120 seconds and 50 km.
- Exact: reported time difference is zero and location distance is zero.

These are matching rules for review, not proof that two records describe the same physical earthquake. The magnitude-agency table groups same-label magnitude comparisons by the magnitude reporting agency. It does not make different magnitude scales interchangeable.

Do not merge ISC and USGS or retrain the model based on this step alone.
