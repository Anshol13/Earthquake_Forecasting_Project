# Day 17 – Magnitude Difference Review

## Purpose
Compare ISC and USGS magnitudes across strict, moderate and broad event-matching groups. The analysis checks whether magnitude differences change with the USGS magnitude range, magnitude type and year.

## Inputs required
- `outputs/day13_isc_usgs_comparison/day13_candidate_matches.csv`
- `outputs/day14_magnitude_review/day14_same_type_magnitude_comparison.csv`

The script also searches the project root and subfolders for these filenames if they are stored elsewhere.

## Run
Open PowerShell in the main `india_seismic_intelligence_day1` project folder:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install pandas numpy
python run_day17.py
```

## Outputs
Saved in `outputs/day17_magnitude_review/`:
- `day17_magnitude_review_summary.json`
- `day17_threshold_overview.csv`
- `day17_magnitude_band_summary.csv`
- `day17_magnitude_type_summary.csv`
- `day17_yearly_magnitude_summary.csv`

## Important interpretation notes
- Magnitude difference is calculated as ISC minus USGS.
- Magnitude bands are based on the USGS magnitude: below 3.0, 3.0–3.9, 4.0–4.9, 5.0–5.9 and 6.0 or above.
- Only same-normalised-label magnitude measurements from the Day 14 comparison file are included.
- Same labels do not guarantee identical measurement methods.
- Results are conditional on the Day 13 candidate matching process. They do not prove every pair is the same physical earthquake.
- Small sample sizes for some magnitude types should not be interpreted as reliable comparisons.
- This stage does not merge catalogues or retrain models.
