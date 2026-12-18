# Day 16 – Match Quality Validation

## Purpose
This step checks how the Day 13 candidate event matches behave under three matching rules, and compares same-label magnitude measurements from Day 14 within each group. It also summarises results by ISC origin agency and year.

It does NOT prove that candidate pairs are identical earthquakes, establish independent validation, merge catalogues, or retrain any model.

## Required input files
- `day13_candidate_matches.csv`
- `day14_same_type_magnitude_comparison.csv`

The script searches the project root and the expected folders:
- `outputs/day13_isc_usgs_comparison/`
- `outputs/day14_magnitude_review/`

If automatic searching finds multiple copies, keep one copy in the project root or the expected output folder.

## Run
Open PowerShell in your existing project folder:

```powershell
.\.venv\Scripts\Activate.ps1
python run_day16.py
```

Required packages: pandas and numpy. If missing:
`python -m pip install pandas numpy`

## Outputs
Saved to `outputs/day16_match_validation/`:
- `day16_match_validation_summary.json`
- `day16_threshold_magnitude_summary.csv`
- `day16_origin_agency_summary.csv`
- `day16_yearly_match_summary.csv`
- `day16_candidate_pair_audit.csv`

## Matching groups
- Strict: <=10 seconds and <=10 km
- Moderate: <=30 seconds and <=25 km
- Broad: <=120 seconds and <=50 km

These are practical comparison settings, not scientifically proven boundaries. Results must be described as candidate matches.
