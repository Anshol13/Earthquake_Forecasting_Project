from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent

def find_file(filename, candidates):
    for rel in candidates:
        p = ROOT / rel
        if p.exists():
            return p
    hits = list(ROOT.rglob(filename))
    if hits:
        # Prefer files under outputs, then shortest path
        hits.sort(key=lambda p: (0 if "outputs" in str(p).lower() else 1, len(str(p))))
        return hits[0]
    raise FileNotFoundError(
        f"Could not find {filename}. Put it in the project root or its expected outputs folder."
    )

candidate_path = find_file("day13_candidate_matches.csv", [
    "outputs/day13_isc_usgs_comparison/day13_candidate_matches.csv",
    "day13_candidate_matches.csv",
])
magnitude_path = find_file("day14_same_type_magnitude_comparison.csv", [
    "outputs/day14_magnitude_review/day14_same_type_magnitude_comparison.csv",
    "day14_same_type_magnitude_comparison.csv",
])

out_dir = ROOT / "outputs" / "day15_match_quality"
out_dir.mkdir(parents=True, exist_ok=True)

matches = pd.read_csv(candidate_path)
mag = pd.read_csv(magnitude_path)

required_match = ["time_difference_seconds", "distance_km", "origin_agency", "event_id_usgs", "event_id_isc"]
missing = [c for c in required_match if c not in matches.columns]
if missing:
    raise ValueError(f"Day 13 candidate file is missing columns: {missing}")

for col in ["time_difference_seconds", "distance_km"]:
    matches[col] = pd.to_numeric(matches[col], errors="coerce")
matches = matches.dropna(subset=["time_difference_seconds", "distance_km"]).copy()

# Threshold sensitivity: nested thresholds, not a claim of confirmed identity.
thresholds = [
    (5, 10), (10, 10), (30, 10), (120, 10),
    (5, 25), (10, 25), (30, 25), (120, 25),
    (5, 50), (10, 50), (30, 50), (120, 50),
]
rows = []
for t, d in thresholds:
    subset = matches[(matches.time_difference_seconds <= t) & (matches.distance_km <= d)]
    rows.append({
        "max_time_difference_seconds": t,
        "max_location_difference_km": d,
        "candidate_pairs": int(len(subset)),
        "share_of_all_day13_candidates_pct": round(100 * len(subset) / len(matches), 2),
        "median_time_difference_seconds": round(float(subset.time_difference_seconds.median()), 3) if len(subset) else None,
        "median_location_difference_km": round(float(subset.distance_km.median()), 3) if len(subset) else None,
    })
threshold_df = pd.DataFrame(rows)
threshold_df.to_csv(out_dir / "day15_threshold_sensitivity.csv", index=False)

matches["exact_time_and_location"] = (
    matches.time_difference_seconds.eq(0) & matches.distance_km.eq(0)
)
matches["strict_10s_10km"] = (
    matches.time_difference_seconds.le(10) & matches.distance_km.le(10)
)
matches["moderate_30s_25km"] = (
    matches.time_difference_seconds.le(30) & matches.distance_km.le(25)
)
matches["broad_120s_50km"] = (
    matches.time_difference_seconds.le(120) & matches.distance_km.le(50)
)

agency = matches.groupby("origin_agency", dropna=False).agg(
    candidate_pairs=("event_id_isc", "size"),
    exact_time_and_location=("exact_time_and_location", "sum"),
    strict_10s_10km=("strict_10s_10km", "sum"),
    moderate_30s_25km=("moderate_30s_25km", "sum"),
    median_time_difference_seconds=("time_difference_seconds", "median"),
    median_location_difference_km=("distance_km", "median"),
).reset_index()
agency.to_csv(out_dir / "day15_origin_agency_summary.csv", index=False)

# Summarise the Day 14 same-label magnitude comparisons by magnitude reporting agency.
mag_required = ["magnitude_agency", "magnitude_difference_isc_minus_usgs", "abs_magnitude_difference"]
mag_missing = [c for c in mag_required if c not in mag.columns]
if mag_missing:
    raise ValueError(f"Day 14 comparison file is missing columns: {mag_missing}")
mag["magnitude_difference_isc_minus_usgs"] = pd.to_numeric(
    mag["magnitude_difference_isc_minus_usgs"], errors="coerce"
)
mag["abs_magnitude_difference"] = pd.to_numeric(mag["abs_magnitude_difference"], errors="coerce")
mag_agency = mag.groupby("magnitude_agency", dropna=False).agg(
    same_type_measurement_pairs=("magnitude_difference_isc_minus_usgs", "count"),
    median_difference_isc_minus_usgs=("magnitude_difference_isc_minus_usgs", "median"),
    mean_difference_isc_minus_usgs=("magnitude_difference_isc_minus_usgs", "mean"),
    median_absolute_difference=("abs_magnitude_difference", "median"),
    exact_magnitude_agreement=("magnitude_difference_isc_minus_usgs", lambda x: int(x.eq(0).sum())),
).reset_index()
mag_agency.to_csv(out_dir / "day15_magnitude_agency_summary.csv", index=False)

# Exact-pair subset by origin agency; useful diagnostic, not independent validation.
exact_by_agency = matches.groupby("origin_agency", dropna=False).agg(
    total_pairs=("event_id_isc", "size"),
    exact_pairs=("exact_time_and_location", "sum")
).reset_index()
exact_by_agency["exact_pair_share_pct"] = (
    100 * exact_by_agency["exact_pairs"] / exact_by_agency["total_pairs"]
).round(2)
exact_by_agency.to_csv(out_dir / "day15_exact_match_agency_check.csv", index=False)

summary = {
    "candidate_pairs_in_day13_file": int(len(matches)),
    "exact_time_and_location_pairs": int(matches["exact_time_and_location"].sum()),
    "strict_10_seconds_10_km_pairs": int(matches["strict_10s_10km"].sum()),
    "moderate_30_seconds_25_km_pairs": int(matches["moderate_30s_25km"].sum()),
    "broad_120_seconds_50_km_pairs": int(matches["broad_120s_50km"].sum()),
    "median_time_difference_seconds": round(float(matches.time_difference_seconds.median()), 3),
    "median_location_difference_km": round(float(matches.distance_km.median()), 3),
    "origin_agency_counts": {
        str(k): int(v) for k, v in matches["origin_agency"].fillna("Missing").value_counts().items()
    },
    "exact_pair_counts_by_origin_agency": {
        str(row["origin_agency"]): int(row["exact_pairs"])
        for _, row in exact_by_agency.iterrows()
    },
    "same_type_magnitude_comparison_rows": int(len(mag)),
    "magnitude_agency_counts": {
        str(k): int(v) for k, v in mag["magnitude_agency"].fillna("Missing").value_counts().items()
    },
    "important_limitations": [
        "These are candidate catalogue matches, not confirmed identical earthquakes.",
        "Time and distance thresholds change the number of candidate matches.",
        "Same magnitude-type labels do not guarantee identical measurement procedures.",
        "ISC and USGS may share reporting sources; this is not automatically independent validation.",
        "Do not merge catalogues or retrain the prediction model based only on this analysis."
    ]
}
with open(out_dir / "day15_match_quality_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("DAY 15 COMPLETED")
print(f"Candidate pairs: {len(matches):,}")
print(f"Exact time and location: {summary['exact_time_and_location_pairs']:,}")
print(f"Strict (10 sec, 10 km): {summary['strict_10_seconds_10_km_pairs']:,}")
print(f"Moderate (30 sec, 25 km): {summary['moderate_30_seconds_25_km_pairs']:,}")
print(f"Broad (120 sec, 50 km): {summary['broad_120_seconds_50_km_pairs']:,}")
print(f"Outputs saved to: {out_dir}")
