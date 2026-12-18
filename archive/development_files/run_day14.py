from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "day14_magnitude_review"
OUT.mkdir(parents=True, exist_ok=True)

def find_file(candidates, label):
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find {label}. Checked:\n" +
        "\n".join(str(p) for p in candidates)
    )

isc_events_path = find_file([
    DATA / "processed" / "isc_reviewed" / "isc_clean_events.csv",
    DATA / "isc_clean_events.csv",
], "isc_clean_events.csv")

isc_mag_path = find_file([
    DATA / "processed" / "isc_reviewed" / "isc_magnitude_measurements.csv",
    DATA / "isc_magnitude_measurements.csv",
], "isc_magnitude_measurements.csv")

matches_path = find_file([
    ROOT / "outputs" / "day13_isc_usgs_comparison" / "day13_candidate_matches.csv",
    DATA / "outputs" / "day13_isc_usgs_comparison" / "day13_candidate_matches.csv",
    DATA / "day13_candidate_matches.csv",
    ROOT / "data" / "day13_candidate_matches.csv",
    ROOT / "day13_candidate_matches.csv",
], "day13_candidate_matches.csv")

usgs_path = find_file([
    DATA / "processed" / "earthquake_data_clean.csv",
    DATA / "earthquake_data_clean.csv",
], "earthquake_data_clean.csv")

events = pd.read_csv(isc_events_path)
mags = pd.read_csv(isc_mag_path)
matches = pd.read_csv(matches_path)
usgs = pd.read_csv(usgs_path)

required_mag = {"event_id", "magnitude_number", "magnitude_agency", "magnitude_type", "magnitude_value"}
if not required_mag.issubset(mags.columns):
    raise ValueError(f"ISC magnitude file is missing columns: {required_mag - set(mags.columns)}")
required_match = {"event_id_isc", "magnitude", "magnitude_type"}
if not required_match.issubset(matches.columns):
    raise ValueError(f"Day 13 matches file is missing columns: {required_match - set(matches.columns)}")

# Preserve all magnitude readings. Do not select the largest or assume scales are interchangeable.
mags["magnitude_type_original"] = mags["magnitude_type"].astype(str)
mags["magnitude_type_normalized"] = mags["magnitude_type"].astype(str).str.strip().str.upper()
matches["usgs_magnitude_type_original"] = matches["magnitude_type"].astype(str)
matches["usgs_magnitude_type_normalized"] = matches["magnitude_type"].astype(str).str.strip().str.upper()

# Join every ISC magnitude measurement to each matched ISC event.
long = matches.merge(
    mags,
    left_on="event_id_isc",
    right_on="event_id",
    how="left",
    validate="one_to_many"
)
long["same_magnitude_type"] = (
    long["usgs_magnitude_type_normalized"] == long["magnitude_type_normalized"]
)
long["magnitude_difference_isc_minus_usgs"] = (
    pd.to_numeric(long["magnitude_value"], errors="coerce") -
    pd.to_numeric(long["magnitude"], errors="coerce")
)

# Same label is only a first-pass comparison. The report explicitly avoids claiming all
# similarly named scales are fully equivalent without checking catalogue definitions.
same_type = long[long["same_magnitude_type"] & long["magnitude_value"].notna()].copy()
same_type["abs_magnitude_difference"] = same_type["magnitude_difference_isc_minus_usgs"].abs()

# Type and agency summaries for the entire ISC magnitude file.
type_summary = (mags.groupby("magnitude_type_normalized")
                .agg(measurement_count=("event_id", "size"),
                     event_count=("event_id", "nunique"))
                .reset_index()
                .sort_values("measurement_count", ascending=False))
agency_summary = (mags.groupby("magnitude_agency")
                  .agg(measurement_count=("event_id", "size"),
                       event_count=("event_id", "nunique"))
                  .reset_index()
                  .sort_values("measurement_count", ascending=False))
measurements_per_event = (mags.groupby("event_id").size()
                          .value_counts().sort_index()
                          .rename_axis("measurements_per_event")
                          .reset_index(name="event_count"))

# Count exact type-label overlaps by USGS type, including those with no ISC counterpart.
overlap_summary = (long.groupby("usgs_magnitude_type_normalized")
                   .agg(matched_event_pairs=("event_id_isc", "nunique"),
                        isc_measurements_joined=("magnitude_value", "count"),
                        same_type_measurements=("same_magnitude_type", "sum"))
                   .reset_index()
                   .sort_values("matched_event_pairs", ascending=False))

# Summary metrics are descriptive, not proof of magnitude-scale equivalence.
summary = {
    "isc_event_records": int(events.shape[0]),
    "isc_magnitude_measurement_rows": int(mags.shape[0]),
    "isc_events_with_magnitude": int(mags["event_id"].nunique()),
    "events_with_multiple_magnitude_measurements": int((mags.groupby("event_id").size() > 1).sum()),
    "duplicate_event_magnitude_number_rows": int(mags.duplicated(["event_id", "magnitude_number"]).sum()),
    "missing_magnitude_values": int(mags["magnitude_value"].isna().sum()),
    "distinct_isc_magnitude_type_labels": int(mags["magnitude_type_normalized"].nunique()),
    "matched_event_pairs_from_day13": int(matches.shape[0]),
    "joined_isc_magnitude_rows_for_matched_events": int(long["magnitude_value"].notna().sum()),
    "matched_pairs_with_at_least_one_same_type_label": int(same_type["event_id_isc"].nunique()),
    "same_type_measurement_pairs": int(len(same_type)),
    "same_type_magnitude_difference_median": (
        float(same_type["magnitude_difference_isc_minus_usgs"].median()) if len(same_type) else None
    ),
    "same_type_magnitude_difference_mean": (
        float(same_type["magnitude_difference_isc_minus_usgs"].mean()) if len(same_type) else None
    ),
    "same_type_absolute_difference_median": (
        float(same_type["abs_magnitude_difference"].median()) if len(same_type) else None
    ),
    "important_note": (
        "Matching magnitude type labels is a preliminary comparison only. "
        "Different agencies and catalogue procedures may still affect values. "
        "Do not treat different magnitude scales as interchangeable or merge catalogues based on this report."
    )
}

# Save outputs
mags.to_csv(OUT / "day14_all_isc_magnitude_measurements.csv", index=False)
long.to_csv(OUT / "day14_matched_events_all_magnitude_readings.csv", index=False)
same_type.to_csv(OUT / "day14_same_type_magnitude_comparison.csv", index=False)
type_summary.to_csv(OUT / "day14_isc_magnitude_type_summary.csv", index=False)
agency_summary.to_csv(OUT / "day14_isc_magnitude_agency_summary.csv", index=False)
measurements_per_event.to_csv(OUT / "day14_measurements_per_event_summary.csv", index=False)
overlap_summary.to_csv(OUT / "day14_usgs_isc_magnitude_type_overlap.csv", index=False)
with open(OUT / "day14_magnitude_review_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\nDAY 14 MAGNITUDE REVIEW COMPLETED")
print(json.dumps(summary, indent=2))
print(f"\nOutputs saved to: {OUT}")
