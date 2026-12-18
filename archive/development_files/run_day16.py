from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent

def find_input(filename, preferred_paths):
    checked=[]
    for rel in preferred_paths:
        p=ROOT / rel
        checked.append(str(p))
        if p.exists():
            return p
    # Search within the project, excluding virtual environments and this output folder.
    hits=[]
    for p in ROOT.rglob(filename):
        parts=set(p.parts)
        if '.venv' in parts or 'venv' in parts or '__pycache__' in parts:
            continue
        if 'outputs' in parts and 'day16_match_validation' in parts:
            continue
        hits.append(p)
    if len(hits)==1:
        return hits[0]
    if len(hits)>1:
        # Prefer canonical Day 13/14 output folders when duplicates exist.
        preferred=[p for p in hits if 'outputs' in p.parts]
        if len(preferred)==1:
            return preferred[0]
        raise FileNotFoundError(
            f"Found multiple copies of {filename}. Keep one copy in the project root "
            f"or the expected outputs folder, then run again. Found: " +
            "; ".join(str(x) for x in hits[:8])
        )
    raise FileNotFoundError(
        f"Could not find {filename}. Checked: " + "; ".join(checked) +
        ". Put the file in the project root or its expected outputs folder."
    )

def main():
    matches_path = find_input(
        "day13_candidate_matches.csv",
        ["outputs/day13_isc_usgs_comparison/day13_candidate_matches.csv",
         "day13_candidate_matches.csv"]
    )
    magnitude_path = find_input(
        "day14_same_type_magnitude_comparison.csv",
        ["outputs/day14_magnitude_review/day14_same_type_magnitude_comparison.csv",
         "day14_same_type_magnitude_comparison.csv"]
    )

    pairs = pd.read_csv(matches_path)
    mags = pd.read_csv(magnitude_path)

    required_pairs = {
        "time_difference_seconds", "distance_km", "event_time_utc_usgs",
        "origin_agency", "event_id_usgs", "event_id_isc"
    }
    required_mags = required_pairs | {
        "magnitude_difference_isc_minus_usgs", "abs_magnitude_difference",
        "magnitude_type_normalized"
    }
    missing_p = required_pairs - set(pairs.columns)
    missing_m = required_mags - set(mags.columns)
    if missing_p or missing_m:
        raise ValueError(f"Missing columns. Day13: {sorted(missing_p)}; Day14: {sorted(missing_m)}")

    for df in (pairs, mags):
        df["time_difference_seconds"] = pd.to_numeric(df["time_difference_seconds"], errors="coerce")
        df["distance_km"] = pd.to_numeric(df["distance_km"], errors="coerce")
    mags["magnitude_difference_isc_minus_usgs"] = pd.to_numeric(
        mags["magnitude_difference_isc_minus_usgs"], errors="coerce")
    mags["abs_magnitude_difference"] = pd.to_numeric(
        mags["abs_magnitude_difference"], errors="coerce")
    pairs["event_time_usgs"] = pd.to_datetime(pairs["event_time_utc_usgs"], errors="coerce", utc=True)
    mags["event_time_usgs"] = pd.to_datetime(mags["event_time_utc_usgs"], errors="coerce", utc=True)
    pairs["year"] = pairs["event_time_usgs"].dt.year
    mags["year"] = mags["event_time_usgs"].dt.year

    rules = [
        ("strict_10s_10km", 10, 10),
        ("moderate_30s_25km", 30, 25),
        ("broad_120s_50km", 120, 50),
    ]
    threshold_rows=[]
    for label, tlim, dlim in rules:
        p = pairs[(pairs.time_difference_seconds <= tlim) & (pairs.distance_km <= dlim)]
        m = mags[(mags.time_difference_seconds <= tlim) & (mags.distance_km <= dlim)]
        dif = m["magnitude_difference_isc_minus_usgs"].dropna()
        adif = m["abs_magnitude_difference"].dropna()
        threshold_rows.append({
            "matching_group": label,
            "maximum_time_difference_seconds": tlim,
            "maximum_location_difference_km": dlim,
            "candidate_event_pairs": int(len(p)),
            "same_type_magnitude_comparison_rows": int(len(m)),
            "median_magnitude_difference_isc_minus_usgs": float(dif.median()) if len(dif) else None,
            "mean_magnitude_difference_isc_minus_usgs": float(dif.mean()) if len(dif) else None,
            "median_absolute_magnitude_difference": float(adif.median()) if len(adif) else None,
            "within_0_1_magnitude_units": int((adif <= 0.1).sum()),
            "within_0_2_magnitude_units": int((adif <= 0.2).sum()),
        })
    threshold = pd.DataFrame(threshold_rows)

    # Agency summary for candidate event pairs and magnitude comparison rows.
    agency_rows=[]
    for agency, g in pairs.groupby("origin_agency", dropna=False):
        mg = mags[mags["origin_agency"].fillna("UNKNOWN") == (str(agency) if pd.notna(agency) else "UNKNOWN")]
        for label, tlim, dlim in rules:
            gp=g[(g.time_difference_seconds<=tlim)&(g.distance_km<=dlim)]
            gm=mg[(mg.time_difference_seconds<=tlim)&(mg.distance_km<=dlim)]
            dif=gm["magnitude_difference_isc_minus_usgs"].dropna()
            agency_rows.append({
                "origin_agency": str(agency),
                "matching_group": label,
                "candidate_event_pairs": int(len(gp)),
                "same_type_magnitude_rows": int(len(gm)),
                "median_magnitude_difference": float(dif.median()) if len(dif) else None,
                "median_absolute_magnitude_difference": float(gm["abs_magnitude_difference"].median()) if len(gm) else None
            })
    agency = pd.DataFrame(agency_rows)

    # Year-level summary, useful for seeing whether the pattern is concentrated in particular years.
    year_rows=[]
    for year, g in pairs.groupby("year", dropna=True):
        mg=mags[mags["year"]==year]
        for label,tlim,dlim in rules:
            gp=g[(g.time_difference_seconds<=tlim)&(g.distance_km<=dlim)]
            gm=mg[(mg.time_difference_seconds<=tlim)&(mg.distance_km<=dlim)]
            dif=gm["magnitude_difference_isc_minus_usgs"].dropna()
            year_rows.append({
                "year": int(year), "matching_group": label,
                "candidate_event_pairs": int(len(gp)),
                "same_type_magnitude_rows": int(len(gm)),
                "median_magnitude_difference": float(dif.median()) if len(dif) else None
            })
    yearly=pd.DataFrame(year_rows)

    # Audit table: retain event-pair details and add transparent group labels.
    audit=pairs.copy()
    audit["matching_group_strict"] = (
        (audit.time_difference_seconds<=10)&(audit.distance_km<=10))
    audit["matching_group_moderate"] = (
        (audit.time_difference_seconds<=30)&(audit.distance_km<=25))
    audit["matching_group_broad"] = (
        (audit.time_difference_seconds<=120)&(audit.distance_km<=50))
    audit["year"] = audit["event_time_usgs"].dt.year

    out=ROOT/"outputs"/"day16_match_validation"
    out.mkdir(parents=True,exist_ok=True)
    threshold.to_csv(out/"day16_threshold_magnitude_summary.csv",index=False)
    agency.to_csv(out/"day16_origin_agency_summary.csv",index=False)
    yearly.to_csv(out/"day16_yearly_match_summary.csv",index=False)
    audit.to_csv(out/"day16_candidate_pair_audit.csv",index=False)

    summary={
        "input_candidate_pairs": int(len(pairs)),
        "same_type_magnitude_comparison_rows": int(len(mags)),
        "exact_time_and_location_pairs": int(((pairs.time_difference_seconds==0)&(pairs.distance_km==0)).sum()),
        "strict_candidate_pairs": int(threshold.loc[0,"candidate_event_pairs"]),
        "moderate_candidate_pairs": int(threshold.loc[1,"candidate_event_pairs"]),
        "broad_candidate_pairs": int(threshold.loc[2,"candidate_event_pairs"]),
        "strict_same_type_magnitude_rows": int(threshold.loc[0,"same_type_magnitude_comparison_rows"]),
        "moderate_same_type_magnitude_rows": int(threshold.loc[1,"same_type_magnitude_comparison_rows"]),
        "broad_same_type_magnitude_rows": int(threshold.loc[2,"same_type_magnitude_comparison_rows"]),
        "interpretation_warning": (
            "These remain candidate matches. The checks compare event time, location, "
            "agency and same-label magnitude values; they do not prove that every pair "
            "is the same physical earthquake or that the catalogues are independent."
        ),
        "input_files": {"day13_matches":str(matches_path),"day14_same_type_magnitudes":str(magnitude_path)}
    }
    (out/"day16_match_validation_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print("Day 16 validation finished.")
    print(json.dumps(summary,indent=2))
    print(f"Outputs saved to: {out}")

if __name__=="__main__":
    main()
