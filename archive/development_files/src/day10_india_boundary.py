"""Day 10: classify earthquake records and 2-degree cells against India's boundary.

This is a geographical classification step only. It does not retrain models
or change the Day 8/9 results.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import shape, Point, box
from shapely.ops import unary_union

from config import PROJECT_ROOT, STUDY_REGION

GRID_DEGREES = 2.0
BOUNDARY_URL = (
    "https://raw.githubusercontent.com/datameet/maps/master/"
    "Country/india-soi.geojson"
)
BOUNDARY_CREDIT = (
    "DataMeet India community, india-soi.geojson; source described as "
    "Census of India Districts 2011 / Survey of India. "
    "See DataMeet maps/Country/README.md for source and licence details."
)

def find_catalogue() -> Path:
    candidates = [
        PROJECT_ROOT / "data" / "processed" / "earthquake_data_clean.csv",
        PROJECT_ROOT / "data" / "raw" / "usgs_india_region_raw.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not find data/processed/earthquake_data_clean.csv or "
        "data/raw/usgs_india_region_raw.csv. Run Day 1 first."
    )

def get_boundary() -> Path:
    target = PROJECT_ROOT / "data" / "raw" / "geography" / "india-soi.geojson"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 100_000:
        print(f"Using saved India boundary: {target}")
        return target

    print("Downloading the DataMeet Survey of India boundary file...")
    request = urllib.request.Request(
        BOUNDARY_URL,
        headers={"User-Agent": "India-Seismic-Intelligence-Academic-Project/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            content = response.read()
    except Exception as exc:
        raise RuntimeError(
            "Could not download the India boundary. Check your internet connection "
            "and run Day 10 again. Source: " + BOUNDARY_URL
        ) from exc

    if len(content) < 100_000:
        raise ValueError("The downloaded boundary file is unexpectedly small.")
    # Validate JSON before saving.
    parsed = json.loads(content.decode("utf-8"))
    if parsed.get("type") != "FeatureCollection" or not parsed.get("features"):
        raise ValueError("Downloaded file is not a valid GeoJSON FeatureCollection.")
    target.write_bytes(content)
    return target

def load_india_geometry(path: Path):
    with path.open("r", encoding="utf-8") as f:
        geo = json.load(f)
    geometries = []
    for feature in geo.get("features", []):
        geom = feature.get("geometry")
        if geom:
            geometries.append(shape(geom))
    if not geometries:
        raise ValueError("No usable polygon geometry was found in the boundary file.")
    merged = unary_union(geometries)
    if merged.is_empty:
        raise ValueError("The combined India boundary geometry is empty.")
    # Repair minor geometry defects where supported by the installed Shapely.
    if not merged.is_valid:
        merged = merged.buffer(0)
    return merged

def classify_events(events: pd.DataFrame, india):
    points = [Point(xy) for xy in zip(events["longitude"], events["latitude"])]
    inside = np.array([india.covers(point) for point in points], dtype=bool)
    events = events.copy()
    events["geography_class"] = np.where(
        inside, "India", "Outside India (within study rectangle)"
    )
    return events

def build_grid_summary(india):
    r = STUDY_REGION
    min_lat, max_lat = r["min_latitude"], r["max_latitude"]
    min_lon, max_lon = r["min_longitude"], r["max_longitude"]
    rows = []
    for lat in np.arange(min_lat, max_lat, GRID_DEGREES):
        for lon in np.arange(min_lon, max_lon, GRID_DEGREES):
            # Clip the final edge cells to the study rectangle, matching
            # the corrected forecasting grid used by the main model.
            cell_max_lat = min(lat + GRID_DEGREES, max_lat)
            cell_max_lon = min(lon + GRID_DEGREES, max_lon)
            cell = box(lon, lat, cell_max_lon, cell_max_lat)
            center = Point((lon + cell_max_lon) / 2, (lat + cell_max_lat) / 2)
            intersects = india.intersects(cell)
            center_inside = india.covers(center)
            if center_inside:
                category = "India (cell centre inside)"
            elif intersects:
                category = "Boundary-intersecting (centre outside)"
            else:
                category = "Outside India"
            rows.append({
                "cell_lat": float(lat),
                "cell_lon": float(lon),
                "latitude_center": float((lat + cell_max_lat) / 2),
                "longitude_center": float((lon + cell_max_lon) / 2),
                "geography_class": category,
                "cell_intersects_india": bool(intersects),
                "cell_centre_inside_india": bool(center_inside),
            })
    return pd.DataFrame(rows)

def main():
    try:
        import shapely
    except ImportError as exc:
        raise ImportError(
            "Shapely is required. Activate .venv and run: "
            "python -m pip install shapely"
        ) from exc

    source = find_catalogue()
    boundary_path = get_boundary()
    india = load_india_geometry(boundary_path)

    events = pd.read_csv(source, low_memory=False)
    required = {"event_time", "latitude", "longitude", "magnitude"}
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"Catalogue is missing required columns: {sorted(missing)}")

    events["event_time"] = pd.to_datetime(events["event_time"], utc=True, errors="coerce")
    for col in ["latitude", "longitude", "magnitude"]:
        events[col] = pd.to_numeric(events[col], errors="coerce")
    events = events.dropna(subset=["event_time", "latitude", "longitude", "magnitude"])

    r = STUDY_REGION
    events = events[
        events["latitude"].between(r["min_latitude"], r["max_latitude"])
        & events["longitude"].between(r["min_longitude"], r["max_longitude"])
    ].copy()
    if events.empty:
        raise ValueError("No earthquake records remain inside the configured study rectangle.")

    classified = classify_events(events, india)
    classified["is_m4_plus"] = classified["magnitude"] >= 4.0

    grid = build_grid_summary(india)
    out = PROJECT_ROOT / "outputs" / "evaluation"
    out.mkdir(parents=True, exist_ok=True)

    event_summary = (
        classified.groupby("geography_class")
        .agg(
            earthquake_records=("magnitude", "size"),
            m4_plus_records=("is_m4_plus", "sum"),
            first_event=("event_time", "min"),
            last_event=("event_time", "max"),
            mean_magnitude=("magnitude", "mean"),
            maximum_magnitude=("magnitude", "max"),
        )
        .reset_index()
    )
    event_summary["first_event"] = event_summary["first_event"].astype(str)
    event_summary["last_event"] = event_summary["last_event"].astype(str)

    grid_summary = (
        grid.groupby("geography_class")
        .agg(
            grid_cells=("geography_class", "size"),
            cells_intersecting_india=("cell_intersects_india", "sum"),
            cells_with_centre_inside_india=("cell_centre_inside_india", "sum"),
        )
        .reset_index()
    )

    classified.to_csv(out / "day10_event_geography_classification.csv", index=False)
    event_summary.to_csv(out / "day10_event_geography_summary.csv", index=False)
    grid.to_csv(out / "day10_grid_geography_classification.csv", index=False)
    grid_summary.to_csv(out / "day10_grid_geography_summary.csv", index=False)

    metadata = {
        "task": "India boundary classification",
        "source_catalogue": str(source),
        "boundary_file": str(boundary_path),
        "boundary_url": BOUNDARY_URL,
        "boundary_credit": BOUNDARY_CREDIT,
        "grid_degrees": GRID_DEGREES,
        "grid_note": (
            "Nominal 2-degree cells; final northern/eastern edge cells are "
            "clipped to the configured study rectangle, matching the main "
            "forecasting grid."
        ),
        "study_rectangle": STUDY_REGION,
        "event_records_in_rectangle": int(len(classified)),
        "event_records_inside_india": int((classified.geography_class == "India").sum()),
        "event_records_outside_india": int((classified.geography_class != "India").sum()),
        "m4_plus_records_inside_india": int(
            ((classified.geography_class == "India") & classified.is_m4_plus).sum()
        ),
        "m4_plus_records_outside_india": int(
            ((classified.geography_class != "India") & classified.is_m4_plus).sum()
        ),
        "shapely_version": shapely.__version__,
        "important_note": (
            "Point-in-polygon classification is based on the selected DataMeet "
            "Survey of India boundary file. It is a research classification, not "
            "a legal determination of disputed territory. Outside India means "
            "outside this polygon but still inside the broad study rectangle; "
            "it includes neighbouring land and ocean areas."
        ),
    }
    with (out / "day10_boundary_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\nDAY 10 COMPLETE")
    print(f"Catalogue: {source}")
    print(f"Boundary: {boundary_path}")
    print("\nEarthquake records by geography:")
    print(event_summary.to_string(index=False))
    print("\nGrid cells by geography:")
    print(grid_summary.to_string(index=False))
    print("\nCreated files in outputs/evaluation/:")
    print(" - day10_event_geography_classification.csv")
    print(" - day10_event_geography_summary.csv")
    print(" - day10_grid_geography_classification.csv")
    print(" - day10_grid_geography_summary.csv")
    print(" - day10_boundary_metadata.json")
    print("\nNo models were retrained and no previous results were changed.")

if __name__ == "__main__":
    main()
