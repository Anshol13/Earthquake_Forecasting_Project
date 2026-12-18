
"""Create monthly grid-cell forecasting rows with leakage-aware features."""

import numpy as np
import pandas as pd

from config import PROCESSED_DATA_DIR, REPORTS_DIR, STUDY_REGION


INPUT_FILE = PROCESSED_DATA_DIR / "earthquake_data_clean.csv"
OUTPUT_FILE = PROCESSED_DATA_DIR / "forecasting_dataset.csv"

GRID_DEG = 2.0
TARGET_MAG = 4.0
HORIZON_DAYS = 30
HISTORY_DAYS = 365


def build_dataset():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"{INPUT_FILE} not found. Complete Day 1 first."
        )

    # ---------------------------------------------------------
    # 1. Load and clean earthquake catalogue
    # ---------------------------------------------------------

    df = pd.read_csv(INPUT_FILE, parse_dates=["event_time"])

    df["event_time"] = pd.to_datetime(
        df["event_time"], utc=True, errors="coerce"
    )

    for col in ["latitude", "longitude", "magnitude", "depth_km"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(
        subset=["event_time", "latitude", "longitude", "magnitude"]
    )

    df = df.sort_values("event_time").reset_index(drop=True)

    # ---------------------------------------------------------
    # 2. Define study area
    # ---------------------------------------------------------

    min_lat = STUDY_REGION["min_latitude"]
    max_lat = STUDY_REGION["max_latitude"]
    min_lon = STUDY_REGION["min_longitude"]
    max_lon = STUDY_REGION["max_longitude"]

    # Keep only earthquake records inside the study rectangle.
    df = df[
        df["latitude"].between(min_lat, max_lat)
        & df["longitude"].between(min_lon, max_lon)
    ].copy()

    # ---------------------------------------------------------
    # 3. Create grid cells
    # ---------------------------------------------------------

    # Grid starts at the minimum latitude and longitude.
    # Final cells can be smaller than 2 degrees to ensure
    # the entire study rectangle is covered.

    lat_starts = np.arange(min_lat, max_lat, GRID_DEG)
    lon_starts = np.arange(min_lon, max_lon, GRID_DEG)

    df["grid_lat"] = (
        min_lat
        + np.floor(
            (df["latitude"] - min_lat) / GRID_DEG
        ) * GRID_DEG
    )

    df["grid_lon"] = (
        min_lon
        + np.floor(
            (df["longitude"] - min_lon) / GRID_DEG
        ) * GRID_DEG
    )

    # Create all grid cells, including cells with no earthquakes.
    grid = [
        (float(lat), float(lon))
        for lat in lat_starts
        for lon in lon_starts
    ]

    # ---------------------------------------------------------
    # 4. Group earthquake records by grid cell
    # ---------------------------------------------------------

    grouped = {}

    ns_day = 86_400_000_000_000

    df["time_ns"] = df["event_time"].astype("int64")

    for key, group in df.groupby(["grid_lat", "grid_lon"]):

        grouped[(float(key[0]), float(key[1]))] = (
            group.sort_values("time_ns")
        )

    # ---------------------------------------------------------
    # 5. Define monthly forecast origins
    # ---------------------------------------------------------

    # First forecast origin must have a complete 365-day
    # historical window available.

    first_valid_origin = (
        df["event_time"].min()
        + pd.Timedelta(days=HISTORY_DAYS)
    )

    first_month_start = (
        first_valid_origin.normalize().replace(day=1)
    )

    if first_month_start < first_valid_origin:
        first_month_start = (
            first_month_start + pd.offsets.MonthBegin(1)
        )

    first_origin = first_month_start

    last_origin = (
        df["event_time"].max().floor("D")
        - pd.Timedelta(days=HORIZON_DAYS)
    )

    origins = pd.date_range(
        first_origin,
        last_origin,
        freq="MS",
        tz="UTC"
    )

    if len(origins) < 12:
        raise ValueError(
            f"Only {len(origins)} monthly origins available; "
            "need at least 12."
        )

    # ---------------------------------------------------------
    # 6. Build forecasting rows
    # ---------------------------------------------------------

    rows = []

    print(f"Grid cells: {len(grid)} | Monthly origins: {len(origins)}")
    print(f"Earthquake records inside study area: {len(df):,}")

    for lat0, lon0 in grid:

        group = grouped.get((lat0, lon0))

        if group is None:

            times = np.array([], dtype=np.int64)
            mags = np.array([], dtype=float)
            depths = np.array([], dtype=float)

        else:

            times = group["time_ns"].to_numpy(dtype=np.int64)
            mags = group["magnitude"].to_numpy(dtype=float)
            depths = group["depth_km"].to_numpy(dtype=float)

        # Only earthquakes with magnitude >= 4 are used
        # for the future target.

        target_times = times[mags >= TARGET_MAG]

        # Calculate the actual boundaries of each grid cell.
        # This handles the smaller final edge cells correctly.

        cell_max_lat = min(lat0 + GRID_DEG, max_lat)
        cell_max_lon = min(lon0 + GRID_DEG, max_lon)

        latitude_center = (lat0 + cell_max_lat) / 2
        longitude_center = (lon0 + cell_max_lon) / 2

        for origin in origins:

            t = origin.value

            # Historical windows
            left30 = np.searchsorted(
                times, t - 30 * ns_day, side="left"
            )

            left90 = np.searchsorted(
                times, t - 90 * ns_day, side="left"
            )

            left365 = np.searchsorted(
                times, t - HISTORY_DAYS * ns_day, side="left"
            )

            right = np.searchsorted(
                times, t, side="left"
            )

            recent_mags = mags[left365:right]
            recent_depths = depths[left365:right]

            valid_depths = recent_depths[
                np.isfinite(recent_depths)
            ]

            if right > left365:
                last_event_days = (
                    (t - times[right - 1]) / ns_day
                )
            else:
                last_event_days = HISTORY_DAYS + 1

            # Future target window:
            # [forecast origin, forecast origin + 30 days)

            y0 = np.searchsorted(
                target_times, t, side="left"
            )

            y1 = np.searchsorted(
                target_times,
                t + HORIZON_DAYS * ns_day,
                side="left"
            )

            rows.append({

                "forecast_origin": origin,

                "grid_lat": lat0,
                "grid_lon": lon0,

                "latitude_center": latitude_center,
                "longitude_center": longitude_center,

                "events_previous_30d": right - left30,
                "events_previous_90d": right - left90,
                "events_previous_365d": right - left365,

                "mean_magnitude_previous_365d": (
                    float(np.nanmean(recent_mags))
                    if len(recent_mags) else 0.0
                ),

                "max_magnitude_previous_365d": (
                    float(np.nanmax(recent_mags))
                    if len(recent_mags) else 0.0
                ),

                "mean_depth_previous_365d": (
                    float(np.nanmean(valid_depths))
                    if len(valid_depths) else 0.0
                ),

                "days_since_last_event": float(last_event_days),

                "origin_month": origin.month,

                "target_event_m4_next_30d": int(y1 > y0),

            })

    # ---------------------------------------------------------
    # 7. Create and save forecasting dataset
    # ---------------------------------------------------------

    result = pd.DataFrame(rows)

    result = result.sort_values(
        ["forecast_origin", "grid_lat", "grid_lon"]
    ).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    result.to_csv(OUTPUT_FILE, index=False)

    # ---------------------------------------------------------
    # 8. Save dataset summary
    # ---------------------------------------------------------

    summary = [

        "FORECASTING DATASET SUMMARY",
        "=" * 48,

        f"Source catalogue rows inside study area: {len(df):,}",

        f"Grid resolution: Up to {GRID_DEG} x {GRID_DEG} degrees",

        f"Study area: Latitude {min_lat} to {max_lat}, "
        f"Longitude {min_lon} to {max_lon}",

        f"Number of grid cells: {len(grid):,}",

        f"Forecast horizon: {HORIZON_DAYS} days",

        f"Historical window: {HISTORY_DAYS} days",

        f"Target: At least one M>={TARGET_MAG} event "
        f"in the next {HORIZON_DAYS} days",

        f"Rows: {len(result):,}",

        f"Positive rows: "
        f"{int(result['target_event_m4_next_30d'].sum()):,}",

        f"Negative rows: "
        f"{int((result['target_event_m4_next_30d'] == 0).sum()):,}",

        f"Positive prevalence: "
        f"{result['target_event_m4_next_30d'].mean():.6f}",

        f"Origins: {result['forecast_origin'].min()} "
        f"to {result['forecast_origin'].max()}",

        "Geography: India-centred rectangular region, "
        "not the exact political boundary of India.",

        "Historical features use events before the forecast origin.",

        "Target uses events from forecast origin up to "
        "(but not including) day 30.",

        "Final edge cells may be smaller than 2 degrees "
        "to keep the entire study area inside the grid.",

    ]

    summary_file = REPORTS_DIR / "forecast_dataset_summary.txt"

    summary_file.write_text(
        "\n".join(summary),
        encoding="utf-8"
    )

    print("\n".join(summary))

    print(f"\nSaved dataset: {OUTPUT_FILE}")
    print(f"Saved summary: {summary_file}")

    return result


if __name__ == "__main__":
    build_dataset()
