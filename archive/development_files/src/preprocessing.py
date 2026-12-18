"""Validate and clean the downloaded earthquake catalogue."""

from pathlib import Path

import pandas as pd

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR

RAW_FILE = RAW_DATA_DIR / "usgs_india_region_raw.csv"
CLEAN_FILE = PROCESSED_DATA_DIR / "earthquake_data_clean.csv"
QUALITY_FILE = REPORTS_DIR / "data_quality_report.txt"


def preprocess_data() -> Path:
    if not RAW_FILE.exists():
        raise FileNotFoundError(
            f"Raw file not found: {RAW_FILE}\nRun: python -m src.data_collection"
        )

    df = pd.read_csv(RAW_FILE)
    initial_rows = len(df)

    required = ["event_id", "event_time", "latitude", "longitude", "magnitude"]
    missing_columns = [column for column in required if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df["event_time"] = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
    numeric_columns = ["latitude", "longitude", "depth_km", "magnitude", "significance"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Remove exact duplicate event IDs, retaining the first catalogue record.
    df = df.drop_duplicates(subset=["event_id"], keep="first")

    # Remove records without a usable timestamp, coordinates or magnitude.
    df = df.dropna(subset=["event_time", "latitude", "longitude", "magnitude"])

    # Validate geographical coordinate ranges.
    df = df[
        df["latitude"].between(-90, 90)
        & df["longitude"].between(-180, 180)
    ]

    # Keep depth values as supplied by USGS; do not silently discard unusual values.
    df["event_date"] = df["event_time"].dt.date.astype(str)
    df["year"] = df["event_time"].dt.year
    df["month"] = df["event_time"].dt.month

    df = df.sort_values("event_time").reset_index(drop=True)
    df.to_csv(CLEAN_FILE, index=False)

    lines = [
        "INDIA SEISMIC INTELLIGENCE - DATA QUALITY REPORT",
        "=" * 55,
        f"Rows in raw file: {initial_rows:,}",
        f"Rows in cleaned file: {len(df):,}",
        f"Rows removed: {initial_rows - len(df):,}",
        f"Unique event IDs: {df['event_id'].nunique():,}",
        f"Date range: {df['event_time'].min()} to {df['event_time'].max()}",
        f"Latitude range: {df['latitude'].min():.3f} to {df['latitude'].max():.3f}",
        f"Longitude range: {df['longitude'].min():.3f} to {df['longitude'].max():.3f}",
        f"Magnitude range: {df['magnitude'].min():.2f} to {df['magnitude'].max():.2f}",
        f"Missing depth values: {df['depth_km'].isna().sum():,}",
        "",
        "Missing values by column:",
        df.isna().sum().to_string(),
        "",
        "Study-region caveat: the rectangular query boundary includes areas outside",
        "India's political boundary. Maps and conclusions must describe this accurately.",
    ]
    QUALITY_FILE.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\nClean dataset saved to: {CLEAN_FILE}")
    print(f"Quality report saved to: {QUALITY_FILE}")
    return CLEAN_FILE


if __name__ == "__main__":
    preprocess_data()
