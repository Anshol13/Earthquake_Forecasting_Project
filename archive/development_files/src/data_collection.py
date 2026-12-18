"""Download an India-centred earthquake catalogue from the USGS FDSN API."""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    MIN_MAGNITUDE,
    RAW_DATA_DIR,
    START_DATE,
    STUDY_REGION,
    USGS_API_URL,
)

OUTPUT_FILE = RAW_DATA_DIR / "usgs_india_region_raw.csv"
REQUEST_LIMIT = 20000


def make_session() -> requests.Session:
    """Create a session with retries for temporary network/server errors."""
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "IndiaSeismicIntelligence/1.0 (academic project)"})
    return session


def fetch_interval(session: requests.Session, start: datetime, end: datetime) -> list[dict]:
    """Fetch one interval; recursively split it if it reaches the API limit."""
    params = {
        "format": "geojson",
        "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
        "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
        "minlatitude": STUDY_REGION["min_latitude"],
        "maxlatitude": STUDY_REGION["max_latitude"],
        "minlongitude": STUDY_REGION["min_longitude"],
        "maxlongitude": STUDY_REGION["max_longitude"],
        "minmagnitude": MIN_MAGNITUDE,
        "orderby": "time-asc",
        "limit": REQUEST_LIMIT,
    }

    response = session.get(USGS_API_URL, params=params, timeout=90)

    # USGS documents a maximum of 20,000 events per query. A query exceeding
    # that limit can return HTTP 400 rather than a truncated result.
    if response.status_code == 400:
        duration = end - start
        if duration.total_seconds() > 86400:
            midpoint = start + duration / 2
            print(f"  Query too large; splitting interval at {midpoint:%Y-%m-%d %H:%M}")
            left = fetch_interval(session, start, midpoint)
            right = fetch_interval(session, midpoint + timedelta(seconds=1), end)
            return left + right

    response.raise_for_status()
    payload = response.json()
    features = payload.get("features", [])

    if len(features) >= REQUEST_LIMIT:
        duration = end - start
        if duration.total_seconds() <= 86400:
            raise RuntimeError(
                "USGS returned the maximum number of records even for a one-day "
                "interval. Narrow the date range or increase the minimum magnitude."
            )
        midpoint = start + duration / 2
        print(f"  API limit reached; splitting interval at {midpoint:%Y-%m-%d %H:%M}")
        left = fetch_interval(session, start, midpoint)
        right = fetch_interval(session, midpoint + timedelta(seconds=1), end)
        return left + right

    return features


def feature_to_row(feature: dict) -> dict:
    props = feature.get("properties") or {}
    geometry = feature.get("geometry") or {}
    coords = geometry.get("coordinates") or [None, None, None]

    event_time = props.get("time")
    if event_time is not None:
        event_time = pd.to_datetime(event_time, unit="ms", utc=True)

    return {
        "event_id": feature.get("id"),
        "event_time": event_time,
        "longitude": coords[0] if len(coords) > 0 else None,
        "latitude": coords[1] if len(coords) > 1 else None,
        "depth_km": coords[2] if len(coords) > 2 else None,
        "magnitude": props.get("mag"),
        "magnitude_type": props.get("magType"),
        "place": props.get("place"),
        "event_type": props.get("type"),
        "source_network": props.get("net"),
        "significance": props.get("sig"),
        "tsunami": props.get("tsunami"),
        "event_url": props.get("url"),
    }


def collect_data() -> Path:
    start_date = datetime.fromisoformat(START_DATE).replace(tzinfo=timezone.utc)
    # Use yesterday as the end date to avoid a partially populated current UTC day.
    end_date = datetime.combine(
        datetime.now(timezone.utc).date() - timedelta(days=1),
        datetime.max.time(),
        tzinfo=timezone.utc,
    )

    if start_date >= end_date:
        raise ValueError("START_DATE must be earlier than yesterday's date.")

    session = make_session()
    all_features: list[dict] = []
    cursor = start_date

    print("USGS earthquake catalogue download")
    print(f"Study bounding box: {STUDY_REGION}")
    print(f"Date range: {start_date.date()} to {end_date.date()}")
    print(f"Minimum magnitude: {MIN_MAGNITUDE}")
    print("Note: the bounding box includes areas outside India's political boundary.\n")

    while cursor < end_date:
        next_year = datetime(cursor.year + 1, 1, 1, tzinfo=timezone.utc)
        interval_end = min(next_year - timedelta(seconds=1), end_date)
        print(f"Downloading {cursor:%Y-%m-%d} to {interval_end:%Y-%m-%d} ...")
        features = fetch_interval(session, cursor, interval_end)
        print(f"  Retrieved {len(features):,} events")
        all_features.extend(features)
        cursor = interval_end + timedelta(seconds=1)
        time.sleep(0.15)

    rows = [feature_to_row(item) for item in all_features]
    df = pd.DataFrame(rows)

    if df.empty:
        raise RuntimeError(
            "The USGS query returned no events. Check your internet connection, "
            "date range and study-region settings."
        )

    df = df.drop_duplicates(subset=["event_id"], keep="first")
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
    df = df.sort_values("event_time").reset_index(drop=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved {len(df):,} unique events to:\n{OUTPUT_FILE}")
    print("\nFirst five records:")
    print(df.head().to_string(index=False))
    return OUTPUT_FILE


if __name__ == "__main__":
    collect_data()
