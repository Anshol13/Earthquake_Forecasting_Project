"""Day 11: download ISC Reviewed Bulletin records and extract catalogue text.

ISC returns an HTML results page whose <pre> section contains the catalogue.
This version extracts that section instead of incorrectly rejecting the page.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
from config import PROJECT_ROOT, STUDY_REGION

ISC_ENDPOINT = "http://www.isc.ac.uk/cgi-bin/web-db-run"
ISC_REVIEWED_CUTOFF = "2024-12-01"
PAUSE_SECONDS = 2.0

class PreExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_pre = False
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() == "pre":
            self.in_pre = True

    def handle_endtag(self, tag):
        if tag.lower() == "pre":
            self.in_pre = False

    def handle_data(self, data):
        if self.in_pre:
            self.parts.append(data)

def find_usgs_file():
    candidates = [
        PROJECT_ROOT / "data" / "processed" / "earthquake_data_clean.csv",
        PROJECT_ROOT / "data" / "raw" / "usgs_india_region_raw.csv",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Could not find the Day 1 cleaned or raw USGS catalogue. Run Day 1 first."
    )

def get_project_date_range(path):
    df = pd.read_csv(path, usecols=lambda c: c in {"event_time"})
    if "event_time" not in df.columns:
        raise ValueError("The selected USGS file does not contain event_time.")
    dates = pd.to_datetime(df["event_time"], utc=True, errors="coerce").dropna()
    if dates.empty:
        raise ValueError("No valid event_time values were found in the USGS file.")
    return dates.min().date(), dates.max().date()

def make_query(start_date, end_date):
    r = STUDY_REGION
    params = {
        "out_format": "CATCSV",
        "request": "REVIEWED",
        "searchshape": "RECT",
        "bot_lat": r["min_latitude"],
        "top_lat": r["max_latitude"],
        "left_lon": r["min_longitude"],
        "right_lon": r["max_longitude"],
        "start_year": start_date.year,
        "start_month": start_date.month,
        "start_day": start_date.day,
        "start_time": "00:00:00",
        "end_year": end_date.year,
        "end_month": end_date.month,
        "end_day": end_date.day,
        "end_time": "23:59:59",
        "req_mag_agcy": "prime",
        "req_mag_type": "Any",
    }
    return ISC_ENDPOINT + "?" + urlencode(params)

def extract_catalogue_response(content: bytes, year: int):
    raw = content.decode("utf-8-sig", errors="replace")
    parser = PreExtractor()
    parser.feed(raw)
    pre_text = "".join(parser.parts).strip()

    if not pre_text:
        raise ValueError(
            f"ISC response for {year} did not contain a <pre> catalogue section. "
            "The response may be an error or service information page. "
            f"Response begins: {raw[:500]}"
        )

    lines = pre_text.splitlines()
    header_index = None
    for i, line in enumerate(lines):
        if line.strip().startswith("EVENTID,"):
            header_index = i
            break

    if header_index is None:
        raise ValueError(
            f"ISC response for {year} contained a <pre> block but no EVENTID CSV header. "
            f"Catalogue preview: {pre_text[:700]}"
        )

    # Keep the CSV header and all event rows, removing decorative text above it.
    catalogue_lines = lines[header_index:]
    data_lines = [
        line for line in catalogue_lines[1:]
        if line.strip() and not line.strip().startswith("---")
    ]
    if not data_lines:
        raise ValueError(f"ISC returned a header but no event rows for {year}.")

    return "\n".join([catalogue_lines[0]] + data_lines) + "\n", raw

def download_year(start_date, end_date, target):
    url = make_query(start_date, end_date)
    req = Request(url, headers={
        "User-Agent": "Mozilla/5.0 (compatible; academic earthquake catalogue comparison)",
        "Accept": "text/html,text/plain,*/*",
    })
    with urlopen(req, timeout=180) as response:
        content = response.read()
        status = response.status
        content_type = response.headers.get("Content-Type", "")
        final_url = response.geturl()

    catalogue_text, raw_html = extract_catalogue_response(content, start_date.year)
    target.write_text(catalogue_text, encoding="utf-8")
    return {
        "bytes": len(content),
        "status": status,
        "content_type": content_type,
        "final_url": final_url,
        "query_url": url,
        "raw_html_preview": raw_html[:500],
        "catalogue_preview": catalogue_text.splitlines()[:5],
        "catalogue_rows": max(0, len(catalogue_text.splitlines()) - 1),
    }

def main():
    usgs_path = find_usgs_file()
    usgs_start, usgs_end = get_project_date_range(usgs_path)

    start_date = max(usgs_start, datetime(2000, 1, 1).date())
    cutoff = datetime.strptime(ISC_REVIEWED_CUTOFF, "%Y-%m-%d").date()
    end_date = min(usgs_end, cutoff)
    if start_date > end_date:
        raise ValueError("There is no date overlap between USGS and the selected ISC period.")

    out_dir = PROJECT_ROOT / "data" / "raw" / "isc_reviewed"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []

    print(f"USGS date range: {usgs_start} to {usgs_end}")
    print(f"ISC comparison range: {start_date} to {end_date}")
    print("Downloading ISC Reviewed Bulletin catalogue in yearly files...")
    print("The ISC HTML results page will be converted to its catalogue text section.")

    for year in range(start_date.year, end_date.year + 1):
        piece_start = max(start_date, datetime(year, 1, 1).date())
        piece_end = min(end_date, datetime(year, 12, 31).date())
        target = out_dir / f"isc_reviewed_{year}.csv"

        # Always re-download existing files created by the earlier faulty version.
        print(f"Downloading {year} ({piece_start} to {piece_end})...")
        info = download_year(piece_start, piece_end, target)
        print(
            f"  Saved {target.name}: {info['catalogue_rows']:,} catalogue rows "
            f"(HTTP {info['status']}, {info['content_type']})"
        )
        manifest.append({
            "year": year,
            "start_date": str(piece_start),
            "end_date": str(piece_end),
            "file": str(target),
            **info,
        })
        time.sleep(PAUSE_SECONDS)

    metadata = {
        "task": "ISC Reviewed Bulletin download and HTML catalogue extraction",
        "primary_catalogue": "USGS",
        "comparison_catalogue": "International Seismological Centre Reviewed Bulletin",
        "usgs_source_file": str(usgs_path),
        "usgs_date_range": [str(usgs_start), str(usgs_end)],
        "isc_download_date_utc": datetime.now(timezone.utc).isoformat(),
        "isc_reviewed_cutoff_used": ISC_REVIEWED_CUTOFF,
        "comparison_date_range": [str(start_date), str(end_date)],
        "study_rectangle": STUDY_REGION,
        "magnitude_selection": "All magnitude types associated with prime hypocentre; no minimum magnitude filter",
        "download_method": "ISC official web-db-run CATCSV response; extract CSV-like catalogue from HTML pre block",
        "files": manifest,
        "important_notes": [
            "ISC data are stored separately from USGS; no merging or model retraining is performed.",
            "The ISC results page is HTML, but the event catalogue is contained in its preformatted text section.",
            "The Reviewed Bulletin is a reviewed subset, not the full ISC Bulletin.",
            "Magnitude scales and catalogue coverage may differ between ISC and USGS.",
            "The yearly catalogue files should be checked for consistent headers before event matching.",
            "The Reviewed Bulletin cutoff must be checked again when writing the paper."
        ],
    }
    meta_path = out_dir / "isc_download_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    preview = []
    for item in manifest:
        preview.append(f"YEAR {item['year']}")
        preview.extend(item["catalogue_preview"])
        preview.append(f"Extracted catalogue rows: {item['catalogue_rows']}")
        preview.append("")
    preview_path = out_dir / "isc_csv_preview.txt"
    preview_path.write_text("\n".join(preview), encoding="utf-8")

    print("\nDAY 11 DOWNLOAD COMPLETE")
    print(f"ISC files saved in: {out_dir}")
    print(f"Metadata: {meta_path}")
    print(f"Preview: {preview_path}")
    print("\nNo USGS data were changed. No catalogues were merged. No models were retrained.")
    print("Upload isc_download_metadata.json and isc_csv_preview.txt for inspection.")

if __name__ == "__main__":
    main()
