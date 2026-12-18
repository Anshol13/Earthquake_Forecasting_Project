# Day 11 — ISC downloader fix

## Why the first attempt failed
The ISC service returned HTTP 200 with `Content-Type: text/html`. This is expected for its event-results page: the webpage contains the catalogue data inside a `<pre>` section. The first script rejected all HTML responses without checking for the embedded catalogue.

The fixed script extracts the `<pre>` content, locates the `EVENTID,...` header, and saves the event rows as separate yearly CSV-like text files.

## Run
Extract these files into your existing project folder, replacing only:
- `run_day11.py`
- `src/day11_isc_download.py`

Do not delete any existing project data.

Then run:

```powershell
.\.venv\Scripts\Activate.ps1
python run_day11.py
```

No package installation is required.

## Output
The files are saved under `data/raw/isc_reviewed/`:
- `isc_reviewed_YYYY.csv`
- `isc_download_metadata.json`
- `isc_csv_preview.txt`

The script re-downloads the yearly files, including any partial files from the previous failed attempt.

## What to upload
Upload:
1. `isc_download_metadata.json`
2. `isc_csv_preview.txt`

Do not upload all annual catalogue files until we confirm the format and column consistency.

## Important
The extracted files are raw catalogue text. The ISC output may contain a variable number of magnitude columns per event. We will inspect the headers and rows before parsing and matching events. No USGS data are modified or merged.
