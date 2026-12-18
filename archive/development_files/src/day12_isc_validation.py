from pathlib import Path
import csv
import json
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = PROJECT_DIR / "data" / "raw" / "isc_reviewed"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed" / "isc_reviewed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EVENT_COLUMNS = [
    "event_id", "event_type", "origin_agency", "date", "time",
    "latitude", "longitude", "depth_km", "depth_fixed"
]

def to_float(value):
    value = value.strip()
    if value == "":
        return None
    return float(value)

def parse_catalogue_file(path, events, magnitudes, report):
    year = path.stem.split("_")[-1]
    report["files"][path.name] = {
        "valid_event_rows": 0,
        "skipped_non_event_lines": 0,
        "invalid_event_rows": 0
    }

    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                report["files"][path.name]["skipped_non_event_lines"] += 1
                continue
            if line == "STOP" or line.startswith("Agencies whose data") or line.startswith("Wed "):
                report["files"][path.name]["skipped_non_event_lines"] += 1
                continue

            try:
                row = next(csv.reader([line], skipinitialspace=True))
            except Exception as exc:
                report["files"][path.name]["invalid_event_rows"] += 1
                report["invalid_rows"].append({
                    "file": path.name, "line": line_number, "reason": f"CSV read error: {exc}"
                })
                continue

            # Ignore headings and other non-event text.
            if not row or not row[0].strip().isdigit():
                report["files"][path.name]["skipped_non_event_lines"] += 1
                continue

            # First 9 fields describe the event. Remaining fields are repeating
            # magnitude-author, magnitude-type, magnitude-value triplets.
            if len(row) < 9 or (len(row) - 9) % 3 != 0:
                report["files"][path.name]["invalid_event_rows"] += 1
                report["invalid_rows"].append({
                    "file": path.name, "line": line_number,
                    "reason": f"Unexpected number of columns: {len(row)}"
                })
                continue

            try:
                event = {
                    "event_id": row[0].strip(),
                    "event_type": row[1].strip(),
                    "origin_agency": row[2].strip(),
                    "date": row[3].strip(),
                    "time": row[4].strip(),
                    "latitude": to_float(row[5]),
                    "longitude": to_float(row[6]),
                    "depth_km": to_float(row[7]),
                    "depth_fixed": row[8].strip()
                }
                if event["latitude"] is None or event["longitude"] is None or not event["date"]:
                    raise ValueError("Missing date or coordinates")
                events.append(event)

                magnitude_number = 0
                for index in range(9, len(row), 3):
                    agency = row[index].strip()
                    magnitude_type = row[index + 1].strip()
                    magnitude_value_text = row[index + 2].strip()
                    if not magnitude_type and not magnitude_value_text:
                        continue
                    if not magnitude_type or not magnitude_value_text:
                        report["warnings"].append({
                            "file": path.name, "line": line_number,
                            "event_id": event["event_id"],
                            "warning": "Incomplete magnitude triplet"
                        })
                        continue
                    try:
                        magnitude_value = float(magnitude_value_text)
                    except ValueError:
                        report["warnings"].append({
                            "file": path.name, "line": line_number,
                            "event_id": event["event_id"],
                            "warning": f"Non-numeric magnitude: {magnitude_value_text}"
                        })
                        continue
                    magnitude_number += 1
                    magnitudes.append({
                        "event_id": event["event_id"],
                        "magnitude_number": magnitude_number,
                        "magnitude_agency": agency,
                        "magnitude_type": magnitude_type,
                        "magnitude_value": magnitude_value
                    })

                report["files"][path.name]["valid_event_rows"] += 1
            except Exception as exc:
                report["files"][path.name]["invalid_event_rows"] += 1
                report["invalid_rows"].append({
                    "file": path.name, "line": line_number,
                    "reason": str(exc)
                })

def write_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def main():
    report = {
        "input_folder": str(INPUT_DIR),
        "output_folder": str(OUTPUT_DIR),
        "files": {},
        "invalid_rows": [],
        "warnings": []
    }
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"Cannot find {INPUT_DIR}. Extract this package into your project folder "
            "and make sure the yearly ISC CSV files are in data/raw/isc_reviewed/."
        )

    files = sorted(INPUT_DIR.glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No .csv files found in {INPUT_DIR}. Copy the downloaded ISC yearly files there."
        )

    events, magnitudes = [], []
    for path in files:
        parse_catalogue_file(path, events, magnitudes, report)

    event_ids = [row["event_id"] for row in events]
    duplicates = sorted([event_id for event_id, count in Counter(event_ids).items() if count > 1])
    report["summary"] = {
        "input_files": len(files),
        "valid_event_records": len(events),
        "magnitude_measurements": len(magnitudes),
        "unique_event_ids": len(set(event_ids)),
        "duplicate_event_id_rows": len(events) - len(set(event_ids)),
        "duplicate_event_ids_preview": duplicates[:50],
        "invalid_event_rows": len(report["invalid_rows"]),
        "warnings": len(report["warnings"])
    }

    # Yearly counts are based only on valid event records.
    yearly = Counter(row["date"][:4] for row in events if len(row["date"]) >= 4)
    yearly_rows = [{"year": year, "valid_event_records": yearly[year]} for year in sorted(yearly)]

    write_csv(OUTPUT_DIR / "isc_clean_events.csv", events, EVENT_COLUMNS)
    write_csv(
        OUTPUT_DIR / "isc_magnitude_measurements.csv",
        magnitudes,
        ["event_id", "magnitude_number", "magnitude_agency", "magnitude_type", "magnitude_value"]
    )
    write_csv(
        OUTPUT_DIR / "isc_yearly_event_counts.csv",
        yearly_rows,
        ["year", "valid_event_records"]
    )

    # Useful checks; these are flags, not automatic deletions.
    report["quality_checks"] = {
        "events_missing_coordinates": sum(
            1 for row in events if row["latitude"] is None or row["longitude"] is None
        ),
        "events_outside_requested_rectangle": sum(
            1 for row in events
            if row["latitude"] < 5 or row["latitude"] > 38
            or row["longitude"] < 67 or row["longitude"] > 100
        ),
        "events_with_no_magnitude_measurement": sum(
            1 for row in events if row["event_id"] not in {m["event_id"] for m in magnitudes}
        )
    }

    with (OUTPUT_DIR / "isc_validation_report.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("\nISC VALIDATION FINISHED")
    print("-----------------------")
    print(f"Files read: {report['summary']['input_files']}")
    print(f"Valid earthquake records: {report['summary']['valid_event_records']}")
    print(f"Magnitude measurements: {report['summary']['magnitude_measurements']}")
    print(f"Duplicate event-ID rows: {report['summary']['duplicate_event_id_rows']}")
    print(f"Invalid event rows: {report['summary']['invalid_event_rows']}")
    print(f"Warnings: {report['summary']['warnings']}")
    print(f"\nOutputs saved in: {OUTPUT_DIR}")
    print("Original downloaded ISC files were not changed.")

if __name__ == "__main__":
    main()
