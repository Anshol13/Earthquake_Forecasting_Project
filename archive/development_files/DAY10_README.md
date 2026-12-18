# Day 10 — India boundary and regional classification

## What this stage does
Day 10 adds a national boundary reference to the existing regional earthquake catalogue. It classifies:
- earthquake records as inside India or outside India (but still inside the existing study rectangle);
- 2° × 2° grid cells as India-centre-inside, boundary-intersecting, or outside India.

It also counts earthquake records and M4+ records in each category.

**This stage does not retrain models or change earlier results.** It prepares geographical summaries so we can decide how to report India-focused and regional results.

## Boundary source
DataMeet India community, `Country/india-soi.geojson`:
https://github.com/datameet/maps/blob/master/Country/india-soi.geojson

The DataMeet Country README describes `india-soi.geojson` as dissolved official Indian shapefile data sourced from Census of India Districts 2011 / Survey of India, with CC BY-SA 2.5 / ODbL licence information. Check the repository README and retain attribution when using the boundary in a paper:
https://github.com/datameet/maps/blob/master/Country/README.md

The boundary file is downloaded automatically and saved to:
`data/raw/geography/india-soi.geojson`

Boundary depictions and disputed territories can be sensitive. The result is a research classification based on the selected boundary file, not a legal determination of disputed territory. State the exact source and version in the paper.

## Setup and run
1. Extract this ZIP into the existing project folder. Do not delete or overwrite earlier project files.
2. Open the existing project folder in VS Code.
3. Activate the virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

4. Install the one additional package:

```powershell
python -m pip install shapely
```

5. Run:

```powershell
python run_day10.py
```

An internet connection is needed for the first run to download the boundary. Later runs reuse the saved boundary file.

## Output files
All files are saved in `outputs/evaluation/`:

1. `day10_event_geography_classification.csv` — every earthquake record with its geography label.
2. `day10_event_geography_summary.csv` — number of all and M4+ records inside/outside India.
3. `day10_grid_geography_classification.csv` — geography label for each 2° grid cell.
4. `day10_grid_geography_summary.csv` — number of grid cells in each category.
5. `day10_boundary_metadata.json` — source, settings, counts and limitations.

## How to interpret the labels
- `India`: earthquake point is covered by the selected India polygon.
- `Outside India (within study rectangle)`: point is outside that polygon but inside the existing 5–38° N, 67–100° E study rectangle. This includes neighbouring land and ocean; it should not be described as only neighbouring countries.
- `India (cell centre inside)`: the centre of the 2° cell falls inside India.
- `Boundary-intersecting (centre outside)`: the cell touches/intersects the India polygon, but its centre is outside.
- `Outside India`: cell does not intersect the India polygon.

For the main India-only model evaluation, the cleanest first choice is to include grid cells whose centres are inside India. Boundary-intersecting cells should be reported separately or included only after we explicitly choose and document a rule. Do not silently mix these categories.

## Important interpretation
An earthquake outside India is not automatically known to affect India. This stage only classifies its location. Physical influence depends on factors such as magnitude, depth, distance and tectonic setting, which this project does not directly model.
