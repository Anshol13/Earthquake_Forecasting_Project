"""Create Day 1 summary statistics, charts and an interactive event map."""

import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

from config import FIGURES_DIR, MAPS_DIR, PROCESSED_DATA_DIR, REPORTS_DIR

CLEAN_FILE = PROCESSED_DATA_DIR / "earthquake_data_clean.csv"


def run_analysis() -> None:
    if not CLEAN_FILE.exists():
        raise FileNotFoundError(
            f"Clean dataset not found: {CLEAN_FILE}\n"
            "Run: python -m src.preprocessing"
        )

    df = pd.read_csv(CLEAN_FILE, parse_dates=["event_time"])
    if df.empty:
        raise ValueError("The cleaned dataset is empty.")

    summary = df[["magnitude", "depth_km", "latitude", "longitude"]].describe()
    summary.to_csv(REPORTS_DIR / "descriptive_statistics.csv")

    yearly = df.groupby("year").size().rename("earthquake_count").reset_index()
    yearly.to_csv(REPORTS_DIR / "yearly_event_counts.csv", index=False)

    # 1. Magnitude distribution
    plt.figure(figsize=(9, 5))
    plt.hist(df["magnitude"].dropna(), bins=30, edgecolor="black")
    plt.title("Earthquake Magnitude Distribution")
    plt.xlabel("Magnitude")
    plt.ylabel("Number of events")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "magnitude_distribution.png", dpi=180)
    plt.close()

    # 2. Depth distribution
    depth = df["depth_km"].dropna()
    plt.figure(figsize=(9, 5))
    plt.hist(depth, bins=30, edgecolor="black")
    plt.title("Earthquake Depth Distribution")
    plt.xlabel("Depth (km)")
    plt.ylabel("Number of events")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "depth_distribution.png", dpi=180)
    plt.close()

    # 3. Annual event counts
    plt.figure(figsize=(10, 5))
    plt.plot(yearly["year"], yearly["earthquake_count"], marker="o")
    plt.title("Recorded Earthquakes per Year")
    plt.xlabel("Year")
    plt.ylabel("Number of events")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "annual_event_counts.png", dpi=180)
    plt.close()

    # 4. Magnitude versus depth
    sample = df.dropna(subset=["magnitude", "depth_km"])
    if len(sample) > 15000:
        sample = sample.sample(15000, random_state=42)
    plt.figure(figsize=(9, 5))
    plt.scatter(sample["depth_km"], sample["magnitude"], alpha=0.35, s=12)
    plt.title("Earthquake Magnitude versus Depth")
    plt.xlabel("Depth (km)")
    plt.ylabel("Magnitude")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "magnitude_vs_depth.png", dpi=180)
    plt.close()

    # 5. Interactive map. This plots the queried bounding box, not a national boundary.
    map_df = df.dropna(subset=["latitude", "longitude", "magnitude"]).copy()
    if len(map_df) > 12000:
        map_df = map_df.sample(12000, random_state=42)

    fig = px.scatter_geo(
        map_df,
        lat="latitude",
        lon="longitude",
        color="magnitude",
        size=map_df["magnitude"].clip(lower=0.1),
        hover_name="place",
        hover_data={
            "event_time": True,
            "depth_km": True,
            "magnitude": ":.2f",
            "latitude": ":.3f",
            "longitude": ":.3f",
        },
        scope="asia",
        projection="natural earth",
        title="Earthquake Epicentres in the India-Centred Study Region",
        color_continuous_scale="Turbo",
    )
    fig.update_geos(
        lataxis_range=[4, 39],
        lonaxis_range=[66, 101],
        showcountries=True,
        showland=True,
    )
    fig.write_html(MAPS_DIR / "india_region_earthquake_map.html")

    # 6. Monthly distribution
    monthly = df.groupby("month").size().reindex(range(1, 13), fill_value=0)
    plt.figure(figsize=(9, 5))
    plt.bar(monthly.index, monthly.values)
    plt.title("Recorded Earthquakes by Calendar Month")
    plt.xlabel("Month")
    plt.ylabel("Number of events")
    plt.xticks(range(1, 13))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "monthly_event_counts.png", dpi=180)
    plt.close()

    print("\nDAY 1 ANALYSIS COMPLETED")
    print(f"Total cleaned events: {len(df):,}")
    print(f"Date range: {df['event_time'].min()} to {df['event_time'].max()}")
    print("\nDescriptive statistics:")
    print(summary.round(3).to_string())
    print(f"\nCharts saved in: {FIGURES_DIR}")
    print(f"Interactive map saved in: {MAPS_DIR / 'india_region_earthquake_map.html'}")
    print(f"Reports saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    run_analysis()
