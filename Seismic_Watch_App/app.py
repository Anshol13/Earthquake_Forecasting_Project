from datetime import date, timedelta
from pathlib import Path
import json
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import joblib

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "latitude_center", "longitude_center",
    "events_previous_30d", "events_previous_90d", "events_previous_365d",
    "mean_magnitude_previous_365d", "max_magnitude_previous_365d",
    "mean_depth_previous_365d", "days_since_last_event", "origin_month"
]
MIN_LAT, MAX_LAT, MIN_LON, MAX_LON = 5.0, 38.0, 67.0, 100.0
GRID_DEG, HISTORY_DAYS, HORIZON_DAYS = 2.0, 365, 30
TARGET_MAG = 4.0
USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"

st.set_page_config(page_title="Seismic Watch | Earthquake Forecasting", page_icon="🌍", layout="wide")

# Streamlit >=1.50 replaced use_container_width with width="stretch"; support both.
_ST_VER = tuple(int(p) for p in st.__version__.split(".")[:2] if p.isdigit())
FULL_WIDTH = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}

@st.cache_resource
def load_model():
    path = ROOT / "models" / "random_forest.joblib"
    if not path.exists():
        raise FileNotFoundError("Missing models/random_forest.joblib")
    model = joblib.load(path)

    # Seismic Watch inference compatibility patch.
    # Normalise the saved SimpleImputer metadata to float64 before inference.
    if hasattr(model, "named_steps") and "imputer" in model.named_steps:
        imputer = model.named_steps["imputer"]
        if hasattr(imputer, "fill_value"):
            imputer.fill_value = np.float64(0.0)
        if getattr(imputer, "statistics_", None) is not None:
            imputer.statistics_ = np.asarray(imputer.statistics_, dtype=np.float64)
        if hasattr(imputer, "_fill_dtype"):
            imputer._fill_dtype = np.dtype("float64")
        if hasattr(imputer, "_fit_dtype"):
            imputer._fit_dtype = np.dtype("float64")
    return model

def make_grid():
    cells = []
    for lat0 in np.arange(MIN_LAT, MAX_LAT, GRID_DEG):
        for lon0 in np.arange(MIN_LON, MAX_LON, GRID_DEG):
            lat1, lon1 = min(lat0 + GRID_DEG, MAX_LAT), min(lon0 + GRID_DEG, MAX_LON)
            cells.append({
                "grid_lat": float(lat0), "grid_lon": float(lon0),
                "lat1": float(lat1), "lon1": float(lon1),
                "latitude_center": (lat0 + lat1) / 2,
                "longitude_center": (lon0 + lon1) / 2
            })
    return pd.DataFrame(cells)

@st.cache_data(ttl=900, show_spinner=False)
def fetch_usgs(start_iso, end_iso):
    params = {
        "format": "geojson",
        "starttime": start_iso,
        "endtime": end_iso,
        "minlatitude": MIN_LAT, "maxlatitude": MAX_LAT,
        "minlongitude": MIN_LON, "maxlongitude": MAX_LON,
        "orderby": "time-asc", "limit": 20000
    }
    response = requests.get(USGS_URL, params=params, timeout=45)
    response.raise_for_status()
    payload = response.json()
    rows = []
    for feature in payload.get("features", []):
        props = feature.get("properties", {})
        coords = feature.get("geometry", {}).get("coordinates", [])
        if len(coords) < 3 or props.get("time") is None:
            continue
        rows.append({
            "event_time": pd.to_datetime(props["time"], unit="ms", utc=True),
            "latitude": float(coords[1]),
            "longitude": float(coords[0]),
            "depth_km": float(coords[2]) if coords[2] is not None else np.nan,
            "magnitude": float(props["mag"]) if props.get("mag") is not None else np.nan,
            "event_id": feature.get("id")
        })
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("USGS returned no usable earthquake records for this period.")
    df = df.dropna(subset=["event_time", "latitude", "longitude", "magnitude"])
    df = df.drop_duplicates(subset=["event_id"]).sort_values("event_time")
    if len(payload.get("features", [])) >= 20000:
        raise ValueError("USGS returned the 20,000-record query limit. Narrowing or paginating the query is required; forecast cancelled to avoid incomplete input.")
    return df

def load_local_catalogue():
    path = ROOT / "data" / "earthquake_data_clean.csv"
    df = pd.read_csv(path)
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
    for col in ["latitude", "longitude", "magnitude", "depth_km"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["event_time", "latitude", "longitude", "magnitude"])

def build_features(catalogue, origin):
    origin = pd.Timestamp(origin, tz="UTC") if pd.Timestamp(origin).tzinfo is None else pd.Timestamp(origin).tz_convert("UTC")
    start = origin - pd.Timedelta(days=HISTORY_DAYS)
    cat = catalogue[
        catalogue["event_time"].ge(start) & catalogue["event_time"].lt(origin) &
        catalogue["latitude"].between(MIN_LAT, MAX_LAT) &
        catalogue["longitude"].between(MIN_LON, MAX_LON)
    ].copy()
    if cat.empty:
        raise ValueError("No earthquake records found in the selected 365-day history window.")
    cat["grid_lat"] = MIN_LAT + np.floor((cat["latitude"] - MIN_LAT) / GRID_DEG) * GRID_DEG
    cat["grid_lon"] = MIN_LON + np.floor((cat["longitude"] - MIN_LON) / GRID_DEG) * GRID_DEG
    grid = make_grid()
    rows = []
    for cell in grid.itertuples(index=False):
        g = cat[(cat.grid_lat == cell.grid_lat) & (cat.grid_lon == cell.grid_lon)].sort_values("event_time")
        recent30 = g[g.event_time >= origin - pd.Timedelta(days=30)]
        recent90 = g[g.event_time >= origin - pd.Timedelta(days=90)]
        mags = g["magnitude"].to_numpy(dtype=float)
        depths = g["depth_km"].to_numpy(dtype=float)
        valid_depths = depths[np.isfinite(depths)]
        days_since = (origin - g.event_time.iloc[-1]).total_seconds()/86400 if len(g) else HISTORY_DAYS + 1
        rows.append({
            "grid_lat": cell.grid_lat, "grid_lon": cell.grid_lon,
            "lat1": cell.lat1, "lon1": cell.lon1,
            "latitude_center": cell.latitude_center,
            "longitude_center": cell.longitude_center,
            "events_previous_30d": len(recent30),
            "events_previous_90d": len(recent90),
            "events_previous_365d": len(g),
            "mean_magnitude_previous_365d": float(np.nanmean(mags)) if len(mags) else 0.0,
            "max_magnitude_previous_365d": float(np.nanmax(mags)) if len(mags) else 0.0,
            "mean_depth_previous_365d": float(np.nanmean(valid_depths)) if len(valid_depths) else 0.0,
            "days_since_last_event": float(days_since),
            "origin_month": int(origin.month)
        })
    result = pd.DataFrame(rows)
    return result, cat

# --------------------------------------------------------------------------
# MAP (fully offline: boundaries are bundled in data/map_boundaries.json, so
# nothing has to be downloaded by the browser and nothing can come up blank)
# --------------------------------------------------------------------------
OCEAN, LAND, LAKE = "#b7d3e8", "#eef0e6", "#b7d3e8"
VIEW_PAD = 2.5
COLORSCALE = [
    [0.00, "#ffffb2"], [0.17, "#fed976"], [0.34, "#feb24c"],
    [0.50, "#fd8d3c"], [0.67, "#f03b20"], [0.83, "#bd0026"], [1.00, "#67001f"],
]
THRESHOLD = 0.247075


_MAP_DATA_B64 = (
    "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"
    "74Z1Hy/Xf/5/8CCw4cag=="
)


@st.cache_data(show_spinner=False)
def load_boundaries():
    """Base-map outlines are embedded in this file; data/map_boundaries.json overrides them if present."""
    path = ROOT / "data" / "map_boundaries.json"
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    try:
        import base64, zlib
        return json.loads(zlib.decompress(base64.b64decode(_MAP_DATA_B64)).decode("utf-8"))
    except Exception:
        return None


def _my(lat):
    """Latitude -> Web-Mercator y so the map is not stretched."""
    lat = np.clip(np.asarray(lat, dtype=float), -85, 85)
    return np.degrees(np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)))


def _paths(paths, close=False):
    """Many [lon,lat] paths -> one x/y list separated by None (single trace)."""
    xs, ys = [], []
    for p in paths:
        if len(p) < 2:
            continue
        a = np.asarray(p, dtype=float)
        xs += a[:, 0].tolist() + [None]
        ys += _my(a[:, 1]).tolist() + [None]
    return xs, ys


def _rgba(color, alpha):
    from plotly.colors import unlabel_rgb, sample_colorscale  # noqa: F401
    r, g, b = unlabel_rgb(color)
    return f"rgba({int(r)},{int(g)},{int(b)},{alpha})"


def probability_map(frame, relative_scale=True, events=None):
    """Heat-map of cell probabilities on a bundled, offline vector base map."""
    from plotly.colors import sample_colorscale

    prob = pd.to_numeric(frame["probability"], errors="coerce").fillna(0.0).clip(0, 1).to_numpy()
    cmax = float(max(prob.max(), 0.01)) if relative_scale else 1.0
    fig = go.Figure()
    geo = load_boundaries()

    # base map: land, lakes
    if geo:
        x, y = _paths(geo["land"])
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=LAND,
                                 line=dict(width=0), hoverinfo="skip", showlegend=False))
        x, y = _paths(geo["lakes"])
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=LAKE,
                                 line=dict(color="#8fb4cf", width=0.5), hoverinfo="skip", showlegend=False))

    # heat cells (one filled polygon per cell so hovering anywhere inside works)
    for i, r in enumerate(frame.itertuples(index=False)):
        p = float(prob[i])
        colour = sample_colorscale(COLORSCALE, [min(p / cmax, 1.0)])[0]
        lons = [r.grid_lon, r.lon1, r.lon1, r.grid_lon, r.grid_lon]
        lats = [r.grid_lat, r.grid_lat, r.lat1, r.lat1, r.grid_lat]
        fig.add_trace(go.Scatter(
            x=lons, y=_my(lats).tolist(), mode="lines", fill="toself",
            fillcolor=_rgba(colour, 0.70),
            line=dict(color="rgba(51,65,85,0.55)", width=0.7),
            hoveron="fills", hoverinfo="text", showlegend=False,
            text=(f"<b>Estimated probability: {p:.2%}</b><br>"
                  f"Latitude {r.grid_lat:.0f}–{r.lat1:.0f}°N · Longitude {r.grid_lon:.0f}–{r.lon1:.0f}°E<br>"
                  f"Earthquakes in previous 365 days: {int(r.events_previous_365d)}<br>"
                  f"Largest magnitude: {r.max_magnitude_previous_365d:.1f}"),
        ))

    # borders: neighbouring countries (thin) and India (heavier)
    if geo:
        x, y = _paths(geo["borders"])
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="#475569", width=1.0),
                                 hoverinfo="skip", showlegend=False))
        x, y = _paths(geo["india"])
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color="#0f172a", width=1.8),
                                 showlegend=False, hoverinfo="skip"))

    # cells at/above the validation-selected threshold get a bold outline
    hot = frame[prob >= THRESHOLD]
    if len(hot):
        hx, hy = [], []
        for r in hot.itertuples(index=False):
            hx += [r.grid_lon, r.lon1, r.lon1, r.grid_lon, r.grid_lon, None]
            hy += _my([r.grid_lat, r.grid_lat, r.lat1, r.lat1, r.grid_lat]).tolist() + [None]
        fig.add_trace(go.Scatter(x=hx, y=hy, mode="lines", line=dict(color="#111827", width=2.2),
                                 name=f"Cells ≥ {THRESHOLD:.1%} (flagged)", hoverinfo="skip"))

    # optional: recent M4+ epicentres
    if events is not None and len(events):
        fig.add_trace(go.Scatter(
            x=events["longitude"], y=_my(events["latitude"]), mode="markers",
            marker=dict(size=np.clip((events["magnitude"] - 3) * 3.2, 4, 22), color="rgba(30,64,175,0.55)",
                        line=dict(color="white", width=0.6)),
            name="M4+ events, past 365 d", hoverinfo="text",
            text=[f"M{m:.1f} · depth {d:.0f} km · {t:%Y-%m-%d}" for m, d, t in
                  zip(events["magnitude"], events["depth_km"].fillna(0), events["event_time"])]))

    # colour bar (dummy trace carries the scale)
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip",
        marker=dict(colorscale=COLORSCALE, cmin=0, cmax=cmax, showscale=True, color=[0],
                    colorbar=dict(title=dict(text="Probability of ≥1 M4+<br>in next 30 days", side="top"),
                                  tickformat=".0%", len=0.8, thickness=14, x=1.01,
                                  outlinewidth=0, tickfont=dict(color="#e5e7eb"),
                                  title_font=dict(color="#e5e7eb", size=12))),
    ))

    # axes with lat/lon labels
    lon_ticks = list(range(70, 101, 5))
    lat_ticks = list(range(5, 41, 5))
    y0, y1 = _my([MIN_LAT - VIEW_PAD, MAX_LAT + VIEW_PAD])
    fig.update_xaxes(range=[MIN_LON - VIEW_PAD, MAX_LON + VIEW_PAD], tickvals=lon_ticks,
                     ticktext=[f"{v}°E" for v in lon_ticks], showgrid=True,
                     gridcolor="rgba(255,255,255,0.35)", gridwidth=0.5, zeroline=False,
                     constrain="domain", showline=True, linecolor="#64748b", mirror=True, tickfont=dict(color="#e5e7eb"))
    fig.update_yaxes(range=[float(y0), float(y1)], tickvals=_my(lat_ticks).tolist(),
                     ticktext=[f"{v}°N" for v in lat_ticks], showgrid=True,
                     gridcolor="rgba(255,255,255,0.35)", gridwidth=0.5, zeroline=False,
                     scaleanchor="x", scaleratio=1, constrain="domain",
                     showline=True, linecolor="#64748b", mirror=True, tickfont=dict(color="#e5e7eb"))
    fig.update_layout(
        height=740, margin=dict(l=10, r=10, t=44, b=34),
        plot_bgcolor=OCEAN, paper_bgcolor="#111827", font=dict(color="#e5e7eb"),
        hovermode="closest", dragmode="pan",
        hoverlabel=dict(bgcolor="#0f172a", font=dict(color="#f8fafc", size=13)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0.0,
                    bgcolor="rgba(255,255,255,0.92)", font=dict(size=11, color="#111827")),
    )
    if not geo:
        fig.add_annotation(text="Base-map file data/map_boundaries.json not found – showing grid only",
                           xref="paper", yref="paper", x=0.5, y=1.0, showarrow=False,
                           font=dict(color="#b91c1c", size=12))
    return fig


st.markdown("""
<style>
.main {background:#f7f9fc;}
.block-container {padding-top:1.5rem; max-width:1450px;}
.hero {background:linear-gradient(115deg,#10243a,#1d4965);padding:1.5rem 1.8rem;border-radius:16px;color:white;margin-bottom:1rem;}
.hero p {color:#dce8f1;margin-bottom:0;}
.small-note {color:#64748b;font-size:.88rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🌍 SEISMIC WATCH</h1><p>Machine-learning-based probabilistic earthquake forecasting · India-centred study region</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Forecast settings")
    mode = st.radio("Earthquake data source", ["Live USGS API", "Included historical catalogue"], help="Live mode retrieves the preceding 365 days from USGS. Historical mode uses the catalogue packaged with this project.")
    default_date = date.today() - timedelta(days=1)
    forecast_date = st.date_input("Forecast origin", value=default_date, max_value=date.today())
    st.caption("Forecast horizon: next 30 days · Target: at least one M4.0+ event per cell")
    st.subheader("Map options")
    scale_mode = st.radio("Colour scale", ["Relative (this forecast)", "Absolute (0–100%)"],
                          help="Relative stretches the colours between 0 and this forecast's highest probability so differences are easy to see. Absolute uses a fixed 0–100% scale.")
    show_events = st.checkbox("Show M4+ earthquakes of the past 365 days", value=False)
    run = st.button("Generate forecast", type="primary", **FULL_WIDTH)

# Generate the forecast before rendering the navigation tabs. The result is retained
# in session state, so switching tabs does not discard the latest forecast.
st.markdown("### Forecast overview")
st.write("Generate a probability estimate for each of the 289 grid cells using the preceding 365 days of recorded seismicity.")

if run:
    origin = pd.Timestamp(forecast_date, tz="UTC")
    start = origin - pd.Timedelta(days=365)
    try:
        with st.spinner("Retrieving earthquake records and calculating grid-cell features..."):
            if mode == "Live USGS API":
                catalogue = fetch_usgs(start.strftime("%Y-%m-%d"), origin.strftime("%Y-%m-%d"))
                data_source = "USGS live catalogue"
            else:
                catalogue = load_local_catalogue()
                data_source = "Included historical catalogue"
            features, history = build_features(catalogue, origin)
            model = load_model()
            model_input = features[FEATURES].apply(pd.to_numeric, errors="coerce").astype(np.float64)
            if model_input.isna().any().any():
                missing_cols = model_input.columns[model_input.isna().any()].tolist()
                raise ValueError(f"Forecast features contain missing numeric values: {missing_cols}")
            features["probability"] = model.predict_proba(model_input)[:, 1]
            features["threshold_flag"] = features["probability"] >= THRESHOLD
            features["forecast_origin"] = origin
            features["forecast_window_end"] = origin + pd.Timedelta(days=HORIZON_DAYS)
            st.session_state["forecast_result"] = features
            st.session_state["forecast_meta"] = {
                "origin": str(origin.date()), "source": data_source,
                "events": int(len(history)), "history_start": str(start.date()),
                "history_end": str((origin-pd.Timedelta(days=1)).date())
            }
            st.session_state["forecast_events"] = history.loc[
                history["magnitude"] >= TARGET_MAG,
                ["event_time", "latitude", "longitude", "depth_km", "magnitude"]
            ].reset_index(drop=True)
    except Exception as exc:
        st.error(f"Forecast could not be generated: {exc}")
        st.info("Check your internet connection (Live USGS mode), selected date, and installed package versions. No forecast has been fabricated.")

forecast_tab, performance_tab, about_tab = st.tabs([
    "🌍 Forecast Dashboard", "📊 Model Performance", "ℹ️ About the Project"
])

with forecast_tab:
    if "forecast_result" in st.session_state:
        result = st.session_state["forecast_result"].copy()
        meta = st.session_state["forecast_meta"]
        st.success(f"Forecast generated for origin {meta['origin']} using {meta['source']}.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Grid cells", f"{len(result):,}")
        c2.metric("Historical events", f"{meta['events']:,}")
        c3.metric("Highest cell probability", f"{result.probability.max():.1%}")
        c4.metric("Cells above selected threshold", f"{int(result.threshold_flag.sum())}")
        st.caption(
            f"Historical observation window: {meta['history_start']} to {meta['history_end']} (UTC) · "
            f"Forecast origin: {meta['origin']} (UTC) · Forecast horizon: 30 days."
        )
        st.info(
            f"**Threshold interpretation:** Cells with an estimated probability of **{THRESHOLD:.2%} or higher** "
            "are flagged for review. This is a validation-selected classification threshold, not an official "
            "earthquake-warning level or a guarantee that an event will occur."
        )
        st.markdown("### Interactive probability map")
        st.caption("Each cell is coloured by its estimated probability of at least one M4+ earthquake in the next 30 days. Hover over a cell for its values.")
        events = st.session_state.get("forecast_events") if show_events else None
        st.plotly_chart(
            probability_map(result, relative_scale=scale_mode.startswith("Relative"), events=events),
            config={"scrollZoom": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
            **FULL_WIDTH,
        )
        st.caption(
            "Scroll to zoom, drag to pan, double-click to reset. Bold black outlines mark cells at or above "
            "the 0.247 classification threshold. India's outline follows the Survey of India boundary; "
            "neighbouring borders are from Natural Earth. Cells are a 2° research grid, not administrative areas."
        )
        st.markdown("### Highest estimated probabilities")
        display = result.sort_values("probability", ascending=False)[[
            "grid_lat", "grid_lon", "latitude_center", "longitude_center",
            "events_previous_365d", "max_magnitude_previous_365d", "probability", "threshold_flag"
        ]].head(15).copy()
        display["probability"] = display["probability"].map(lambda x: f"{x:.2%}")
        display = display.rename(columns={
            "grid_lat": "Cell south edge", "grid_lon": "Cell west edge",
            "latitude_center": "Centre latitude", "longitude_center": "Centre longitude",
            "events_previous_365d": "Events (365d)", "max_magnitude_previous_365d": "Maximum magnitude",
            "probability": "Estimated probability", "threshold_flag": "Above 0.247 threshold"
        })
        st.dataframe(display, hide_index=True, **FULL_WIDTH)
        st.download_button(
            "Download all 289 forecast probabilities (CSV)",
            result.to_csv(index=False).encode("utf-8"),
            file_name=f"earthquake_forecast_{meta['origin']}.csv",
            mime="text/csv"
        )
        with st.expander("Feature values used by the model"):
            st.dataframe(result[["grid_lat", "grid_lon"] + FEATURES], hide_index=True, **FULL_WIDTH)
    else:
        st.info("Choose a data source and forecast origin in the sidebar, then select **Generate forecast**.")
        st.markdown("#### What this application estimates")
        a, b, c = st.columns(3)
        a.metric("Study grid", "289 cells")
        b.metric("Historical window", "365 days")
        c.metric("Forecast horizon", "30 days")
        st.markdown(
            "**Target:** whether at least one earthquake of magnitude 4.0 or higher occurs in a grid cell "
            "during the next 30 days.\n\n"
            "**Study region:** 5°–38° N and 67°–100° E. This is an India-centred rectangle, not India's "
            "political boundary."
        )

with performance_tab:
    st.markdown("### Model performance")
    st.caption(
        "Held-out chronological test period: 1 September 2021 – 1 October 2026. "
        "These are retrospective research results, not guarantees of future performance."
    )
    performance = pd.DataFrame([
        {"Model": "Historical prevalence baseline", "Accuracy": 0.917178, "Precision": 0.000000, "Recall": 0.000000, "F1-score": 0.000000, "PR-AUC": 0.082822, "ROC-AUC": 0.500000, "Brier score": 0.076027},
        {"Model": "Logistic Regression", "Accuracy": 0.929735, "Precision": 0.826087, "Recall": 0.192049, "F1-score": 0.311646, "PR-AUC": 0.505595, "ROC-AUC": 0.873606, "Brier score": 0.056226},
        {"Model": "Random Forest", "Accuracy": 0.932191, "Precision": 0.822542, "Recall": 0.231132, "F1-score": 0.360863, "PR-AUC": 0.532174, "ROC-AUC": 0.888812, "Brier score": 0.053971},
    ])

    st.markdown("#### Classification metrics")
    st.caption("Default classification threshold: 0.50. Higher values indicate better performance.")
    metric_fig = go.Figure()
    for metric in ["Accuracy", "Precision", "Recall", "F1-score"]:
        metric_fig.add_trace(go.Bar(
            name=metric, x=performance["Model"], y=performance[metric],
            hovertemplate="%{x}<br>" + metric + ": %{y:.3f}<extra></extra>"
        ))
    metric_fig.update_layout(
        barmode="group", yaxis=dict(title="Score", range=[0, 1], tickformat=".0%"),
        xaxis_title="", legend_title="Metric", height=430,
        margin=dict(l=20, r=20, t=35, b=20)
    )
    st.plotly_chart(metric_fig, **FULL_WIDTH)

    st.markdown("#### Model discrimination")
    st.caption("Area under the precision–recall and receiver operating characteristic curves. Higher is better.")
    auc_fig = go.Figure()
    for metric in ["PR-AUC", "ROC-AUC"]:
        auc_fig.add_trace(go.Bar(
            name=metric, x=performance["Model"], y=performance[metric],
            hovertemplate="%{x}<br>" + metric + ": %{y:.3f}<extra></extra>"
        ))
    auc_fig.update_layout(
        barmode="group", yaxis=dict(title="Area under curve", range=[0, 1], tickformat=".0%"),
        xaxis_title="", legend_title="Metric", height=390,
        margin=dict(l=20, r=20, t=35, b=20)
    )
    st.plotly_chart(auc_fig, **FULL_WIDTH)

    st.markdown("#### Probability error")
    st.caption("Brier score measures the mean squared error of predicted probabilities. Lower is better.")
    brier_fig = go.Figure(go.Bar(
        x=performance["Model"], y=performance["Brier score"], name="Brier score",
        hovertemplate="%{x}<br>Brier score: %{y:.4f}<extra></extra>"
    ))
    brier_fig.update_layout(
        yaxis=dict(title="Brier score (lower is better)", range=[0, 0.09]),
        xaxis_title="", showlegend=False, height=340,
        margin=dict(l=20, r=20, t=35, b=20)
    )
    st.plotly_chart(brier_fig, **FULL_WIDTH)

    st.markdown("#### Exact test-set metrics")
    st.dataframe(
        performance.style.format({c: "{:.3f}" for c in performance.columns if c != "Model"}),
        hide_index=True, **FULL_WIDTH
    )

    st.markdown("#### Which features influence the Random Forest?")
    st.caption(
        "Mean absolute SHAP values calculated from a sample of 600 held-out test rows. "
        "Larger values indicate a greater average contribution to the model output; they do not establish causation."
    )
    shap_importance = pd.DataFrame([
        {"Feature": "Events in previous 365 days", "Mean |SHAP value|": 0.027516},
        {"Feature": "Mean depth in previous 365 days", "Mean |SHAP value|": 0.014158},
        {"Feature": "Maximum magnitude in previous 365 days", "Mean |SHAP value|": 0.013887},
        {"Feature": "Latitude of grid-cell centre", "Mean |SHAP value|": 0.010515},
        {"Feature": "Days since last event", "Mean |SHAP value|": 0.009559},
    ]).sort_values("Mean |SHAP value|", ascending=True)
    shap_fig = go.Figure(go.Bar(
        x=shap_importance["Mean |SHAP value|"],
        y=shap_importance["Feature"],
        orientation="h",
        hovertemplate="%{y}<br>Mean |SHAP value|: %{x:.5f}<extra></extra>"
    ))
    shap_fig.update_layout(
        xaxis_title="Mean absolute SHAP value",
        yaxis_title="",
        height=390,
        margin=dict(l=20, r=20, t=25, b=20)
    )
    st.plotly_chart(shap_fig, **FULL_WIDTH)
    st.info(
        "SHAP values describe how the fitted model uses features when producing predictions. "
        "They are model explanations, not evidence that a feature physically causes earthquakes."
    )

    st.markdown("#### Random Forest at the validation-selected threshold")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Classification threshold", f"{THRESHOLD:.2%}")
    p2.metric("Test precision", "52.9%")
    p3.metric("Test recall", "43.1%")
    p4.metric("Test F1-score", "0.475")
    st.info(
        "The charts and comparison table use the default 0.50 classification threshold. The Random Forest "
        "figures above use a separate threshold selected on validation data to maximise F1-score. "
        "PR-AUC and ROC-AUC assess ranking across thresholds; the Brier score measures probability error. "
        "Accuracy alone can be misleading because positive grid-cell outcomes are relatively uncommon."
    )

with about_tab:
    st.markdown("### About Seismic Watch")
    st.write(
        "Seismic Watch is a research prototype exploring whether historical seismicity and geographical "
        "features can estimate the probability of at least one M4.0+ earthquake in a grid cell over the next 30 days."
    )

    d1, d2, d3 = st.columns(3)
    d1.metric("Study grid", "289 cells")
    d2.metric("Observation window", "365 days")
    d3.metric("Forecast horizon", "30 days")

    st.markdown(
        "**Study region:** 5°–38° N, 67°–100° E (an India-centred rectangle, not the country's exact political boundary).  "
        "**Primary data source:** USGS earthquake catalogue."
    )
    st.markdown(
        "[View the complete research methodology, objectives, results and project documentation on GitHub](https://github.com/Anshol13/Earthquake_Forecasting_Project)"
    )

    with st.expander("Methodology and technical details"):
        st.markdown(
            "1. Clean and prepare historical USGS earthquake records.\n"
            "2. Divide the study region into 289 nominal 2° × 2° grid cells.\n"
            "3. Calculate ten geographical and historical seismicity features using the preceding 365 days.\n"
            "4. Define the outcome as at least one M4.0+ event in the following 30 days.\n"
            "5. Train and evaluate Logistic Regression and Random Forest using chronological data splits.\n"
            "6. Use the saved Random Forest pipeline to generate the application forecasts."
        )
        st.markdown(
            "**Model inputs:** cell-centre latitude and longitude; event counts over 30, 90 and 365 days; "
            "mean and maximum magnitude; mean depth; days since the last event; and forecast-origin month."
        )
        st.markdown(
            "**Technology:** Python, Pandas, NumPy, Scikit-learn, Joblib, Streamlit and Plotly.  "
            "**Live data:** [USGS Earthquake API](https://earthquake.usgs.gov/fdsnws/event/1/)."
        )

    st.warning(
        "Research prototype only. Probabilities are model estimates, not deterministic earthquake predictions, "
        "official warnings or an operational early-warning service. The model was evaluated retrospectively; "
        "prospective validation, calibration checks and monitoring for model drift are required before operational use."
    )

st.divider()
st.caption("Seismic Watch · Academic research prototype · USGS earthquake catalogue")
