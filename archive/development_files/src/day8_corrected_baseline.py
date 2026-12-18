"""Day 8: correct the historical comparison and inspect sparse map areas.

This repeats the Day 7 four-area test, but fixes an important issue:
the simple comparison method now counts only M4+ earthquakes in the previous
year, matching the M4+ event we are trying to forecast.

It also reports how many positive test examples each area contains. Areas
with very few positive examples must be treated cautiously.
"""
from __future__ import annotations
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss,
    f1_score, log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from config import PROJECT_ROOT, STUDY_REGION

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:
    raise ImportError(
        "LightGBM is missing. Activate .venv and run: "
        "python -m pip install lightgbm"
    ) from exc

GRID = 2.0
HORIZON = 30
HISTORY = 365
MAGNITUDE_CUTOFF = 4.0
FEATURES = [
    "latitude_center", "longitude_center",
    "events_previous_30d", "events_previous_90d", "events_previous_365d",
    "m4_events_previous_365d",
    "mean_magnitude_previous_365d", "max_magnitude_previous_365d",
    "mean_depth_previous_365d", "days_since_last_event", "origin_month",
]

def find_catalogue():
    for p in [
        PROJECT_ROOT / "data" / "processed" / "earthquake_data_clean.csv",
        PROJECT_ROOT / "data" / "raw" / "usgs_india_region_raw.csv",
    ]:
        if p.exists():
            return p
    raise FileNotFoundError("Could not find the Day 1 cleaned or raw earthquake CSV.")

def build_dataset(events):
    r = STUDY_REGION
    min_lat, max_lat = r["min_latitude"], r["max_latitude"]
    min_lon, max_lon = r["min_longitude"], r["max_longitude"]
    d = events[
        events.latitude.between(min_lat, max_lat)
        & events.longitude.between(min_lon, max_lon)
    ].copy()
    d["cell_lat"] = min_lat + np.floor((d.latitude-min_lat)/GRID)*GRID
    d["cell_lon"] = min_lon + np.floor((d.longitude-min_lon)/GRID)*GRID
    d = d[(d.cell_lat < max_lat) & (d.cell_lon < max_lon)].copy()
    d["time_ns"] = d.event_time.astype("int64")
    grouped = {
        (float(k[0]), float(k[1])): g.sort_values("time_ns")
        for k, g in d.groupby(["cell_lat", "cell_lon"])
    }
    cells = [(float(a), float(b))
             for a in np.arange(min_lat, max_lat, GRID)
             for b in np.arange(min_lon, max_lon, GRID)]
    first = d.event_time.min() + pd.Timedelta(days=HISTORY)
    first = first.tz_convert("UTC").tz_localize(None).to_period("M").to_timestamp().tz_localize("UTC")
    last = d.event_time.max().floor("D") - pd.Timedelta(days=HORIZON)
    origins = pd.date_range(first, last, freq="MS", tz="UTC")
    if len(origins) < 36:
        raise ValueError(f"Only {len(origins)} monthly dates available; at least 36 required.")
    day_ns = 86_400_000_000_000
    rows = []
    mid_lat = (min_lat + max_lat)/2
    mid_lon = (min_lon + max_lon)/2
    for lat, lon in cells:
        g = grouped.get((lat, lon))
        if g is None:
            times = np.array([], dtype=np.int64)
            mags = np.array([], dtype=float)
            depths = np.array([], dtype=float)
        else:
            times = g.time_ns.to_numpy(dtype=np.int64)
            mags = g.magnitude.to_numpy(dtype=float)
            depths = g.depth_km.to_numpy(dtype=float)
        m4_times = times[mags >= MAGNITUDE_CUTOFF]
        block = ("N" if lat+GRID/2 >= mid_lat else "S") + "_" + ("E" if lon+GRID/2 >= mid_lon else "W")
        for origin in origins:
            t = origin.value
            p30 = np.searchsorted(times, t-30*day_ns, side="left")
            p90 = np.searchsorted(times, t-90*day_ns, side="left")
            p365 = np.searchsorted(times, t-HISTORY*day_ns, side="left")
            end = np.searchsorted(times, t, side="left")
            hist_mag = mags[p365:end]
            hist_depth = depths[p365:end]
            valid_depth = hist_depth[np.isfinite(hist_depth)]
            m4_left = np.searchsorted(m4_times, t-HISTORY*day_ns, side="left")
            m4_right = np.searchsorted(m4_times, t, side="left")
            last_days = (t-times[end-1])/day_ns if end > p365 else HISTORY+1
            y0 = np.searchsorted(m4_times, t, side="left")
            y1 = np.searchsorted(m4_times, t+HORIZON*day_ns, side="left")
            rows.append({
                "forecast_origin": origin, "cell_lat": lat, "cell_lon": lon,
                "latitude_center": lat+GRID/2, "longitude_center": lon+GRID/2,
                "events_previous_30d": int(end-p30),
                "events_previous_90d": int(end-p90),
                "events_previous_365d": int(end-p365),
                "m4_events_previous_365d": int(m4_right-m4_left),
                "mean_magnitude_previous_365d": float(np.nanmean(hist_mag)) if len(hist_mag) else 0.0,
                "max_magnitude_previous_365d": float(np.nanmax(hist_mag)) if len(hist_mag) else 0.0,
                "mean_depth_previous_365d": float(np.nanmean(valid_depth)) if len(valid_depth) else 0.0,
                "days_since_last_event": float(last_days),
                "origin_month": int(origin.month),
                "target": int(y1 > y0),
                "geo_block": block,
            })
    return pd.DataFrame(rows).sort_values(
        ["forecast_origin", "cell_lat", "cell_lon"]
    ).reset_index(drop=True)

def choose_threshold(y, p):
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y, p)
    if not len(thresholds):
        return 0.5
    f = 2*precision[:-1]*recall[:-1]/(precision[:-1]+recall[:-1]+1e-12)
    return float(thresholds[int(np.nanargmax(f))])

def metrics(y, p, threshold):
    p = np.clip(np.asarray(p), 1e-7, 1-1e-7)
    pred = (p >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0,1])),
    }

def model_for(name):
    if name == "Random Forest":
        est = RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=5,
            max_features="sqrt", n_jobs=-1, random_state=42
        )
    else:
        est = LGBMClassifier(
            n_estimators=250, num_leaves=15, learning_rate=0.03,
            min_child_samples=60, objective="binary", verbosity=-1,
            n_jobs=-1, random_state=42
        )
    return Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value=0)),
                     ("model", est)])

def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    source = find_catalogue()
    ev = pd.read_csv(source, parse_dates=["event_time"])
    ev["event_time"] = pd.to_datetime(ev.event_time, utc=True, errors="coerce")
    for c in ["latitude", "longitude", "magnitude", "depth_km"]:
        ev[c] = pd.to_numeric(ev[c], errors="coerce")
    ev = ev.dropna(subset=["event_time", "latitude", "longitude", "magnitude"]).sort_values("event_time")
    print("Building corrected 2-degree / 30-day dataset...")
    data = build_dataset(ev)
    dates = np.array(sorted(data.forecast_origin.unique()))
    val_start = pd.Timestamp(dates[int(len(dates)*0.70)])
    test_start = pd.Timestamp(dates[int(len(dates)*0.80)])
    train_end = val_start-pd.Timedelta(days=HORIZON)
    val_end = test_start-pd.Timedelta(days=HORIZON)

    out = PROJECT_ROOT/"outputs"/"evaluation"
    out.mkdir(parents=True, exist_ok=True)
    results, area_rows, preds = [], [], []
    for held in sorted(data.geo_block.unique()):
        other = data.geo_block != held
        held_mask = data.geo_block == held
        train = data[other & (data.forecast_origin <= train_end)].copy()
        val = data[other & (data.forecast_origin >= val_start) & (data.forecast_origin <= val_end)].copy()
        test = data[held_mask & (data.forecast_origin >= test_start)].copy()
        if train.empty or val.empty or test.empty or train.target.nunique()<2 or val.target.nunique()<2 or test.target.nunique()<2:
            print(f"Skipping {held}: insufficient data or only one class in a split.")
            continue
        ytr, yv, yt = train.target.astype(int), val.target.astype(int), test.target.astype(int)
        area_rows.append({
            "held_out_area": held, "train_rows": len(train), "validation_rows": len(val),
            "test_rows": len(test), "test_positive_count": int(yt.sum()),
            "test_negative_count": int((1-yt).sum()), "test_positive_rate": float(yt.mean()),
            "test_start": test_start.isoformat(),
        })

        for name in ["Random Forest", "LightGBM"]:
            print(f"{held}: training {name}")
            m = model_for(name)
            m.fit(train[FEATURES], ytr)
            threshold = choose_threshold(yv, m.predict_proba(val[FEATURES])[:,1])
            allowed = data[other & (data.forecast_origin+pd.Timedelta(days=HORIZON) <= test_start)]
            final = model_for(name)
            final.fit(allowed[FEATURES], allowed.target.astype(int))
            p = final.predict_proba(test[FEATURES])[:,1]
            results.append({"held_out_area": held, "model": name, "test_rows":len(test),
                            "test_positive_count":int(yt.sum()), "test_positive_rate":float(yt.mean()),
                            **metrics(yt,p,threshold)})
            for (_, row), prob in zip(test.iterrows(), p):
                preds.append({"held_out_area":held,"forecast_origin":row.forecast_origin,
                              "cell_lat":row.cell_lat,"cell_lon":row.cell_lon,
                              "actual_event":int(row.target),"predicted_probability":float(prob),"model":name})

        # Correct comparison: previous-year M4+ count, matching the target magnitude.
        # Convert the past-year count into a simple 30-day chance using a Poisson assumption.
        p_val = 1-np.exp(-val.m4_events_previous_365d.to_numpy(dtype=float)*(HORIZON/365))
        p_test = 1-np.exp(-test.m4_events_previous_365d.to_numpy(dtype=float)*(HORIZON/365))
        base_threshold = choose_threshold(yv,p_val)
        results.append({"held_out_area":held,"model":"Matched M4+ historical-rate baseline",
                        "test_rows":len(test),"test_positive_count":int(yt.sum()),
                        "test_positive_rate":float(yt.mean()),**metrics(yt,p_test,base_threshold)})
        for (_, row), prob in zip(test.iterrows(),p_test):
            preds.append({"held_out_area":held,"forecast_origin":row.forecast_origin,
                          "cell_lat":row.cell_lat,"cell_lon":row.cell_lon,
                          "actual_event":int(row.target),"predicted_probability":float(prob),
                          "model":"Matched M4+ historical-rate baseline"})

    if not results:
        raise RuntimeError("No area could be evaluated. Check the dataset and event counts.")
    result_df=pd.DataFrame(results)
    result_df.to_csv(out/"day8_corrected_baseline_results.csv",index=False)
    pd.DataFrame(area_rows).to_csv(out/"day8_area_event_counts.csv",index=False)
    pd.DataFrame(preds).to_csv(out/"day8_predictions.csv",index=False)
    report={
        "experiment":"Day 8 corrected historical comparison",
        "correction":"The comparison now counts only M4+ earthquakes in the previous 365 days, matching the M4+ target.",
        "grid_degrees":GRID,"forecast_horizon_days":HORIZON,
        "target":"At least one M4+ event in the next 30 days in a grid cell",
        "features":FEATURES,"test_start":test_start.isoformat(),
        "areas":area_rows,"results":results,
        "notes":[
            "Historical-rate baseline uses a simple Poisson-style conversion from past-year M4+ counts to a 30-day chance.",
            "This baseline is still simplified and is not a full earthquake physics model.",
            "Areas with very few positive test examples have unstable performance scores.",
            "High accuracy in a very low-event area can be misleading; inspect recall, F1 and PR-AUC.",
            "Study area remains a broad rectangle, not India's exact national boundary.",
            "This is retrospective academic work, not an operational warning system."
        ]
    }
    (out/"day8_corrected_baseline_metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("\nDAY 8 COMPLETE")
    print(result_df[["held_out_area","model","test_positive_count","pr_auc","f1","brier_score"]].round(4).to_string(index=False))
    print(f"\nSaved results to {out}")

if __name__=="__main__":
    main()
