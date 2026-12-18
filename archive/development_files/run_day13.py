from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
ISC_EVENTS = DATA / 'isc_clean_events.csv'
ISC_MAGS = DATA / 'isc_magnitude_measurements.csv'
USGS = DATA / 'earthquake_data_clean.csv'
OUT = ROOT / 'outputs' / 'day13_isc_usgs_comparison'
OUT.mkdir(parents=True, exist_ok=True)

R_KM = 6371.0088
TIME_WINDOW_SECONDS = 120
DISTANCE_WINDOW_KM = 50


def haversine_km(lat1, lon1, lat2, lon2):
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def main():
    for p in [ISC_EVENTS, ISC_MAGS, USGS]:
        if not p.exists():
            raise FileNotFoundError(f'Missing input file: {p}\nPlace the three CSV files in the data folder described in DAY13_README.md.')

    isc = pd.read_csv(ISC_EVENTS)
    mags = pd.read_csv(ISC_MAGS)
    usgs = pd.read_csv(USGS)

    required_isc = {'event_id', 'date', 'time', 'latitude', 'longitude', 'depth_km'}
    required_usgs = {'event_id', 'event_time', 'latitude', 'longitude', 'depth_km', 'magnitude', 'magnitude_type'}
    if not required_isc.issubset(isc.columns):
        raise ValueError(f'ISC event file is missing columns: {sorted(required_isc - set(isc.columns))}')
    if not required_usgs.issubset(usgs.columns):
        raise ValueError(f'USGS file is missing columns: {sorted(required_usgs - set(usgs.columns))}')

    isc['event_time_utc'] = pd.to_datetime(isc['date'].astype(str) + ' ' + isc['time'].astype(str), format='mixed', errors='coerce', utc=True)
    usgs['event_time_utc'] = pd.to_datetime(usgs['event_time'], format='mixed', errors='coerce', utc=True)
    isc = isc.dropna(subset=['event_time_utc', 'latitude', 'longitude']).copy()
    usgs = usgs.dropna(subset=['event_time_utc', 'latitude', 'longitude']).copy()

    isc_start, isc_end = isc['event_time_utc'].min(), isc['event_time_utc'].max()
    usgs_overlap = usgs[(usgs['event_time_utc'] >= isc_start) & (usgs['event_time_utc'] <= isc_end)].copy()
    usgs_overlap = usgs_overlap.reset_index(drop=True)
    isc_sorted = isc.sort_values('event_time_utc').reset_index(drop=True)
    isc_ns = isc_sorted['event_time_utc'].astype('int64').to_numpy()

    # Find possible pairs in a time window, then retain those also within the distance window.
    candidates = []
    for ui, urow in usgs_overlap.iterrows():
        t = urow['event_time_utc'].value
        lo = np.searchsorted(isc_ns, t - TIME_WINDOW_SECONDS * 1_000_000_000, side='left')
        hi = np.searchsorted(isc_ns, t + TIME_WINDOW_SECONDS * 1_000_000_000, side='right')
        if lo == hi:
            continue
        subset = isc_sorted.iloc[lo:hi]
        distances = haversine_km(
            urow['latitude'], urow['longitude'],
            subset['latitude'].to_numpy(), subset['longitude'].to_numpy()
        )
        time_diffs = np.abs((subset['event_time_utc'] - urow['event_time_utc']).dt.total_seconds().to_numpy())
        keep = np.where(distances <= DISTANCE_WINDOW_KM)[0]
        for pos in keep:
            ir = subset.iloc[int(pos)]
            candidates.append({
                'time_difference_seconds': float(time_diffs[pos]),
                'distance_km': float(distances[pos]),
                'usgs_row': int(ui),
                'isc_row': int(ir.name),
            })

    candidate_df = pd.DataFrame(candidates)
    if len(candidate_df):
        candidate_df = candidate_df.sort_values(['time_difference_seconds', 'distance_km']).reset_index(drop=True)
        used_u, used_i, chosen = set(), set(), []
        for row in candidate_df.itertuples(index=False):
            if row.usgs_row not in used_u and row.isc_row not in used_i:
                used_u.add(row.usgs_row)
                used_i.add(row.isc_row)
                chosen.append(row)
        match_df = pd.DataFrame([{
            'usgs_row': x.usgs_row,
            'isc_row': x.isc_row,
            'time_difference_seconds': x.time_difference_seconds,
            'distance_km': x.distance_km,
        } for x in chosen])
    else:
        match_df = pd.DataFrame(columns=['usgs_row', 'isc_row', 'time_difference_seconds', 'distance_km'])

    ucols = ['event_id', 'event_time_utc', 'latitude', 'longitude', 'depth_km', 'magnitude', 'magnitude_type']
    icols = ['event_id', 'event_time_utc', 'latitude', 'longitude', 'depth_km', 'origin_agency']
    matched = match_df.merge(usgs_overlap[ucols].reset_index().rename(columns={'index': 'usgs_row'}), on='usgs_row')
    matched = matched.merge(isc_sorted[icols].reset_index().rename(columns={'index': 'isc_row'}), on='isc_row', suffixes=('_usgs', '_isc'))
    matched.to_csv(OUT / 'day13_candidate_matches.csv', index=False)

    matched_u = set(match_df['usgs_row'].astype(int)) if len(match_df) else set()
    matched_i = set(match_df['isc_row'].astype(int)) if len(match_df) else set()
    usgs_unmatched = usgs_overlap.loc[~usgs_overlap.index.isin(matched_u)].copy()
    isc_unmatched = isc_sorted.loc[~isc_sorted.index.isin(matched_i)].copy()
    usgs_unmatched.to_csv(OUT / 'day13_usgs_unmatched.csv', index=False)
    isc_unmatched.to_csv(OUT / 'day13_isc_unmatched.csv', index=False)

    # Threshold sensitivity: counts among the chosen one-to-one candidate matches.
    sensitivity = []
    for sec in [5, 10, 30, 60, 120]:
        for km in [10, 25, 50]:
            n = int(((match_df['time_difference_seconds'] <= sec) & (match_df['distance_km'] <= km)).sum()) if len(match_df) else 0
            sensitivity.append({'max_time_difference_seconds': sec, 'max_distance_km': km, 'candidate_matches': n})
    pd.DataFrame(sensitivity).to_csv(OUT / 'day13_matching_threshold_sensitivity.csv', index=False)

    # Attach all ISC magnitude readings to matched ISC events without selecting one as the official value.
    if len(matched):
        matched_mag = matched[['event_id_isc', 'event_id_usgs', 'magnitude', 'magnitude_type']].merge(
            mags, left_on='event_id_isc', right_on='event_id', how='left'
        )
        matched_mag.to_csv(OUT / 'day13_matched_magnitude_readings.csv', index=False)

    summary = {
        'isc_event_records': int(len(isc)),
        'isc_start_utc': str(isc_start),
        'isc_end_utc': str(isc_end),
        'usgs_total_records': int(len(usgs)),
        'usgs_records_in_shared_time_period': int(len(usgs_overlap)),
        'matching_rule': {
            'maximum_time_difference_seconds': TIME_WINDOW_SECONDS,
            'maximum_location_distance_km': DISTANCE_WINDOW_KM,
            'one_to_one': True,
            'selection_order': 'smallest time difference first, then smallest distance',
        },
        'candidate_pairs_before_one_to_one_selection': int(len(candidate_df)),
        'one_to_one_candidate_matches': int(len(match_df)),
        'unmatched_usgs_records_in_shared_period': int(len(usgs_unmatched)),
        'unmatched_isc_records_in_shared_period': int(len(isc_unmatched)),
        'matched_time_difference_seconds_median': float(match_df['time_difference_seconds'].median()) if len(match_df) else None,
        'matched_distance_km_median': float(match_df['distance_km'].median()) if len(match_df) else None,
        'note': 'These are candidate matches based on time and location, not confirmed identical events. Magnitude values are retained separately and are not treated as interchangeable.',
    }
    with open(OUT / 'day13_comparison_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    print('\nDAY 13 COMPARISON FINISHED')
    print(json.dumps(summary, indent=2))
    print(f'\nOutput folder: {OUT}')

if __name__ == '__main__':
    main()
