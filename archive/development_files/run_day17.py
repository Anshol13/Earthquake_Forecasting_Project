from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT

def find_file(name):
    candidates = [
        PROJECT / 'outputs' / 'day13_isc_usgs_comparison' / name,
        PROJECT / 'outputs' / 'day14_magnitude_review' / name,
        PROJECT / 'outputs' / 'day16_match_validation' / name,
        PROJECT / name,
        PROJECT / 'data' / name,
    ]
    for p in candidates:
        if p.exists(): return p
    # Search within project, but avoid virtual environment and this package's own outputs.
    for p in PROJECT.rglob(name):
        if '.venv' not in p.parts and 'day17_magnitude' not in p.parts:
            return p
    raise FileNotFoundError(f'Could not find {name}. Checked common project locations and subfolders.')

def safe_stats(df, group_cols):
    rows=[]
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple): keys=(keys,)
        diff=g['magnitude_difference_isc_minus_usgs'].dropna()
        row={c:v for c,v in zip(group_cols,keys)}
        row.update({
            'comparison_rows': int(len(diff)),
            'median_difference_isc_minus_usgs': float(diff.median()) if len(diff) else None,
            'mean_difference_isc_minus_usgs': float(diff.mean()) if len(diff) else None,
            'median_absolute_difference': float(diff.abs().median()) if len(diff) else None,
            'mean_absolute_difference': float(diff.abs().mean()) if len(diff) else None,
            'within_0_1_magnitude_pct': float((diff.abs() <= 0.1).mean()*100) if len(diff) else None,
            'within_0_2_magnitude_pct': float((diff.abs() <= 0.2).mean()*100) if len(diff) else None,
        })
        rows.append(row)
    return pd.DataFrame(rows)

def main():
    matches_path=find_file('day13_candidate_matches.csv')
    mags_path=find_file('day14_same_type_magnitude_comparison.csv')
    matches=pd.read_csv(matches_path)
    mags=pd.read_csv(mags_path)
    required_m=['usgs_row','isc_row','time_difference_seconds','distance_km']
    required_g=['usgs_row','isc_row','magnitude','magnitude_difference_isc_minus_usgs','magnitude_type_normalized','event_time_utc_usgs']
    for c in required_m:
        if c not in matches: raise ValueError(f'Day 13 file is missing column: {c}')
    for c in required_g:
        if c not in mags: raise ValueError(f'Day 14 file is missing column: {c}')
    matches['usgs_row']=pd.to_numeric(matches.usgs_row,errors='coerce')
    matches['isc_row']=pd.to_numeric(matches.isc_row,errors='coerce')
    mags['usgs_row']=pd.to_numeric(mags.usgs_row,errors='coerce')
    mags['isc_row']=pd.to_numeric(mags.isc_row,errors='coerce')
    out=PROJECT/'outputs'/'day17_magnitude_review'; out.mkdir(parents=True,exist_ok=True)
    groups={
      'strict_10s_10km':(10,10),
      'moderate_30s_25km':(30,25),
      'broad_120s_50km':(120,50),
    }
    summary={'purpose':'Compare same-label ISC and USGS magnitude measurements across matching thresholds and magnitude ranges.',
             'input_candidate_pairs':int(len(matches)), 'input_same_type_magnitude_rows':int(len(mags)),
             'magnitude_difference_definition':'ISC magnitude minus USGS magnitude',
             'magnitude_bins':'<3.0, 3.0-3.9, 4.0-4.9, 5.0-5.9, >=6.0; bins use the USGS magnitude.',
             'groups':{}, 'warnings':['Same magnitude labels do not guarantee identical measurement methods.',
             'These are candidate catalogue matches, not independently confirmed identical earthquakes.',
             'Matched same-type rows are dominated by MB; other magnitude types have very small sample sizes.']}
    all_bin=[]; all_type=[]; all_year=[]
    for name,(tlim,dlim) in groups.items():
        selected=matches[(matches.time_difference_seconds<=tlim)&(matches.distance_km<=dlim)].copy()
        selected=selected[['usgs_row','isc_row','time_difference_seconds','distance_km']].drop_duplicates(['usgs_row','isc_row'])
        joined=selected.merge(mags,on=['usgs_row','isc_row'],how='inner',suffixes=('','_mag'))
        if joined.empty:
            summary['groups'][name]={'candidate_pairs':int(len(selected)),'same_type_rows':0}
            continue
        joined['magnitude']=pd.to_numeric(joined.magnitude,errors='coerce')
        joined['magnitude_difference_isc_minus_usgs']=pd.to_numeric(joined.magnitude_difference_isc_minus_usgs,errors='coerce')
        bins=[-np.inf,3.0,4.0,5.0,6.0,np.inf]
        labels=['<3.0','3.0-3.9','4.0-4.9','5.0-5.9','>=6.0']
        joined['usgs_magnitude_band']=pd.cut(joined.magnitude,bins=bins,labels=labels,right=False)
        b=safe_stats(joined,['usgs_magnitude_band']); b.insert(0,'matching_group',name); all_bin.append(b)
        typ=safe_stats(joined,['magnitude_type_normalized']); typ.insert(0,'matching_group',name); all_type.append(typ)
        dt=pd.to_datetime(joined.event_time_utc_usgs,errors='coerce',utc=True)
        joined['year']=dt.dt.year
        y=safe_stats(joined,['year']); y.insert(0,'matching_group',name); all_year.append(y)
        d=joined.magnitude_difference_isc_minus_usgs.dropna()
        summary['groups'][name]={
          'time_limit_seconds':tlim,'distance_limit_km':dlim,
          'candidate_event_pairs':int(len(selected)),
          'same_type_magnitude_comparison_rows':int(len(joined)),
          'median_difference_isc_minus_usgs':float(d.median()) if len(d) else None,
          'mean_difference_isc_minus_usgs':float(d.mean()) if len(d) else None,
          'median_absolute_difference':float(d.abs().median()) if len(d) else None,
          'mean_absolute_difference':float(d.abs().mean()) if len(d) else None,
          'within_0_1_magnitude_pct':float((d.abs()<=.1).mean()*100) if len(d) else None,
          'within_0_2_magnitude_pct':float((d.abs()<=.2).mean()*100) if len(d) else None,
          'magnitude_type_counts':{str(k):int(v) for k,v in joined.magnitude_type_normalized.value_counts().items()},
        }
    for frame,name in [(all_bin,'day17_magnitude_band_summary.csv'),(all_type,'day17_magnitude_type_summary.csv'),(all_year,'day17_yearly_magnitude_summary.csv')]:
        pd.concat(frame,ignore_index=True).to_csv(out/name,index=False) if frame else pd.DataFrame().to_csv(out/name,index=False)
    pd.DataFrame([{'matching_group':k,**v} for k,v in summary['groups'].items()]).to_csv(out/'day17_threshold_overview.csv',index=False)
    with open(out/'day17_magnitude_review_summary.json','w',encoding='utf-8') as f: json.dump(summary,f,indent=2)
    print('DAY 17 COMPLETE')
    print(f'Candidate pairs loaded: {len(matches):,}')
    for k,v in summary['groups'].items(): print(f"{k}: {v.get('candidate_event_pairs',0):,} candidate pairs; {v.get('same_type_magnitude_comparison_rows',0):,} same-type magnitude comparisons")
    print(f'Outputs saved to: {out}')

if __name__=='__main__': main()
