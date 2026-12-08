"""
Created on December 7th 2026

Reads Triton-style manual (analyst) logs (.xls / .xlsx with Detections, AdhocDetections and Effort
sheets) and works out which time bins can give blank (hard negative) spectrograms.

A log can certify empty time only if every call type in the model (config.yaml categories) is listed
in its Effort sheet. If one is missing (e.g. Bp 20Hz not on effort), no blanks come from that log.

A bin (usually 1 hour, from the Effort sheet's BinSize_m) is then certified empty when:
- no call type of the model, and no other call of the same species, is logged in it,
- no ad hoc (possible / uncertain) detection of any kind is logged in it,
- it is not within buffer_bins of such a bin,
- and it is inside the effort period. By default that is every hour of the deployment's recordings
  (the MetaData sheet is not used); effort_start / effort_end on a log entry narrow it.
Long stretches without calls are fine (seasonal calls).

Used by make_new_examples.py. Run this file directly to print a summary of each log in
new_examples: blank_logs.
"""

import os
import re
import math
import yaml
import pandas as pd
from datetime import datetime, timedelta

EXCEL_EPOCH = datetime(1899, 12, 30)


def normalize_call_name(species_code, call):
    '''"Bm" + "A N Atlantic" -> "bm a n atlantic" (case and extra spaces ignored)'''
    return re.sub(r'\s+', ' ', f"{species_code} {call}".strip().lower())


def to_datetime(value):
    '''Log times can be datetimes, strings, or Excel serial day numbers. Returns datetime or None.'''
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        return pd.Timestamp(value).to_pydatetime()
    if isinstance(value, (int, float)):
        return EXCEL_EPOCH + timedelta(days=float(value))
    try:
        return pd.Timestamp(str(value)).to_pydatetime()
    except (ValueError, TypeError):
        return None


def floor_bin(t, bin_minutes):
    minutes = (t.hour * 60 + t.minute) // bin_minutes * bin_minutes
    return t.replace(hour=minutes // 60, minute=minutes % 60, second=0, microsecond=0)


def read_manual_log(path):
    '''Reads one log. Returns a dict with detections, adhoc, effort (call list) and metadata.'''
    sheets = pd.read_excel(path, sheet_name=None)
    for needed in ('Detections', 'Effort', 'MetaData'):
        if needed not in sheets:
            raise ValueError(f"{os.path.basename(path)} has no '{needed}' sheet (sheets: {list(sheets)})")

    def event_table(df):
        if df is None or df.empty:
            return pd.DataFrame(columns=['species', 'call', 'start', 'end'])
        out = pd.DataFrame({
            'species': df['Species Code'].astype(str).str.strip(),
            'call': df['Call'].astype(str).str.strip(),
            'start': [to_datetime(v) for v in df['Start time']],
            'end': [to_datetime(v) for v in df['End time']] if 'End time' in df else None,
        })
        return out

    det = event_table(sheets['Detections'])
    adhoc = event_table(sheets.get('AdhocDetections'))

    eff = sheets['Effort']
    eff = eff[eff['Species Code'].notna() & eff['Call'].notna()]
    effort_calls = [{'species': str(r['Species Code']).strip(), 'call': str(r['Call']).strip(),
                     'bin_minutes': r.get('BinSize_m')} for _, r in eff.iterrows()]

    meta = sheets['MetaData']
    meta_start = to_datetime(meta['Effort Start'].iloc[0]) if 'Effort Start' in meta and len(meta) else None
    meta_end = to_datetime(meta['Effort End'].iloc[0]) if 'Effort End' in meta and len(meta) else None

    return {'path': path, 'detections': det, 'adhoc': adhoc, 'effort_calls': effort_calls,
            'meta_start': meta_start, 'meta_end': meta_end}


def log_blank_rules(log_cfg, categories, call_map, buffer_bins=1, verbose=True):
    '''
    log_cfg: one entry of new_examples: blank_logs, e.g.
             {'log': 'F:/logs/HAT02A_allLF.xls', 'deployment': 'HAT02A'}
             optional: 'effort_start' / 'effort_end' to use only part of the deployment
    categories: config categories (model labels)
    call_map: {"Bm A N Atlantic": "Bm_A_North_Atlantic", ...}  log call -> model label
    Returns a dict:
      usable      False when a model call type is not on effort (no blanks from this log)
      bin_minutes bin size
      blocked     set of bin starts that are NOT empty (calls / ad hoc, plus buffer)
      start, end  effort limits (None = the whole deployment)
    '''
    path = log_cfg['log']
    name = os.path.basename(path)
    log = read_manual_log(path)
    # map entries for labels that are not in the model are ignored
    norm_map = {re.sub(r'\s+', ' ', k.strip().lower()): v for k, v in (call_map or {}).items()}
    norm_map = {k: v for k, v in norm_map.items() if v in categories}

    def say(msg):
        if verbose:
            print(msg)

    say(f"--- {name} (deployment {log_cfg.get('deployment')}) ---")
    rules = {'usable': False, 'bin_minutes': None, 'blocked': set(), 'start': None, 'end': None, 'name': name}

    # 1. every model call type must be on effort in this log
    effort_labels = {}
    for e in log['effort_calls']:
        label = norm_map.get(normalize_call_name(e['species'], e['call']))
        if label:
            effort_labels[label] = e['bin_minutes']
    missing = [c for c in categories if c not in effort_labels]
    if missing:
        say(f"  NOT USED for blanks: these model call types are not on effort in this log: {missing}")
        say(f"  (on effort: {[normalize_call_name(e['species'], e['call']) for e in log['effort_calls']]})")
        return rules

    bins = {int(b) for b in effort_labels.values() if pd.notna(b)}
    bin_minutes = max(bins) if bins else 60
    if len(bins) > 1:
        say(f"  bin sizes differ between call types ({sorted(bins)} min); using the largest, {bin_minutes} min")
    if 60 % bin_minutes != 0 and bin_minutes % 60 != 0:
        raise ValueError(f"{name}: unsupported bin size {bin_minutes} min")

    # 2. optional effort limits from config (MetaData is not used)
    start = to_datetime(log_cfg.get('effort_start'))
    end = to_datetime(log_cfg.get('effort_end'))
    if start is not None and end is not None and end <= start:
        raise ValueError(f"{name}: effort_end is before effort_start")

    # 3. bins with model calls (or other calls of the same species), and any ad hoc detection
    model_species = {k.split(' ')[0] for k in norm_map}
    step = timedelta(minutes=bin_minutes)

    def bins_of(row):
        s = row['start']
        e = row['end'] if row['end'] is not None and not pd.isna(row['end']) and row['end'] >= s else s
        b = floor_bin(s, bin_minutes)
        out = []
        while b <= e:
            out.append(b)
            b += step
        return out

    busy = set()
    det = log['detections'].dropna(subset=['start'])
    n_det = 0
    for _, r in det.iterrows():
        if norm_map.get(normalize_call_name(r['species'], r['call'])) or r['species'].lower() in model_species:
            busy.update(bins_of(r))
            n_det += 1
    adhoc = log['adhoc'].dropna(subset=['start'])
    for _, r in adhoc.iterrows():
        busy.update(bins_of(r))

    blocked = set()
    for b in busy:
        for k in range(-buffer_bins, buffer_bins + 1):
            blocked.add(b + k * step)

    limits = "whole deployment" if start is None and end is None else \
        f"{start or 'start of recordings'} -> {end or 'end of recordings'}"
    say(f"  used for blanks. Effort: {limits}, {bin_minutes}-min bins. "
        f"{n_det} model-species detections and {len(adhoc)} ad hoc entries block "
        f"{len(busy)} bins ({len(blocked)} with the {buffer_bins}-bin buffer)")
    rules.update(usable=True, bin_minutes=bin_minutes, blocked=blocked, start=start, end=end)
    return rules


if __name__ == '__main__':
    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)
    cfg = config['new_examples']
    for entry in cfg.get('blank_logs') or []:
        log_blank_rules(entry, config['categories'], cfg.get('log_call_map'),
                        buffer_bins=cfg.get('blank_buffer_bins', 1))
        print()


def parse_detection_times(values):
    '''
    Times in detection .txt files: with milliseconds (WMV / annotation files) or without
    (raw model output). Returns a numpy array of datetimes.
    '''
    import numpy as np
    out = []
    for v in values:
        s = str(v).strip()
        for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M:%S.%f", "%m/%d/%Y %H:%M:%S"):
            try:
                out.append(datetime.strptime(s, fmt))
                break
            except ValueError:
                continue
        else:
            raise ValueError(f"Can't read the time '{s}'")
    return np.array(out)
