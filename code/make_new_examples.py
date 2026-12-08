"""
Created on August 15th 2025

@author: Shane Andres

Updated by Max Niu

Contains function to create new examples from detections annotated in WMV

Updated December 2026: two routes for making examples (see config new_examples: section)
  1) FULL deployment (annotated_only: False): the whole deployment is annotated for every call type.
     Original behavior; hardNeg decides whether empty windows become blank (hard negative) examples.
  2) PARTIAL deployment (annotated_only: True), e.g. when adding a new call type:
     - windows that contain a verified target call (target_labels) are used, with every box in them,
     - windows inside annotated_periods (stretches where ALL call types were annotated) are used,
     - blank examples come only from certified-empty time: hours that the manual logs (blank_logs)
       certify as having none of the model's call types, and empty windows inside annotated_periods.
       They are picked at random from all such windows, so they are spread across the deployments.
"""

import torch
import os
import math
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from datetime import timedelta
from spectrogram_functions import *
from manual_log_functions import log_blank_rules, floor_bin, parse_detection_times, to_datetime


def make_new_examples(detections_file_path=None, examples_file_path=None):
    '''
    For a given set of audio files and a file containing detections,
    1. Divides each audio file up into chunks of length window_size
    2. Saves a spectrograms for each chunk to spectrogram_folder in config
    3. Finds detections belonging to each chunk
    4. Creates new examples (in the model input format) containing a row for each detection and its corresponding spectrogram
       as well as rows for each negative example

    Inputs (both normally come from config.yaml, new_examples: detections_file / examples_file):
    - detections_file_path: the file in the model output format containing detections
    - examples_file_path: the file where new examples are saved to (in the model input format).
      A plain file name is saved in train: labeled_data_folder, where merge_new_examples.py looks for it.

    Run from the code folder:  python make_new_examples.py

    Config options (under new_examples:)
    - hardNeg: True/False. FULL route only: save windows with no detections as blank examples.
    - annotated_only: False = FULL route, True = PARTIAL route.
    - target_labels: the new call type(s), e.g. ['Eg_M3']. Required for the PARTIAL route.
    - context_detections: detection .txt files that label the model's other call types in the kept windows
      (e.g. the original model's output). Not needed when context_in_detections_file is True.
    - context_in_detections_file: True when detections_file_path already holds the verified other calls
      (e.g. a review file from prepare_review_windows.py checked in WMV).
    - context_pr: pr values kept from context files ([1, 3] = verified only, null = all).
    - annotated_periods: stretches where every call type was annotated, e.g.
      [{deployment: 'HAT02A', start: '2012-10-10 00:00:00', end: '2012-11-01 00:00:00'}]
    - blank_logs: manual logs used to certify empty hours, e.g.
      [{log: 'F:/logs/HAT02A_allLF.xls', deployment: 'HAT02A'}]
      Effort = every recorded hour of the deployment; optional effort_start / effort_end narrow it.
      A log is only used if every model call type is on effort in its Effort sheet.
    - log_call_map: log call name -> model label, e.g. {'Bm A N Atlantic': 'Bm_A_North_Atlantic'}
    - blank_buffer_bins: hours next to an hour with calls that are also not used for blanks (default 1)
    - max_blanks: number of blank examples to make. 'auto' (default) = merge_new_examples: blank_ratio x the
      box count of the most common call type (original train/val/test sets + this run's target calls)
    - seed: random seed for picking blank windows

    This script was updated so that multiple txts can be appended together (even with overlapping times) and the script can match the deployment ID from the detection to the wav
    It was also updated to include and process the milliseconds of the start and end times
    '''

    printout = "=============== MAKING NEW EXAMPLES ==============="
    print("=" * len(printout))
    print(printout)
    print("=" * len(printout) + "\n")

    with open('config.yaml', 'r') as file:
        config = yaml.safe_load(file)
    cfg = config['new_examples']
    categories = config['categories']
    if detections_file_path is None:
        detections_file_path = cfg.get('detections_file')
        if not detections_file_path:
            raise ValueError("Set new_examples: detections_file in config.yaml (the verified detections .txt).")
    if examples_file_path is None:
        examples_file_path = cfg.get('examples_file') or 'new_examples.txt'
    if not os.path.isabs(examples_file_path) and os.path.dirname(examples_file_path) == '':
        examples_file_path = os.path.join(config['train']['labeled_data_folder'], examples_file_path)
    print(f"Detections file: {detections_file_path}")
    print(f"Examples will be saved to: {examples_file_path}\n")
    wav_folder = cfg['wav_folder']
    spectrogram_folder = cfg['spectrogram_folder']
    deployment_list = cfg["deployments"]
    hardnegs = cfg["hardNeg"]
    annotated_only = cfg.get("annotated_only", False)
    target_labels = cfg.get("target_labels") or []
    context_files = cfg.get("context_detections") or []
    context_pr = cfg.get("context_pr", [1, 3])
    context_in_file = cfg.get("context_in_detections_file", False)
    period_cfg = cfg.get("annotated_periods") or []
    blank_logs = cfg.get("blank_logs") or []
    call_map = cfg.get("log_call_map") or {}
    buffer_bins = int(cfg.get("blank_buffer_bins", 1))
    max_blanks = cfg.get("max_blanks", 'auto')
    seed = int(cfg.get("seed", 0))

    # ---------------- checks ----------------
    if annotated_only:
        print("PARTIAL route (annotated_only: True)")
        if hardnegs:
            print("  hardNeg is ignored on this route; blanks come only from certified-empty time.")
            hardnegs = False
        if not target_labels and not period_cfg:
            raise ValueError("annotated_only: True needs target_labels (the new call type), "
                             "or annotated_periods.")
        not_in_categories = [l for l in target_labels if l not in categories]
        if not_in_categories:
            raise ValueError(f"target_labels {not_in_categories} are not in categories in config.yaml. "
                             "Add them (at the end) first.")
        if target_labels and not context_files and not context_in_file:
            raise ValueError(
                "The PARTIAL route needs labels for the model's other call types in the kept windows: "
                "give context_detections (e.g. the original model's detections on these deployments), or set "
                "context_in_detections_file: True if the detections file already holds them (verified review file). "
                "Otherwise those calls are treated as background.")
        missing = [f for f in context_files if not os.path.exists(f)]
        if missing:
            raise FileNotFoundError(f"context_detections file(s) not found: {missing}")
        print(f"  target labels: {target_labels if target_labels else '(none: annotated_periods only)'}")
    else:
        print("FULL route (annotated_only: False)")
        if period_cfg or blank_logs:
            print("  NOTE: annotated_periods / blank_logs are only used when annotated_only is True.")
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def get_deployment_id(name):
        name = os.path.basename(str(name)).upper()
        for deployment in deployment_list:
            if deployment.upper() in name:
                return deployment
        return None

    # ---------------- detections ----------------
    def load_detections(path, pr_keep, is_main):
        d = pd.read_csv(path, sep='\t')
        d["deployment_id"] = d["wav_file_path"].apply(get_deployment_id)
        d['_start'] = parse_detection_times(d['start_time'])
        d['_end'] = parse_detection_times(d['end_time'])
        d['source_file'] = os.path.basename(path)
        d['_is_main'] = is_main
        if pr_keep is not None and 'pr' not in d.columns:
            raise ValueError(f"{os.path.basename(path)} has no pr column (raw model output?). "
                             "Verify it in WMV, or set context_pr: null to use it as is.")
        if 'pr' in d.columns:
            d['_unverified'] = d['pr'].isna()
            keep = d['pr'].isin(pr_keep) if pr_keep is not None else pd.Series(True, index=d.index)
        else:
            d['_unverified'] = False
            keep = pd.Series(True, index=d.index)
        all_rows = d.copy()          # every row, used to make sure blank windows really are empty
        d = d[keep].copy()
        if is_main:
            d['is_target'] = d['label'].isin(target_labels) if target_labels else True
        else:
            d['is_target'] = False
        return d, all_rows

    main, main_all = load_detections(detections_file_path, [1, 3], is_main=True)
    kept_parts, all_parts = [main], [main_all]
    for f in context_files:
        k, a = load_detections(f, context_pr, is_main=False)
        kept_parts.append(k)
        all_parts.append(a)
    df = pd.concat(kept_parts, ignore_index=True)
    n_before = len(df)
    # the same call can be in more than one file (e.g. a review file and the model output)
    df = df.drop_duplicates(subset=['deployment_id', '_start', '_end', 'label', 'min_frequency', 'max_frequency'])
    df = df.reset_index(drop=True)
    all_df = pd.concat(all_parts, ignore_index=True)

    for k in kept_parts:
        name = k['source_file'].iloc[0] if len(k) else '(empty file)'
        print(f"{name}: {len(k)} detections used ({int(k['is_target'].sum())} targets)")
    n_unv = int(main_all['_unverified'].sum())
    if n_unv:
        print(f"NOTE: {n_unv} rows in {os.path.basename(detections_file_path)} have no pr (not verified) and are not used.")
    if n_before != len(df):
        print(f"{n_before - len(df)} duplicate detections (same call in more than one file) removed")
    unknown = sorted(set(df['label'].dropna()) - set(categories))
    if unknown:
        print(f"WARNING: labels not in categories (training will fail on these): {unknown}")
    print()

    det_deployments = np.array(df["deployment_id"])
    det_start_times = np.array(df['_start'])
    det_end_times = np.array(df['_end'])
    det_is_target = np.array(df['is_target'], dtype=bool)
    det_labels = np.array(df['label'])
    det_min_freq = np.array(df['min_frequency'])
    det_max_freq = np.array(df['max_frequency'])

    all_deployments = np.array(all_df['deployment_id'])
    all_start = np.array(all_df['_start'])
    all_end = np.array(all_df['_end'])
    # unverified rows of the main file (e.g. blind boxes not yet checked) inside a kept window are a problem
    unverified = np.array(all_df['_unverified'], dtype=bool) & np.array(all_df['_is_main'], dtype=bool)
    unv_dep, unv_start, unv_end = all_deployments[unverified], all_start[unverified], all_end[unverified]

    # ---------------- certified-empty time (PARTIAL route) ----------------
    periods = {}       # deployment -> [(start, end)]
    log_rules = {}     # deployment -> [rules of usable logs]
    log_blocked = {}   # deployment -> [(bin_minutes, blocked bins)] from every log, usable or not
    if annotated_only:
        for p in period_cfg:
            dep, ps, pe = p['deployment'], to_datetime(p['start']), to_datetime(p['end'])
            if dep not in deployment_list or ps is None or pe is None or pe <= ps:
                raise ValueError(f"annotated_periods entry not usable: {p}")
            periods.setdefault(dep, []).append((ps, pe))

        if blank_logs:
            print("Manual logs for blank examples:")
            for entry in blank_logs:
                dep = entry.get('deployment')
                if dep not in deployment_list:
                    raise ValueError(f"blank_logs entry deployment {dep!r} is not in new_examples: deployments")
                rules = log_blank_rules(entry, categories, call_map, buffer_bins=buffer_bins)
                if rules['usable']:
                    log_rules.setdefault(dep, []).append(rules)
                    log_blocked.setdefault(dep, []).append((rules['bin_minutes'], rules['blocked']))
            print()

        # how many blanks to make
        if max_blanks in (None, 'auto'):
            counts = df.loc[df['is_target'], 'label'].value_counts()
            m = config.get('merge_new_examples') or {}
            folder = config.get('train', {}).get('labeled_data_folder', '')
            used = []
            for key in ('original_train', 'original_val', 'original_test'):
                f = m.get(key)
                if not f:
                    continue
                f = f if os.path.isabs(f) else os.path.join(folder, f)
                if os.path.exists(f):
                    counts = counts.add(pd.read_csv(f, sep='\t')['label'].value_counts(), fill_value=0)
                    used.append(os.path.basename(f))
            ratio = float(m.get('blank_ratio', 1.25) or 1.25)
            if len(counts):
                max_blanks = int(math.ceil(ratio * counts.max()))
                print(f"max_blanks (auto): {ratio} x {int(counts.max())} {counts.idxmax()} boxes "
                      f"(this run's targets + {used if used else 'no original set files found'}) = {max_blanks}\n")
            else:
                max_blanks = 0
        max_blanks = int(max_blanks)

    # fast "is anything logged in this window" check: per deployment, detections sorted by start time
    excl = {}
    for dep in set(all_deployments) - {None}:
        sel = all_deployments == dep
        st = np.array(all_start[sel], dtype='datetime64[us]')
        en = np.array(all_end[sel], dtype='datetime64[us]')
        order = np.argsort(st)
        st, en = st[order], en[order]
        longest = (en - st).max() if len(st) else np.timedelta64(0, 'us')
        excl[dep] = (st, en, max(longest, np.timedelta64(0, 'us')))

    def anything_in_window(dep, cs, ce):
        if dep not in excl:
            return False
        st, en, longest = excl[dep]
        cs64, ce64 = np.datetime64(cs, 'us'), np.datetime64(ce, 'us')
        lo = np.searchsorted(st, cs64 - longest, side='left')
        hi = np.searchsorted(st, ce64, side='left')
        return bool((en[lo:hi] > cs64).any())

    def in_period(dep, cs, ce):
        return any(ps <= cs and ce <= pe for ps, pe in periods.get(dep, []))

    def blank_eligible(dep, cs, ce):
        '''certified empty (annotated period, or manual logs) and nothing at all logged in the window'''
        ok = in_period(dep, cs, ce)
        if not ok and dep in log_rules:
            last = ce - timedelta(microseconds=1)
            within_effort = any((r['start'] is None or r['start'] <= cs) and (r['end'] is None or last < r['end'])
                                for r in log_rules[dep])
            not_blocked = all(floor_bin(cs, bm) not in blk and floor_bin(last, bm) not in blk
                              for bm, blk in log_blocked[dep])
            ok = within_effort and not_blocked
        return ok and not anything_in_window(dep, cs, ce)

    deployments_to_process = None
    if annotated_only:
        deployments_to_process = set(df.loc[df['is_target'], 'deployment_id'].dropna()) | \
            set(periods) | set(log_rules)
        if not periods and not log_rules:
            print("No certified-empty time given (usable blank_logs / annotated_periods): "
                  "no blank examples will be made.\n")

    # ---------------- make the examples ----------------
    rows = []
    n_labeled = n_blank = 0
    unverified_windows = []
    # blanks: reservoir sampling = an even random pick of max_blanks among all certified-empty windows,
    # made in one pass through the audio. Spectrograms pushed out of the pick are deleted again.
    reservoir = []           # [spectrogram_path, created_now]
    n_eligible = 0
    rng = np.random.default_rng(seed)

    def save_spectrogram(chunk, wav_file_name, chunk_start_time, sr):
        '''returns (path, True if the file was made now)'''
        spectrogram_file = name_spectrogram_file(wav_file_name, chunk_start_time)
        spectrogram_path = os.path.join(spectrogram_folder, spectrogram_file)
        if os.path.exists(spectrogram_path):
            return spectrogram_path, False
        spectrogram = chunk_to_spectrogram([chunk], sr, device)[0].numpy()
        Image.fromarray(spectrogram).save(spectrogram_path)
        return spectrogram_path, True

    for root, _, files in os.walk(wav_folder):
        wav_files = [f for f in files if f.lower().endswith((".wav", ".x.wav"))]  # filters out all non-wav files
        for wav_file in tqdm(wav_files):
            wav_file_path = os.path.join(root, wav_file)
            wav_deployment = get_deployment_id(wav_file)
            wav_file_name = os.path.splitext(wav_file)[0]
            wav_file_name = os.path.splitext(wav_file_name)[0]  # remove .x for xwav files

            if deployments_to_process is not None and wav_deployment not in deployments_to_process:
                continue
            tqdm.write(wav_file)

            chunks, chunk_start_times, chunk_end_times, sr = chunk_audio(wav_file_path, device)
            for chunk, cs, ce in zip(chunks, chunk_start_times, chunk_end_times):
                # detections beginning and/or ending in the current chunk, same deployment
                in_chunk = ((cs < det_start_times) * (det_start_times < ce) +
                            (cs < det_end_times) * (det_end_times < ce)).astype(bool)
                det_indices = np.flatnonzero(in_chunk & (det_deployments == wav_deployment))

                make_blank = False
                if annotated_only:
                    if det_is_target[det_indices].any():
                        pass                                   # window with a new call: keep all its boxes
                    elif len(det_indices) and in_period(wav_deployment, cs, ce):
                        pass                                   # fully annotated stretch
                    elif max_blanks > 0 and blank_eligible(wav_deployment, cs, ce):
                        n_eligible += 1
                        if len(reservoir) < max_blanks:
                            reservoir.append(list(save_spectrogram(chunk, wav_file_name, cs, sr)))
                        else:
                            j = rng.integers(0, n_eligible)
                            if j < max_blanks:
                                old_path, old_created = reservoir[j]
                                if old_created and os.path.exists(old_path):
                                    os.remove(old_path)
                                reservoir[j] = list(save_spectrogram(chunk, wav_file_name, cs, sr))
                        continue
                    else:
                        continue
                    unv = (unv_dep == wav_deployment) & (unv_start < ce) & (unv_end > cs)
                    if unv.any():
                        unverified_windows.append(cs)
                else:
                    if len(det_indices) == 0 and not hardnegs:
                        continue                               # no detections and no hard negatives wanted
                    make_blank = len(det_indices) == 0

                spectrogram_path, _ = save_spectrogram(chunk, wav_file_name, cs, sr)

                if make_blank:
                    rows.append({'spectrogram_path': spectrogram_path})
                    n_blank += 1
                    continue

                n_labeled += 1
                for i in det_indices:
                    rows.append({'spectrogram_path': spectrogram_path,
                                 'label': det_labels[i],
                                 'xmin': time_to_pixel((det_start_times[i] - cs).total_seconds()),
                                 'xmax': time_to_pixel((det_end_times[i] - cs).total_seconds()),
                                 'ymin': freq_to_pixel(det_max_freq[i]),
                                 'ymax': freq_to_pixel(det_min_freq[i])
                                 })

    for path, _ in reservoir:
        rows.append({'spectrogram_path': path})
    n_blank += len(reservoir)
    new_df = pd.DataFrame(rows, columns=['spectrogram_path', 'label', 'xmin', 'xmax', 'ymin', 'ymax'])
    new_df.to_csv(examples_file_path, sep='\t', index=False)
    if annotated_only and (periods or log_rules):
        print(f"\nCertified-empty windows found: {n_eligible}; blanks picked: {len(reservoir)} (max_blanks {max_blanks})")

    print(f"\nLabeled spectrograms: {n_labeled}   blank spectrograms: {n_blank}")
    if unverified_windows:
        print(f"WARNING: {len(unverified_windows)} kept windows still contain unverified boxes (no pr) from "
              f"{os.path.basename(detections_file_path)}. Those calls are NOT in the examples, so they count as "
              f"background. First ones: {[t.strftime('%Y-%m-%d %H:%M:%S') for t in unverified_windows[:5]]}")
    print("Boxes per label:")
    print(new_df['label'].value_counts().to_string() if new_df['label'].notna().any() else "  none")
    print(f"Saved to {examples_file_path}")


if __name__ == '__main__':
    make_new_examples()
