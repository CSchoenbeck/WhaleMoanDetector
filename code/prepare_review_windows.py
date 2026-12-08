"""
Created on December 7th 2026

Step 1 of the PARTIAL-deployment route for adding a new call type.

You have "blind" boxes for the new call type (e.g. made from hourly manual logs: one call per hour, with
times and frequency limits from the literature). Before they can become training examples, every call
in the spectrogram windows that contain them has to be labeled: the logged call, any other calls of
the new type, and the original model's call types (fin, blue, ...).

This script finds the exact 60 s windows (the same ones make_new_examples.py will cut) that contain a
blind box, and for each deployment writes:
  <deployment>_review.txt          blind boxes + the original model's detections inside those windows,
                                   in the same column format as your detection files, for WMV
  <deployment>_review_windows.csv  the list of windows (start, end, wav file, counts) so you can check
                                   that you have gone through every one

Then, in WMV:
  - fix the blind boxes and mark them pr 1 (or 3),
  - add every unlabeled call of the new type and of the model's call types in those windows,
  - mark the model detections TP (1/3) or FP (2).
The verified file then goes to make_new_examples.py (annotated_only: True, context_in_detections_file: True).

Config: review_windows: section, plus new_examples: deployments / wav_folder and spectrogram settings.
Run from the code folder:  python prepare_review_windows.py
"""

import os
import yaml
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from spectrogram_functions import chunk_audio
from manual_log_functions import parse_detection_times


def prepare_review_windows(config_path='config.yaml'):
    printout = "=============== PREPARING REVIEW WINDOWS ==============="
    print("=" * len(printout))
    print(printout)
    print("=" * len(printout) + "\n")

    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    rcfg = config['review_windows']
    ncfg = config['new_examples']
    wav_folder = ncfg['wav_folder']
    deployment_list = ncfg['deployments']
    blind_files = rcfg.get('blind_box_files') or []
    model_files = rcfg.get('model_detections') or []
    output_folder = rcfg['output_folder']
    if not blind_files:
        raise ValueError("Set review_windows: blind_box_files.")
    if not model_files:
        print("WARNING: no review_windows: model_detections given. The review files will only hold the "
              "blind boxes, and every original-model call in those windows has to be added by hand.\n")
    os.makedirs(output_folder, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def get_deployment_id(name):
        name = os.path.basename(str(name)).upper()
        for deployment in deployment_list:
            if deployment.upper() in name:
                return deployment
        return None

    def load(paths, kind):
        parts = []
        for p in paths:
            d = pd.read_csv(p, sep='\t')
            d['_source'] = kind
            parts.append(d)
        if not parts:
            return pd.DataFrame()
        d = pd.concat(parts, ignore_index=True)
        d['_deployment'] = d['wav_file_path'].apply(get_deployment_id)
        d['_start'] = parse_detection_times(d['start_time'])
        d['_end'] = parse_detection_times(d['end_time'])
        return d

    blind = load(blind_files, 'blind')
    model = load(model_files, 'model')
    no_dep = blind['_deployment'].isna().sum()
    if no_dep:
        print(f"WARNING: {no_dep} blind boxes have a wav_file_path that matches none of new_examples: deployments; skipped.\n")
    blind = blind[blind['_deployment'].notna()]
    blind_columns = [c for c in blind.columns if not c.startswith('_')]

    for deployment in sorted(blind['_deployment'].unique()):
        b = blind[blind['_deployment'] == deployment]
        m = model[model['_deployment'] == deployment] if len(model) else model
        b_start, b_end = np.array(b['_start']), np.array(b['_end'])
        m_start = np.array(m['_start']) if len(m) else np.array([])
        m_end = np.array(m['_end']) if len(m) else np.array([])
        in_window_b = np.zeros(len(b), dtype=bool)
        in_window_m = np.zeros(len(m), dtype=bool)
        windows = []

        print(f"{deployment}: {len(b)} blind boxes, {len(m)} original-model detections")
        wavs = []
        for root, _, files in os.walk(wav_folder):
            wavs += [os.path.join(root, f) for f in files
                     if f.lower().endswith('.wav') and get_deployment_id(f) == deployment]
        if not wavs:
            print(f"  WARNING: no wav files for {deployment} in {wav_folder}\n")
            continue

        for wav_path in tqdm(sorted(wavs)):
            _, starts, ends, _ = chunk_audio(wav_path, device)
            for cs, ce in zip(starts, ends):
                hit_b = (b_start < ce) & (b_end > cs)  # any overlap with the window
                if not hit_b.any():
                    continue
                hit_m = (m_start < ce) & (m_end > cs) if len(m) else np.zeros(0, dtype=bool)
                in_window_b |= hit_b
                in_window_m |= hit_m
                windows.append({'deployment': deployment, 'wav_file': os.path.basename(wav_path),
                                'window_start': cs.strftime('%Y-%m-%d %H:%M:%S.%f'),
                                'window_end': ce.strftime('%Y-%m-%d %H:%M:%S.%f'),
                                'n_blind_boxes': int(hit_b.sum()), 'n_model_detections': int(hit_m.sum())})

        if (~in_window_b).any():
            print(f"  WARNING: {int((~in_window_b).sum())} blind boxes fell in no audio window "
                  "(time outside the wav files?) and are not in the review file.")

        review = pd.concat([b[in_window_b], m[in_window_m]], ignore_index=True)
        review = review.sort_values('_start')
        columns = blind_columns + [c for c in review.columns if c not in blind_columns and not c.startswith('_')]
        review_path = os.path.join(output_folder, f"{deployment}_review.txt")
        review[columns].to_csv(review_path, sep='\t', index=False)
        windows_path = os.path.join(output_folder, f"{deployment}_review_windows.csv")
        pd.DataFrame(windows).to_csv(windows_path, index=False)
        print(f"  {len(windows)} windows to review: {int(in_window_b.sum())} blind boxes, "
              f"{int(in_window_m.sum())} original-model detections")
        print(f"  saved {review_path}\n  saved {windows_path}\n")


if __name__ == '__main__':
    prepare_review_windows()
