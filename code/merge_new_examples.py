"""
Created on December 4th 2026

Merges new examples (made with make_new_examples.py in annotated_only mode) into the existing,
fully annotated training, validation and test sets, so that the new call types are not left in the
"background" of the old examples.

Order when adding a new call type:
  make_new_examples.py  -> new-call examples, with the original calls labeled from context_detections
  merge_new_examples.py -> combines them with the original train / validation / test sets (this script)
  train.py / test.py    -> on the merged files

What it does, for each original file (train, validation and test):
1. Spectrograms that also appear in the new examples (same chunk = same file name): the new-call
   boxes are added to the original boxes. A blank (hard negative) row for that spectrogram is removed,
   since it is no longer empty.
2. Spectrograms from deployments listed in merge_new_examples: reviewed_deployments are kept as they are.
   Those deployments were checked for the new call type, so a spectrogram with no new-call box
   really has none.
3. Spectrograms from deployments that were NOT reviewed for the new call type may contain unlabeled
   new calls. Hard negatives from these are dropped by default (unreviewed_hardnegs: 'drop'), and
   labeled spectrograms are kept by default (unreviewed_labeled: 'keep'); both can be changed.
4. Spectrograms that are only in the new examples are split between train, validation and test
   (val_fraction, test_fraction) and added with all their boxes (new calls + context calls).
   Blank spectrograms from the new examples come from certified-empty time and are kept too.
5. Blank (hard negative) spectrograms in each set are capped at blank_ratio x the box count of the
   most common call type in that set (e.g. 2000 Bp_20Hz boxes and blank_ratio 1.25 -> up to 2500 blanks).

The test set is optional: leave original_test and output_test empty ('') to skip it.

Run from the code folder:  python merge_new_examples.py
Then point train: train_set_file / val_set_file and test: test_set_file in config.yaml to the output files.
"""

import os
import math
import yaml
import numpy as np
import pandas as pd

COLS = ['spectrogram_path', 'label', 'xmin', 'xmax', 'ymin', 'ymax']


def read_examples(path):
    df = pd.read_csv(path, sep='\t')
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    df = df[COLS].copy()
    df['key'] = df['spectrogram_path'].map(lambda p: os.path.basename(str(p)))
    return df


def merge_new_examples(config_path='config.yaml'):
    printout = "=============== MERGING NEW EXAMPLES ==============="
    print("=" * len(printout))
    print(printout)
    print("=" * len(printout) + "\n")

    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    m = config['merge_new_examples']
    categories = config['categories']
    deployment_list = config['new_examples']['deployments']
    target_labels = config['new_examples'].get('target_labels') or []
    labeled_data_folder = config['train']['labeled_data_folder']

    def resolve(path):
        return path if os.path.isabs(path) else os.path.join(labeled_data_folder, path)

    def get_deployment_id(name):
        name = os.path.basename(str(name)).upper()
        for deployment in deployment_list:
            if deployment.upper() in name:
                return deployment
        return None

    # ---- checks ----
    if not target_labels:
        raise ValueError("Set new_examples: target_labels in config.yaml to the new call type(s), e.g. ['Eg_M3'].")
    not_in_categories = [l for l in target_labels if l not in categories]
    if not_in_categories:
        raise ValueError(f"target_labels {not_in_categories} are not in categories. Add them (at the end) first.")
    new_files = m.get('new_examples') or []
    if not new_files:
        # default: the file make_new_examples.py just wrote
        new_files = [config['new_examples'].get('examples_file') or 'new_examples.txt']
        print(f"merge_new_examples: new_examples is empty; using new_examples: examples_file ({new_files[0]})\n")
    reviewed = set(m.get('reviewed_deployments') or [])
    unknown_reviewed = [d for d in reviewed if d not in deployment_list]
    if unknown_reviewed:
        raise ValueError(f"reviewed_deployments {unknown_reviewed} are not in new_examples: deployments.")
    unrev_hardnegs = m.get('unreviewed_hardnegs', 'drop')
    unrev_labeled = m.get('unreviewed_labeled', 'keep')
    for name, val in [('unreviewed_hardnegs', unrev_hardnegs), ('unreviewed_labeled', unrev_labeled)]:
        if val not in ('drop', 'keep'):
            raise ValueError(f"merge_new_examples: {name} must be 'drop' or 'keep', not {val!r}")
    val_fraction = float(m.get('val_fraction', 0.2))
    blank_ratio = m.get('blank_ratio', 1.25)
    test_fraction = float(m.get('test_fraction', 0.0))
    if val_fraction < 0 or test_fraction < 0 or val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction and test_fraction must be >= 0 and add up to less than 1")
    seed = int(m.get('seed', 0))

    # ---- load new examples ----
    new = pd.concat([read_examples(resolve(p)) for p in new_files], ignore_index=True)
    new = new.drop_duplicates(subset=['key', 'label', 'xmin', 'xmax', 'ymin', 'ymax'])
    unknown_labels = sorted(set(new['label'].dropna()) - set(categories))
    if unknown_labels:
        raise ValueError(f"New examples contain labels not in categories: {unknown_labels}")
    new_target = new[new['label'].isin(target_labels)]
    target_keys = set(new_target['key'])
    print(f"New examples: {new['key'].nunique()} spectrograms, {len(new_target)} new-call boxes "
          f"({', '.join(target_labels)})")
    print(f"Reviewed deployments: {sorted(reviewed) if reviewed else 'none'}\n")

    # ---- update the original train / val files ----
    splits = {'train': (m['original_train'], m['output_train']),
              'val': (m['original_val'], m['output_val'])}
    original_test = m.get('original_test') or ''
    output_test = m.get('output_test') or ''
    if original_test or test_fraction > 0:
        if not output_test:
            raise ValueError("Set merge_new_examples: output_test (a test set is being made).")
        splits['test'] = (original_test, output_test)
    elif output_test:
        print("NOTE: output_test is set but there is no original_test and test_fraction is 0; skipping the test set.\n")
    merged = {}
    all_original_keys = set()

    for split, (orig_file, _) in splits.items():
        if not orig_file:
            # e.g. no original test set: it is made from new examples only
            merged[split] = pd.DataFrame(columns=COLS + ['key'])
            print(f"{split}: no original file, made from new examples only")
            continue
        orig = read_examples(resolve(orig_file))
        # a target label already in the original file would be duplicated by the new boxes
        if orig['label'].isin(target_labels).any():
            print(f"NOTE: {orig_file} already has {int(orig['label'].isin(target_labels).sum())} "
                  f"{target_labels} boxes; these are replaced by the new examples where they overlap.")
        all_original_keys |= set(orig['key'])

        stats = dict(unchanged=0, combined=0, dropped_hardneg=0, dropped_labeled=0, kept_unreviewed=0)
        out = []
        for key, rows in orig.groupby('key', sort=False):
            labeled = rows[rows['label'].notna()]
            is_hardneg = labeled.empty

            if key in target_keys:
                # same spectrogram as a new example: add the new-call boxes (keep the original path)
                add = new_target[new_target['key'] == key].copy()
                add['spectrogram_path'] = rows['spectrogram_path'].iloc[0]
                keep_old = labeled[~labeled['label'].isin(target_labels)]
                out.append(pd.concat([keep_old, add]))
                stats['combined'] += 1
                continue

            if get_deployment_id(key) in reviewed:
                out.append(rows if is_hardneg else labeled)
                stats['unchanged'] += 1
                continue

            # deployment not reviewed for the new call type
            if is_hardneg:
                if unrev_hardnegs == 'drop':
                    stats['dropped_hardneg'] += 1
                    continue
            elif unrev_labeled == 'drop':
                stats['dropped_labeled'] += 1
                continue
            out.append(rows if is_hardneg else labeled)
            stats['kept_unreviewed'] += 1

        merged[split] = pd.concat(out, ignore_index=True) if out else orig.iloc[0:0]
        print(f"{split}: {orig['key'].nunique()} original spectrograms -> "
              f"{stats['combined']} got new-call boxes added, "
              f"{stats['unchanged']} unchanged (reviewed deployments), "
              f"{stats['kept_unreviewed']} kept from unreviewed deployments, "
              f"{stats['dropped_hardneg']} hard negatives dropped, "
              f"{stats['dropped_labeled']} labeled spectrograms dropped")

    # ---- add spectrograms that only exist in the new examples ----
    present = set().union(*[set(df['key']) for df in merged.values()])
    new_only_keys = sorted(set(new['key']) - all_original_keys - present)
    # labeled and blank spectrograms are split separately, so every set gets its share of the new calls
    rng = np.random.default_rng(seed)
    labeled_keys = set(new.loc[new['label'].notna(), 'key'])
    split_keys = {'train': set(), 'val': set(), 'test': set()}
    for group in ([k for k in new_only_keys if k in labeled_keys], [k for k in new_only_keys if k not in labeled_keys]):
        shuffled = rng.permutation(group)
        n_test = int(round(test_fraction * len(shuffled))) if 'test' in splits else 0
        n_val = int(round(val_fraction * len(shuffled)))
        split_keys['test'] |= set(shuffled[:n_test])
        split_keys['val'] |= set(shuffled[n_test:n_test + n_val])
        split_keys['train'] |= set(shuffled[n_test + n_val:])
    for split in splits:
        add = new[new['key'].isin(split_keys[split])]   # labeled and certified blank spectrograms
        merged[split] = pd.concat([merged[split], add], ignore_index=True)
    print("\nNew-only spectrograms: " + ", ".join(f"{len(split_keys[s])} added to {s}" for s in splits))

    # ---- save ----
    for split, (_, out_file) in splits.items():
        df = merged[split]
        # safety: a spectrogram must be either all blank (hard negative) or all labeled
        has_label = df.groupby('key')['label'].transform(lambda s: s.notna().any())
        df = df[~(has_label & df['label'].isna())]
        # cap the blanks relative to the most common call type
        blank_keys = df.loc[df['label'].isna(), 'key'].unique()
        if blank_ratio is not None and len(blank_keys) and df['label'].notna().any():
            cap = int(math.ceil(float(blank_ratio) * df['label'].value_counts().max()))
            if len(blank_keys) > cap:
                keep = set(np.random.default_rng(seed).choice(blank_keys, size=cap, replace=False))
                df = df[df['label'].notna() | df['key'].isin(keep)]
                print(f"\n{split}: {len(blank_keys)} blank spectrograms capped to {cap} "
                      f"(blank_ratio {blank_ratio} x {df['label'].value_counts().max()} "
                      f"{df['label'].value_counts().idxmax()} boxes)")
        out_path = resolve(out_file)
        df[COLS].to_csv(out_path, sep='\t', index=False)
        n_hn = df.loc[df['label'].isna(), 'key'].nunique()
        print(f"\n{split} saved to {out_path}: {df['key'].nunique()} spectrograms ({n_hn} hard negatives)")
        print(df['label'].value_counts().to_string())


if __name__ == '__main__':
    merge_new_examples()
