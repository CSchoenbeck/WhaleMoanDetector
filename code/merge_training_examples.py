"""
Created on December 4th 2026

Merges new examples (made with make_new_examples.py in annotated_only mode) into an existing,
fully annotated training and validation set, so that the new call types are not left in the
"background" of the old examples.

What it does, for each original file (train and validation):
1. Spectrograms that also appear in the new examples (same chunk = same file name): the new-call
   boxes are added to the original boxes. A blank (hard negative) row for that spectrogram is removed,
   since it is no longer empty.
2. Spectrograms from deployments listed in merge_examples: reviewed_deployments are kept as they are.
   Those deployments were checked for the new call type, so a spectrogram with no new-call box
   really has none.
3. Spectrograms from deployments that were NOT reviewed for the new call type may contain unlabeled
   new calls. Hard negatives from these are dropped by default (unreviewed_hardnegs: 'drop'), and
   labeled spectrograms are kept by default (unreviewed_labeled: 'keep'); both can be changed.
4. Spectrograms that are only in the new examples are split between train and validation
   (val_fraction) and added with all their boxes (new calls + context calls).

Run from the code folder:  python merge_training_examples.py
Then point train: train_set_file / val_set_file in config.yaml to the output files.
"""

import os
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


def merge_training_examples(config_path='config.yaml'):
    printout = "=============== MERGING TRAINING EXAMPLES ==============="
    print("=" * len(printout))
    print(printout)
    print("=" * len(printout) + "\n")

    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    m = config['merge_examples']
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
        raise ValueError("Set merge_examples: new_examples to the new example .txt file(s).")
    reviewed = set(m.get('reviewed_deployments') or [])
    unknown_reviewed = [d for d in reviewed if d not in deployment_list]
    if unknown_reviewed:
        raise ValueError(f"reviewed_deployments {unknown_reviewed} are not in new_examples: deployments.")
    unrev_hardnegs = m.get('unreviewed_hardnegs', 'drop')
    unrev_labeled = m.get('unreviewed_labeled', 'keep')
    for name, val in [('unreviewed_hardnegs', unrev_hardnegs), ('unreviewed_labeled', unrev_labeled)]:
        if val not in ('drop', 'keep'):
            raise ValueError(f"merge_examples: {name} must be 'drop' or 'keep', not {val!r}")
    val_fraction = float(m.get('val_fraction', 0.2))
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
    merged = {}
    all_original_keys = set()

    for split, (orig_file, _) in splits.items():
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
    new_only_keys = sorted(set(new['key']) - all_original_keys)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(new_only_keys)
    n_val = int(round(val_fraction * len(shuffled)))
    split_keys = {'val': set(shuffled[:n_val]), 'train': set(shuffled[n_val:])}
    for split in ('train', 'val'):
        add = new[new['key'].isin(split_keys[split])]
        add = add[add['label'].notna()]
        merged[split] = pd.concat([merged[split], add], ignore_index=True)
    print(f"\nNew-only spectrograms: {len(split_keys['train'])} added to train, {len(split_keys['val'])} to validation")

    # ---- save ----
    for split, (_, out_file) in splits.items():
        df = merged[split]
        # safety: a spectrogram must be either all blank (hard negative) or all labeled
        has_label = df.groupby('key')['label'].transform(lambda s: s.notna().any())
        df = df[~(has_label & df['label'].isna())]
        out_path = resolve(out_file)
        df[COLS].to_csv(out_path, sep='\t', index=False)
        n_hn = df.loc[df['label'].isna(), 'key'].nunique()
        print(f"\n{split} saved to {out_path}: {df['key'].nunique()} spectrograms ({n_hn} hard negatives)")
        print(df['label'].value_counts().to_string())


if __name__ == '__main__':
    merge_training_examples()
