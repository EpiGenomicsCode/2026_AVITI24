#!/usr/bin/env python
"""Assemble a cell-level feature store (raw values) for all runs: metadata, QC flag and the 796 model features.

Unlike the legacy TSV, values are left unscaled so that each classifier experiment can apply its own
per-feature max scaling (e.g. computed on training runs only).
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--harmonized_dir', required=True)
    ap.add_argument('--qc_dir', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    feats = [l.strip() for l in open(args.features) if l.strip()]
    meta = ['run_id', 'Well', 'Cell', 'cell_line', 'treatment', 'time_min', 'use', 'X', 'Y']
    parts = []
    for run in args.runs:
        df = pd.read_parquet(os.path.join(args.harmonized_dir, f'{run}.parquet'), columns=meta + feats)
        qc = pd.read_parquet(os.path.join(args.qc_dir, f'{run}_qc.parquet'), columns=['Well', 'Cell', 'pass_qc'])
        df = df.merge(qc, on=['Well', 'Cell'], validate='one_to_one')
        df[feats] = df[feats].astype(np.float32)
        parts.append(df)
        print(f'{run}: {len(df)} cells')
    df = pd.concat(parts, ignore_index=True)
    df['label'] = df['cell_line'] + '_' + df['time_min'].astype(str)
    df.to_parquet(args.out, index=False)
    print(f'wrote {args.out}: {df.shape}')


if __name__ == '__main__':
    main()
