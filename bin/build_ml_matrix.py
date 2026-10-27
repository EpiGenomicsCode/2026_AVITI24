#!/usr/bin/env python
"""Build the per-cell classifier matrix (label + 796 features), scaled by the per-feature maximum.

This reproduces the matrix used for the original CNN/APSO analyses (AVITI24_Normal-Large.tsv):
the three H2O2 runs, pure-cell-line wells only, no cell-level filtering, each feature divided by
its maximum across all included cells. Labels are <cell_line>_<time_min>.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--harmonized_dir', required=True)
    ap.add_argument('--features', required=True, help='feature list, one per line, defines column order')
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--use', default='main', help='metadata "use" category to include')
    ap.add_argument('--out_tsv', required=True)
    ap.add_argument('--out_max', required=True, help='per-feature scaling factors (TSV)')
    ap.add_argument('--out_index', help='optional per-row cell index (run, well, cell) aligned to out_tsv')
    args = ap.parse_args()

    feats = [l.strip() for l in open(args.features) if l.strip()]
    parts = []
    for run in args.runs:
        df = pd.read_parquet(os.path.join(args.harmonized_dir, f'{run}.parquet'),
                             columns=['run_id', 'Well', 'Cell', 'cell_line', 'time_min', 'use'] + feats)
        parts.append(df[df['use'] == args.use])
    df = pd.concat(parts, ignore_index=True)

    X = df[feats].to_numpy(np.float64)
    fmax = np.nanmax(X, axis=0)
    X = X / fmax
    labels = df['cell_line'] + '_' + df['time_min'].astype(str)

    out = pd.DataFrame(X, columns=feats)
    out.insert(0, 'label', labels.values)
    out.to_csv(args.out_tsv, sep='\t', header=False, index=False)
    pd.DataFrame({'feature': feats, 'max': fmax}).to_csv(args.out_max, sep='\t', index=False)
    if args.out_index:
        df[['run_id', 'Well', 'Cell']].assign(label=labels.values).to_csv(args.out_index, sep='\t', index=False)
    print(f"cells={len(out)} features={len(feats)} labels:\n{labels.value_counts().sort_index().to_string()}")


if __name__ == '__main__':
    main()
