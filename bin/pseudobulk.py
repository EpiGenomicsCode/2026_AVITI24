#!/usr/bin/env python
"""Per-well pseudobulk: mean (and optionally summed) per-cell signal for every feature, using all cells ("legacy") or QC-passing cells ("qc")."""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import targets as tg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--harmonized_dir', required=True)
    ap.add_argument('--qc_dir', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--track', choices=['legacy', 'qc'], required=True)
    ap.add_argument('--out_tsv', required=True, help='per-well means')
    ap.add_argument('--out_sums', help='optional per-well sums (count features only meaningful as integers)')
    args = ap.parse_args()

    probes = [l.strip() for l in open(args.features) if l.strip()]
    feats = tg.target_level(probes)          # GAPDH probe sets of the six batches summed into one target
    keys = ['run_id', 'Well', 'cell_line', 'treatment', 'time_min', 'use']
    rows, sums = [], []
    for run in args.runs:
        df = pd.read_parquet(os.path.join(args.harmonized_dir, f'{run}.parquet'), columns=keys + ['Cell'] + probes)
        if args.track == 'qc':
            qc = pd.read_parquet(os.path.join(args.qc_dir, f'{run}_qc.parquet'), columns=['Well', 'Cell', 'pass_qc'])
            df = df.merge(qc, on=['Well', 'Cell'], validate='one_to_one')
            df = df[df['pass_qc']]
        df = tg.collapse(df)
        g = df.groupby(keys)
        m = g[feats].mean()
        m.insert(0, 'n_cells', g.size())
        rows.append(m.reset_index())
        if args.out_sums:
            sm = g[feats].sum()
            sm.insert(0, 'n_cells', g.size())
            sums.append(sm.reset_index())
    pd.concat(rows, ignore_index=True).to_csv(args.out_tsv, sep='\t', index=False)
    if args.out_sums:
        pd.concat(sums, ignore_index=True).to_csv(args.out_sums, sep='\t', index=False)
    print(f"{args.track}: wrote {args.out_tsv}")


if __name__ == '__main__':
    main()
