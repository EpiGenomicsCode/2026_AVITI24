#!/usr/bin/env python
"""Per-cell quality control.

A cell passes when (i) a nucleus was segmented (non-zero nuclear DNA-stain signal), (ii) log10 cell area and
(iii) log10(total RNA counts + 1) lie within median +/- N MADs of its well (scaled MAD), and (iv) total RNA counts >= a
minimum. Thresholds are computed per well because the cell lines differ in size and RNA content. Writes per-cell flags and a per-well summary table.
"""
import argparse
import os

import numpy as np
import pandas as pd


def mad_bounds(x, nmads):
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med))
    return med - nmads * mad, med + nmads * mad


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--harmonized_dir', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--nmads', type=float, default=3.0)
    ap.add_argument('--min_rna', type=float, default=10)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--out_summary', required=True)
    args = ap.parse_args()

    feats = [l.strip() for l in open(args.features) if l.strip()]
    rna = [f for f in feats if '_Nuclear' not in f and '.CP' not in f and not f.endswith('.B01')]
    prot = [f for f in feats if '_Nuclear' not in f and f.endswith('.B01')]
    os.makedirs(args.out_dir, exist_ok=True)
    summaries = []
    for run in args.runs:
        df = pd.read_parquet(os.path.join(args.harmonized_dir, f'{run}.parquet'),
                             columns=['run_id', 'Well', 'Cell', 'cell_line', 'treatment', 'time_min', 'use', 'Area',
                                      'Nucleus_Nuclear.CP01'] + rna + prot)
        q = df[['run_id', 'Well', 'Cell', 'cell_line', 'treatment', 'time_min', 'use']].copy()
        q['area'] = df['Area'].astype(float)
        q['total_rna'] = df[rna].sum(axis=1)
        q['total_protein'] = df[prot].sum(axis=1)
        q['has_nucleus'] = df['Nucleus_Nuclear.CP01'] > 0
        q['pass_area'] = False
        q['pass_rna'] = False
        for well, idx in q.groupby('Well').groups.items():
            sub = q.loc[idx]
            la = np.log10(sub['area'].clip(lower=1))
            lo, hi = mad_bounds(la, args.nmads)
            q.loc[idx, 'pass_area'] = (la >= lo) & (la <= hi)
            lr = np.log10(sub['total_rna'] + 1)
            lo, hi = mad_bounds(lr, args.nmads)
            q.loc[idx, 'pass_rna'] = (lr >= lo) & (lr <= hi) & (sub['total_rna'] >= args.min_rna)
        q['pass_qc'] = q['has_nucleus'] & q['pass_area'] & q['pass_rna']
        q.to_parquet(os.path.join(args.out_dir, f'{run}_qc.parquet'), index=False)

        s = q.groupby(['run_id', 'Well', 'cell_line', 'treatment', 'time_min', 'use']).agg(
            n_cells=('Cell', 'size'), n_pass=('pass_qc', 'sum'),
            pct_no_nucleus=('has_nucleus', lambda x: 100 * (1 - x.mean())),
            pct_fail_area=('pass_area', lambda x: 100 * (1 - x.mean())),
            pct_fail_rna=('pass_rna', lambda x: 100 * (1 - x.mean())),
            median_total_rna=('total_rna', 'median'), median_total_protein=('total_protein', 'median'),
            median_area=('area', 'median')).reset_index()
        s['pct_pass'] = 100 * s['n_pass'] / s['n_cells']
        summaries.append(s)
        print(f"{run}: {q['pass_qc'].sum()}/{len(q)} cells pass ({100 * q['pass_qc'].mean():.1f}%)")
    pd.concat(summaries).round(2).to_csv(args.out_summary, sep='\t', index=False)


if __name__ == '__main__':
    main()
