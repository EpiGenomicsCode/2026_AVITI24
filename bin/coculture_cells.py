#!/usr/bin/env python
"""Supplementary Figure 4C (step 1): per-cell table of the R0927 co-culture wells for the neighbor-transfer bound.

Reproduces the cell-line calls of bin/coculture_figure.py (gradient-boosted trees trained on QC-passing pure wells
of R0927, IEG probes excluded in both compartments) and of bin/mixed_wells.py (held-out A549/MCF7 marker probes
excluded; used only for the spillover positive control). Calls are made for every cell of the mixed wells,
including cells that fail QC, so that neighbor graphs can be built with or without QC-failing cells.

Output columns: run_id, Well, Cell, Tile, X, Y, cell_line (Mix-2/Mix-3), time_min, pass_qc, lib (RNA counts),
ieg (IEG counts per 1e4 RNA counts), pred_ieg, pmax_ieg (IEG-free classifier), pred_mk, pmax_mk (marker-free
classifier), score_a, score_m (held-out A549 and MCF7 marker scores, per 1e4 RNA counts).
"""
import argparse
import os

import numpy as np
import pandas as pd
import xgboost as xgb

IEG = ['FOS.B04', 'JUN.B02', 'DDIT3.B07', 'DUSP1.B03', 'NR4A1.B07']
LINES = ['A549', 'HCT116', 'HepG2', 'MCF7']


def nuclear(f):
    return f.rsplit('.', 1)[0] + '_Nuclear.' + f.rsplit('.', 1)[1]


def fit_predict(X, pure, y, cf, Xall):
    fmax = X[pure][:, cf].max(0)
    fmax[fmax == 0] = 1
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.2, subsample=0.8, colsample_bytree=0.5,
                            tree_method='hist', device=os.environ.get('AVITI24_XGB_DEVICE', 'cuda'), random_state=0)
    clf.fit(X[pure][:, cf] / fmax, y)
    return clf.predict_proba(Xall[:, cf] / fmax)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--harmonized_dir', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--n_markers', type=int, default=15)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    feats = [l.strip() for l in open(args.features) if l.strip()]
    rna = [f for f in feats if '_Nuclear' not in f and '.CP' not in f and not f.endswith('.B01') and not f.startswith('GAPDH')]
    s = pd.read_parquet(args.store, columns=['run_id', 'Well', 'Cell', 'cell_line', 'time_min', 'pass_qc', 'X', 'Y'] + feats,
                        filters=[('run_id', '==', 'R0927')]).reset_index(drop=True)
    s = s.merge(pd.read_parquet(os.path.join(args.harmonized_dir, 'R0927.parquet'), columns=['Well', 'Cell', 'Tile']),
                on=['Well', 'Cell'], how='left')
    X = np.nan_to_num(s[feats].to_numpy(np.float32))
    R = np.nan_to_num(s[rna].to_numpy(np.float32))
    lib = R.sum(1)
    pure_qc = (s.cell_line.isin(LINES) & s.pass_qc).values
    y = s.cell_line[pure_qc].map({l: i for i, l in enumerate(LINES)}).values
    mix = s.cell_line.str.startswith('Mix').values

    # classifier 1 (coculture_figure.py): IEG probes excluded; trained on QC-passing pure wells (as published)
    excl = set(IEG) | {nuclear(f) for f in IEG}
    cf = [i for i, f in enumerate(feats) if f not in excl]
    P1 = fit_predict(X, pure_qc, y, cf, X[mix])

    # classifier 2 (mixed_wells.py): held-out A549/MCF7 marker probes excluded
    cpm = R / np.maximum(lib, 1)[:, None] * 1e4
    pq = pure_qc
    m_a = pd.Series(cpm[pq & (s.cell_line == 'A549').values].mean(0), index=rna)
    m_m = pd.Series(cpm[pq & (s.cell_line == 'MCF7').values].mean(0), index=rna)
    lr = np.log2((m_a + 1e-3) / (m_m + 1e-3))
    lr = lr[(m_a + m_m) > 0.05]
    held_a = lr.sort_values(ascending=False).index[:2 * args.n_markers].tolist()[1::2]
    held_m = lr.sort_values().index[:2 * args.n_markers].tolist()[1::2]
    excl2 = set(held_a + held_m) | {nuclear(f) for f in held_a + held_m}
    cf2 = [i for i, f in enumerate(feats) if f not in excl2]
    P2 = fit_predict(X, pure_qc, y, cf2, X[mix])

    out = s.loc[mix, ['run_id', 'Well', 'Cell', 'Tile', 'X', 'Y', 'cell_line', 'time_min', 'pass_qc']].reset_index(drop=True)
    out['lib'] = lib[mix]
    out['ieg'] = np.nan_to_num(s.loc[mix, IEG].to_numpy(np.float32)).sum(1) / np.maximum(lib[mix], 1) * 1e4
    out['pred_ieg'] = np.array(LINES)[P1.argmax(1)]
    out['pmax_ieg'] = P1.max(1)
    out['pred_mk'] = np.array(LINES)[P2.argmax(1)]
    out['pmax_mk'] = P2.max(1)
    ia = [rna.index(f) for f in held_a]
    im = [rna.index(f) for f in held_m]
    out['score_a'] = cpm[mix][:, ia].sum(1)
    out['score_m'] = cpm[mix][:, im].sum(1)
    out.to_parquet(args.out, index=False)
    pd.DataFrame({'held_out_A549_markers': held_a, 'held_out_MCF7_markers': held_m}).to_csv(
        args.out.replace('.parquet', '_held_markers.tsv'), sep='\t', index=False)
    print(out.groupby(['cell_line', 'time_min', 'pass_qc', 'pred_ieg']).size().unstack())


if __name__ == '__main__':
    main()
