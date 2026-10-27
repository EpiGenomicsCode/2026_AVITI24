#!/usr/bin/env python
"""Does co-culture change the stress response? Pure vs mixed wells of run R0927, per cell line.

Cells of mixed wells are assigned to cell lines by gradient-boosted trees trained on the pure wells (high-confidence
calls, p > 0.95). For each cell line and context (pure, Mix-2, Mix-3), summed counts of the 30-min and untreated
wells are converted to CPM (within modality) and log2 fold changes (30 vs 0 min; pseudocount 10 CPM) computed for
every whole-cell target; standard errors come from bootstrapping cells within wells (200 replicates).
Because each context is a single well, co-culture effects are judged against well-to-well variability, estimated
from the difference between the two mixed contexts (Mix-2 vs Mix-3) of the same cell line: a target is called
co-culture-dependent only if it differs from the pure well in the same direction in both mixed contexts by more
than the 99th percentile of |Mix-2 - Mix-3| differences and with bootstrap |z| > 4 in each.
The same comparison is made for untreated (baseline) profiles.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

sys.path.insert(0, os.path.dirname(__file__))

LINES = ['A549', 'HCT116', 'HepG2', 'MCF7']


def cpm_profile(C, F_idx_rna, F_idx_prot):
    out = np.zeros(C.shape[-1])
    for ix in (F_idx_rna, F_idx_prot):
        out[ix] = C[ix] / C[ix].sum() * 1e6
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--n_boot', type=int, default=200)
    ap.add_argument('--out_table', required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    feats = [l.strip() for l in open(args.features) if l.strip()]
    whole = [f for f in feats if '_Nuclear' not in f and '.CP' not in f and not f.startswith('GAPDH')]
    ir = [i for i, f in enumerate(whole) if not f.endswith('.B01')]
    ip = [i for i, f in enumerate(whole) if f.endswith('.B01')]
    s = pd.read_parquet(args.store, columns=['run_id', 'Well', 'cell_line', 'time_min', 'pass_qc'] + feats)
    s = s[(s.run_id == 'R0927') & s.pass_qc].reset_index(drop=True)
    X = np.nan_to_num(s[feats].to_numpy(np.float32))
    pure = s.cell_line.isin(LINES).values
    fmax = X[pure].max(0)
    fmax[fmax == 0] = 1
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.2, subsample=0.8, colsample_bytree=0.5,
                            tree_method='hist', device=os.environ.get('AVITI24_XGB_DEVICE', 'cuda'), random_state=0)
    clf.fit(X[pure] / fmax, s.cell_line[pure].map({l: i for i, l in enumerate(LINES)}))
    P = clf.predict_proba(X / fmax)
    s['pred'] = np.where(pure, s.cell_line, np.array(LINES)[P.argmax(1)])
    s['pmax'] = np.where(pure, 1.0, P.max(1))
    W = np.nan_to_num(s[whole].to_numpy(np.float64))

    def profiles(sel):
        out = {}
        for t in (0, 30):
            idx = np.where(sel & (s.time_min == t).values)[0]
            pt = cpm_profile(W[idx].sum(0), ir, ip)
            boots = np.array([cpm_profile(W[rng.choice(idx, len(idx))].sum(0), ir, ip) for _ in range(args.n_boot)])
            out[t] = (pt, boots)
        return out

    rows = []
    for cl in ['A549', 'MCF7', 'HepG2']:
        ctx = {'pure': (s.cell_line == cl).values}
        for mx in ['Mix-2', 'Mix-3']:
            sel = ((s.cell_line == mx) & (s.pred == cl) & (s.pmax > 0.95)).values
            if sel.sum() > 1000:
                ctx[mx] = sel
        prof = {k: profiles(v) for k, v in ctx.items()}
        for k, pr in prof.items():
            lfc = np.log2((pr[30][0] + 10) / (pr[0][0] + 10))
            lfc_b = np.log2((pr[30][1] + 10) / (pr[0][1] + 10))
            base = np.log2(pr[0][0] + 10)
            base_b = np.log2(pr[0][1] + 10)
            for j, f in enumerate(whole):
                rows.append({'cell_line': cl, 'context': k, 'feature': f, 'n_cells': int(ctx[k].sum()),
                             'lfc': lfc[j], 'lfc_se': lfc_b[:, j].std(), 'base': base[j], 'base_se': base_b[:, j].std()})
    df = pd.DataFrame(rows)
    df.to_csv(args.out_table.replace('.tsv', '_profiles.tsv'), sep='\t', index=False)

    summ, calls = [], []
    for cl, d in df.groupby('cell_line'):
        w = d.pivot(index='feature', columns='context', values=['lfc', 'lfc_se', 'base', 'base_se'])
        mixes = [c for c in ['Mix-2', 'Mix-3'] if ('lfc', c) in w]
        for q in ['lfc', 'base']:
            for mx in mixes:
                dlt = w[(q, mx)] - w[(q, 'pure')]
                summ.append({'cell_line': cl, 'measure': q, 'comparison': f'{mx} vs pure',
                             'r': np.corrcoef(w[(q, mx)], w[(q, 'pure')])[0, 1], 'sd_diff': dlt.std(),
                             'median_abs_diff': dlt.abs().median()})
            if len(mixes) == 2:
                rep = w[(q, 'Mix-2')] - w[(q, 'Mix-3')]
                summ.append({'cell_line': cl, 'measure': q, 'comparison': 'Mix-2 vs Mix-3 (well-to-well)',
                             'r': np.corrcoef(w[(q, 'Mix-2')], w[(q, 'Mix-3')])[0, 1], 'sd_diff': rep.std(),
                             'median_abs_diff': rep.abs().median()})
                thr = np.percentile(rep.abs(), 99)
                d2 = w[(q, 'Mix-2')] - w[(q, 'pure')]
                d3 = w[(q, 'Mix-3')] - w[(q, 'pure')]
                z2 = d2 / np.sqrt(w[(f'{q}_se', 'Mix-2')] ** 2 + w[(f'{q}_se', 'pure')] ** 2)
                z3 = d3 / np.sqrt(w[(f'{q}_se', 'Mix-3')] ** 2 + w[(f'{q}_se', 'pure')] ** 2)
                hit = (np.sign(d2) == np.sign(d3)) & (d2.abs() > thr) & (d3.abs() > thr) & (z2.abs() > 4) & (z3.abs() > 4)
                for f in w.index[hit]:
                    calls.append({'cell_line': cl, 'measure': q, 'feature': f, 'pure': w.loc[f, (q, 'pure')],
                                  'Mix-2': w.loc[f, (q, 'Mix-2')], 'Mix-3': w.loc[f, (q, 'Mix-3')], 'threshold_well_to_well_p99': thr})
    S = pd.DataFrame(summ)
    C = pd.DataFrame(calls)
    S.to_csv(args.out_table, sep='\t', index=False)
    C.to_csv(args.out_table.replace('.tsv', '_calls.tsv'), sep='\t', index=False)
    print(S.round(3).to_string())
    print(C.round(2).to_string() if len(C) else 'no co-culture-dependent targets')


if __name__ == '__main__':
    main()
