#!/usr/bin/env python
"""Aggregate APSO runs into per-class feature importance (as in multiply_Particle-Grad.py + plot_mean_heatmap.py).

For each class: importance_f = mean over runs of (run-averaged particle value_f x run-averaged attribution_f).
Also reports swarm convergence (fraction of runs whose global best reaches p >= 0.9), split-half stability (Pearson r
between importances from two random halves of the runs), and for each class the top-N positive features together
with the observed (real-cell) contrast of that feature between the class and all other classes.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--apso_dir', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--model_summary', required=True, help='summary.json of the model (for runs/labels)')
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('--out_prefix', required=True)
    args = ap.parse_args()
    import json
    ms = json.load(open(args.model_summary))
    labels = ms['labels']
    imp, conv, stab = {}, [], []
    rng = np.random.default_rng(0)
    for cls in labels:
        p = pd.read_csv(os.path.join(args.apso_dir, f'{cls}_particle_avg.tsv'), sep='\t', index_col=0)
        g = pd.read_csv(os.path.join(args.apso_dir, f'{cls}_grad_avg.tsv'), sep='\t', index_col=0)
        r = pd.read_csv(os.path.join(args.apso_dir, f'{cls}_runs.tsv'), sep='\t')
        prod = p * g
        imp[cls] = prod.mean(axis=1)
        half = rng.permutation(prod.shape[1])
        a, b = prod.iloc[:, half[:len(half) // 2]].mean(1), prod.iloc[:, half[len(half) // 2:]].mean(1)
        stab.append({'class': cls, 'split_half_r': np.corrcoef(a, b)[0, 1]})
        conv.append({'class': cls, 'frac_gbest_p90': (r.gbest_prob_target >= 0.9).mean(),
                     'median_gbest_p': r.gbest_prob_target.median(), 'mean_frac_particles_target': r.frac_particles_pred_target.mean()})
    I = pd.DataFrame(imp)
    feats = I.index.tolist()
    # observed contrast in real cells: log2 ratio of class mean to mean of other classes (max-scaled values)
    a = ms['args']
    s = pd.read_parquet(args.store, columns=['run_id', 'label', 'use', 'treatment', 'pass_qc', 'time_min'] + feats)
    s = s[s.run_id.isin(a['runs']) & s['use'].isin(a['use']) & s.treatment.isin(a['treatments']) & s.label.isin(labels)]
    if a.get('qc'):
        s = s[s.pass_qc]
    means = s.groupby('label')[feats].mean()
    top_rows = []
    for cls in labels:
        others = means.drop(index=cls).mean()
        obs = np.log2((means.loc[cls] + 1e-3) / (others + 1e-3))
        t = I[cls].sort_values(ascending=False).head(args.top)
        for rank, (f, v) in enumerate(t.items(), 1):
            top_rows.append({'class': cls, 'rank': rank, 'feature': f, 'importance': v, 'observed_log2_ratio': obs[f]})
        I.loc[:, f'obs_{cls}'] = obs
    I.to_csv(f'{args.out_prefix}_importance.tsv', sep='\t')
    pd.DataFrame(top_rows).to_csv(f'{args.out_prefix}_top{args.top}.tsv', sep='\t', index=False)
    q = pd.DataFrame(conv).merge(pd.DataFrame(stab), on='class')
    q.to_csv(f'{args.out_prefix}_quality.tsv', sep='\t', index=False)
    print(q.round(3).to_string())
    tr = pd.DataFrame(top_rows)
    print('top-feature observed log2 ratio > 0:', (tr.observed_log2_ratio > 0).mean().round(3))


if __name__ == '__main__':
    main()
