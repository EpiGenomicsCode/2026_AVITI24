#!/usr/bin/env python
"""Supplemental Table 5: how well the nuclear compartment separates nuclear from cytoplasmic signal, and how
reproducible nuclear-fraction changes are.

1. Cell-paint stains (panel-v2 runs, QC-passing cells): per-cell nuclear-compartment share of each stain divided by
   the nuclear share of cell area (NuclearArea / Area); medians per run. The DNA stain is the nuclear reference.
2. Replicate-run reproducibility (R0418 vs R0421, matched wells, RNA targets): Pearson r of the well-median-centered
   logit nuclear fraction of untreated wells, and of its change at 5 and 15 min (treated minus untreated well of the
   same run), next to the same correlation for whole-cell log2 CPM changes.
3. Responsive versus non-responsive transcripts: for each cell line and contrast, the median absolute change in
   centered logit nuclear fraction (Table5_nuclear_fraction.tsv) of the transcripts responsive in any line and time
   point (whole-cell FDR < alpha) against abundance-matched random sets of non-responsive transcripts
   (deciles of baseMean; one-sided permutation P).
4. Decreased transcripts in A549 at 15 min (extended model): number whose nuclear decrease exceeds the cytoplasmic
   decrease (Table5_nuclear_fraction_compartment_lfc_A549.tsv).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st
import targets as tg

STAINS = ['Nucleus', 'Cell-Membrane', 'Actin', 'Endoplasmic-Reticulum', 'Golgi-Apparatus', 'Mitochondria']
V2_RUNS = ['R0418', 'R0421', 'R0716A', 'R0819A']


def stain_enrichment(harm_dir, qc_dir):
    rows = []
    for run in V2_RUNS:
        cols = ['Well', 'Cell', 'Area', 'NuclearArea']
        for s in STAINS:
            ch = 'CP01' if s in ('Nucleus', 'Cell-Membrane', 'Actin') else 'CP02'
            cols += [f'{s}.{ch}', f'{s}_Nuclear.{ch}']
        h = pd.read_parquet(os.path.join(harm_dir, f'{run}.parquet'), columns=cols)
        q = pd.read_parquet(os.path.join(qc_dir, f'{run}_qc.parquet'), columns=['Well', 'Cell', 'pass_qc'])
        h = h.merge(q, on=['Well', 'Cell'])
        h = h[h.pass_qc & (h.Area > 0) & (h.NuclearArea > 0)]
        share = h.NuclearArea / h.Area
        for s in STAINS:
            ch = 'CP01' if s in ('Nucleus', 'Cell-Membrane', 'Actin') else 'CP02'
            frac = (h[f'{s}_Nuclear.{ch}'] / h[f'{s}.{ch}']).replace([np.inf, -np.inf], np.nan)
            rows.append({'run_id': run, 'stain': s, 'n_cells': int(frac.notna().sum()),
                         'median_nuclear_area_share': share.median(), 'median_nuclear_fraction': frac.median(),
                         'median_enrichment': (frac / share).median()})
    return pd.DataFrame(rows)


def reproducibility(ws, rna, nuc):
    def logit_centered(r):
        w = r[rna].to_numpy(float)
        n = r[[nuc[f] for f in rna]].to_numpy(float)
        fr = np.clip(n / np.maximum(w, 1), 1e-4, 1 - 1e-4)
        y = np.log(fr / (1 - fr))
        return pd.Series(y - np.median(y), index=rna)

    def lcpm(r):
        v = r[rna].to_numpy(float)
        return pd.Series(np.log2(v / v.sum() * 1e6 + 1), index=rna)

    rows = []
    for cl in st.CELL_LINES:
        X = {}
        for run in ('R0418', 'R0421'):
            for t in (0, 5, 15):
                r = ws[(ws.run_id == run) & (ws.cell_line == cl) & (ws.time_min == t)].iloc[0]
                X[run, t] = (logit_centered(r), lcpm(r))
        a, b = X['R0418', 0][0], X['R0421', 0][0]
        rows.append({'cell_line': cl, 'measure': 'nuclear fraction, untreated', 'n_targets': len(rna),
                     'pearson_r': stats.pearsonr(a, b)[0]})
        for t in (5, 15):
            for k, lab in ((0, 'nuclear fraction'), (1, 'whole-cell log2 CPM')):
                d1 = X['R0418', t][k] - X['R0418', 0][k]
                d2 = X['R0421', t][k] - X['R0421', 0][k]
                rows.append({'cell_line': cl, 'measure': f'change in {lab}, {t} vs 0 min', 'n_targets': len(rna),
                             'pearson_r': stats.pearsonr(d1, d2)[0]})
    return pd.DataFrame(rows)


def responsive_vs_matched(nf, de, alpha, n_perm, seed):
    rng = np.random.default_rng(seed)
    de = de[de.modality == 'RNA']
    nf = nf[(nf.analysis == 'H2O2_timecourse') & (nf.modality == 'RNA')]
    m = nf.merge(de[['cell_line', 'contrast', 'feature', 'baseMean']], on=['cell_line', 'contrast', 'feature'])
    resp = set(de.loc[de.padj < alpha, 'feature'])
    rows = []
    for (cl, ct), d in m.groupby(['cell_line', 'contrast']):
        d = d.assign(bin=pd.qcut(np.log10(d.baseMean), 10, labels=False, duplicates='drop'),
                     absd=d.delta_logit.abs())
        R, N = d[d.feature.isin(resp)], d[~d.feature.isin(resp)]
        obs = R.absd.median()
        pools = {b: N.loc[N.bin == b, 'absd'].to_numpy() for b in R.bin.unique()}
        need = R.bin.value_counts()
        null = np.empty(n_perm)
        for i in range(n_perm):
            draw = np.concatenate([rng.choice(pools[b], size=k, replace=True) for b, k in need.items() if len(pools[b])])
            null[i] = np.median(draw)
        rows.append({'cell_line': cl, 'contrast': ct, 'n_responsive': len(R), 'n_nonresponsive': len(N),
                     'median_abs_delta_logit_responsive': obs, 'median_abs_delta_logit_matched_null': np.median(null),
                     'permutation_p_one_sided': (1 + (null >= obs).sum()) / (1 + n_perm),
                     'n_significant_responsive': int((R.padj < alpha).sum()),
                     'n_significant_nonresponsive': int((N.padj < alpha).sum())})
    return pd.DataFrame(rows)


def decreased_nuclear_larger(comp, de_ext, alpha):
    f = de_ext[(de_ext.contrast == '15_vs_0') & (de_ext.padj < alpha) & (de_ext.modality == 'RNA') &
               (de_ext.log2FoldChange < 0)].feature
    d = comp[(comp.time_min == 15) & comp.feature.isin(f)]
    w = stats.wilcoxon(d.lfc_nuclear, d.lfc_cytoplasmic)
    return pd.DataFrame([{'cell_line': 'A549', 'contrast': '15_vs_0', 'n_decreased': len(d),
                          'n_nuclear_decrease_larger': int((d.lfc_nuclear < d.lfc_cytoplasmic).sum()),
                          'median_lfc_nuclear': d.lfc_nuclear.median(), 'median_lfc_cytoplasmic': d.lfc_cytoplasmic.median(),
                          'wilcoxon_p': w.pvalue}])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--harmonized_dir', required=True)
    ap.add_argument('--qc_dir', required=True)
    ap.add_argument('--sums', required=True, help='per-well summed counts of QC-passing cells')
    ap.add_argument('--features', required=True)
    ap.add_argument('--de', required=True, help='whole-cell DE table (H2O2 time course)')
    ap.add_argument('--de_extended', required=True, help='whole-cell DE table (A549 extended)')
    ap.add_argument('--nuclear_fraction', required=True, help='Table5_nuclear_fraction.tsv')
    ap.add_argument('--compartment_lfc', required=True, help='Table5_nuclear_fraction_compartment_lfc_A549.tsv')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--n_perm', type=int, default=2000)
    ap.add_argument('--out_prefix', required=True)
    args = ap.parse_args()

    feats = tg.target_level([l.strip() for l in open(args.features) if l.strip()])
    ws = pd.read_csv(args.sums, sep='\t')
    ws = ws[ws.run_id.isin(['R0418', 'R0421']) & (ws['use'] == 'main')]
    nuc = {f: f.rsplit('.', 1)[0] + '_Nuclear.' + f.rsplit('.', 1)[1] for f in feats if '_Nuclear' not in f}
    rna = [f for f in feats if '_Nuclear' not in f and '.CP' not in f and not f.endswith('.B01') and nuc[f] in ws]

    out = {
        'stain_enrichment': stain_enrichment(args.harmonized_dir, args.qc_dir),
        'reproducibility': reproducibility(ws, rna, nuc),
        'responsive_vs_matched': responsive_vs_matched(pd.read_csv(args.nuclear_fraction, sep='\t'),
                                                       pd.read_csv(args.de, sep='\t'), args.alpha, args.n_perm, 0),
        'decreased_nuclear_larger': decreased_nuclear_larger(pd.read_csv(args.compartment_lfc, sep='\t'),
                                                             pd.read_csv(args.de_extended, sep='\t'), args.alpha),
    }
    for k, df in out.items():
        df.to_csv(f'{args.out_prefix}_{k}.tsv', sep='\t', index=False)
    se = out['stain_enrichment']
    print(se.pivot(index='stain', columns='run_id', values='median_enrichment').round(2).to_string())
    rp = out['reproducibility']
    print(rp.pivot(index='measure', columns='cell_line', values='pearson_r').round(2).to_string())
    rv = out['responsive_vs_matched']
    print(rv[['cell_line', 'contrast', 'median_abs_delta_logit_responsive', 'median_abs_delta_logit_matched_null',
              'permutation_p_one_sided', 'n_significant_responsive']].round(4).to_string(index=False))
    print(out['decreased_nuclear_larger'].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
