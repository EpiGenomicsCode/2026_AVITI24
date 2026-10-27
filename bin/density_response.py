#!/usr/bin/env python
"""Supplementary Figure 5: does local crowding change the acute H2O2 response?

Input: per-cell table from density_features.py (QC-passing cells of pure wells of R0418, R0421 and R0927; cells within
50 um of a tile edge excluded). Crowding = -log(distance to the 10th nearest neighbor, all segmented cells counted);
quintiles are defined within each well, so that differences in density between wells do not enter.

1. Response by crowding quintile from pooled counts (pseudobulk within quintile, not affected by the zero floor of
   per-cell counts): log2 ratio of (sum of score-gene counts / sum of total RNA counts), treated vs untreated wells of
   the same run. Early decrease: transcripts that decreased at 15 min in at least 3 cell lines (5 and 15 min, R0418 and
   R0421); immediate-early (IEG) genes at 30 min (R0927). 95% CI from 300 bootstraps resampling tiles within wells.
2. Adjusted most-crowded minus least-crowded difference in response (Q5 vs Q1): per-cell OLS
   score ~ treated:Q5 + Q5 + C(tile) + log area + sin/cos(2 pi cell-cycle position) [+ log total RNA], cluster-robust
   SE by tile (early-decrease score in SD units; log1p IEG score in log2 units); and the unadjusted difference within
   tertiles of cell area.
3. Confounds: Spearman correlation of crowding with log cell area, log total RNA and G1 membership, and median
   crowding of treated vs untreated wells.
"""
import argparse
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st
import targets as tg

warnings.filterwarnings('ignore')
EARLY = []    # early-decrease transcripts, set in main() from the differential-abundance table (targets.early_decrease)
IEG = ['FOS.B04', 'JUN.B02', 'DDIT3.B07', 'DUSP1.B03', 'NR4A1.B07']
PB_CONTRASTS = [('R0418', 5, EARLY, 'early'), ('R0418', 15, EARLY, 'early'), ('R0421', 5, EARLY, 'early'),
                ('R0421', 15, EARLY, 'early'), ('R0927', 30, IEG, 'ieg')]


def pseudobulk_quintiles(c, store, nboot=300, seed=1):
    c = c[~c.border & c.d10.notna()].copy()
    c['q'] = c.groupby(['run_id', 'Well']).d10.transform(lambda v: pd.qcut((-v).rank(method='first'), 5, labels=False)) + 1
    rng = np.random.default_rng(seed)
    rows = []
    for run, t, genes, name in PB_CONTRASTS:
        s = pd.read_parquet(store, columns=['run_id', 'Well', 'Cell'] + genes, filters=[('run_id', '=', run)])
        s['g'] = np.nan_to_num(s[genes].to_numpy(np.float64)).sum(1)
        x = c[(c.run_id == run) & c.time_min.isin([0, t])].merge(s[['Well', 'Cell', 'g']], on=['Well', 'Cell'])
        x['tile_key'] = x.Well + '_' + x.Tile.astype(str)
        for cl in st.CELL_LINES:
            y = x[x.cell_line == cl]
            A = y.groupby(['tile_key', 'q']).agg(g=('g', 'sum'), tot=('total_rna', 'sum')).unstack('q').fillna(0)
            G, T = A['g'].to_numpy(), A['tot'].to_numpy()
            info = y.drop_duplicates('tile_key').set_index('tile_key').loc[A.index]
            tr = (info.time_min == t).to_numpy()
            wells = info.Well.to_numpy()

            def lfc(idx):
                gt, tt = G[idx][tr[idx]].sum(0), T[idx][tr[idx]].sum(0)
                gu, tu = G[idx][~tr[idx]].sum(0), T[idx][~tr[idx]].sum(0)
                return np.log2((gt / tt) / (gu / tu))
            est = lfc(np.arange(len(G)))
            reps = np.array([lfc(np.concatenate([rng.choice(np.where(wells == w)[0], (wells == w).sum()) for w in np.unique(wells)]))
                             for _ in range(nboot)])
            lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
            d = reps[:, 4] - reps[:, 0]
            rows.append({'run_id': run, 'time_min': t, 'cell_line': cl, 'score': name,
                         **{f'Q{i + 1}': est[i] for i in range(5)}, **{f'Q{i + 1}_lo': lo[i] for i in range(5)},
                         **{f'Q{i + 1}_hi': hi[i] for i in range(5)},
                         'Q5_minus_Q1': est[4] - est[0], 'diff_lo': np.percentile(d, 2.5), 'diff_hi': np.percentile(d, 97.5)})
    return pd.DataFrame(rows)


def prepare(d):
    d = d[~d.border & d.d10.notna() & d.cc_position.notna()].copy()
    d['q'] = d.groupby(['run_id', 'Well']).d10.transform(lambda v: pd.qcut((-v).rank(method='first'), 5, labels=False)) + 1
    d['atert'] = d.groupby(['run_id', 'Well']).area_um2.transform(lambda v: pd.qcut(v.rank(method='first'), 3, labels=False)) + 1
    d['ieg_log'] = np.log1p(d.ieg)
    d['log_area'] = np.log(d.area_um2)
    d['log_rna'] = np.log(d.total_rna)
    d['s1'], d['c1'] = np.sin(2 * np.pi * d.cc_position), np.cos(2 * np.pi * d.cc_position)
    d['tile_key'] = d.run_id + '_' + d.Well + '_' + d.Tile.astype(str)
    return d


def adjusted_effects(d):
    rows = []
    for run, t, score in [('R0927', 30, 'ieg_log'), ('R0418', 15, 'early'), ('R0421', 15, 'early'), ('R0418', 5, 'early'),
                          ('R0421', 5, 'early')]:
        for cl in st.CELL_LINES:
            s = d[(d.run_id == run) & (d.cell_line == cl) & d.time_min.isin([0, t])].copy()
            s['treated'] = (s.time_min == t).astype(int)
            s['q5'] = (s.q == 5).astype(int)
            s = s[s.q.isin([1, 5])]
            for adj, rhs in [('area+cc', ' + log_area + s1 + c1'), ('area+cc+rna', ' + log_area + s1 + c1 + log_rna')]:
                m = smf.ols(f'{score} ~ treated:q5 + q5 + C(tile_key){rhs}', data=s).fit(
                    cov_type='cluster', cov_kwds={'groups': pd.factorize(s.tile_key)[0]})
                k = 1 / np.log(2) if score == 'ieg_log' else 1
                b, se = m.params['treated:q5'] * k, m.bse['treated:q5'] * k
                rows.append({'run_id': run, 'time_min': t, 'cell_line': cl, 'score': score, 'adjust': adj, 'Q5_minus_Q1': b,
                             'ci_lo': b - 1.96 * se, 'ci_hi': b + 1.96 * se, 'p': m.pvalues['treated:q5']})
            for a in [1, 2, 3]:
                x = s[s['atert'] == a]

                def r(g):
                    tt, uu = g[g.treated == 1][score.replace('_log', '')], g[g.treated == 0][score.replace('_log', '')]
                    return np.log2(tt.mean() / uu.mean()) if score == 'ieg_log' else tt.mean() - uu.mean()
                rows.append({'run_id': run, 'time_min': t, 'cell_line': cl, 'score': score, 'adjust': f'area_tertile_{a}',
                             'Q5_minus_Q1': r(x[x.q5 == 1]) - r(x[x.q5 == 0])})
    return pd.DataFrame(rows)


def confounds(d):
    d = d.copy()
    d['crowd'] = d.groupby(['run_id', 'cell_line']).d10.transform(lambda v: (-np.log(v) - (-np.log(v)).mean()) / (-np.log(v)).std())
    d['g1'] = ((d.cc_position >= 0.85) | (d.cc_position < 0.15)).astype(int)
    rows = []
    for (run, cl), g in d.groupby(['run_id', 'cell_line']):
        row = {'run_id': run, 'cell_line': cl}
        for v in ['log_area', 'log_rna', 'g1']:
            row[f'rho_crowd_{v}'] = spearmanr(g.crowd, g[v])[0]
        for t, gt in g.groupby('time_min'):
            row[f'median_crowd_t{t}'] = gt.crowd.median()
            row[f'median_d10_um_t{t}'] = gt.d10.median()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', required=True, help='output of density_features.py')
    ap.add_argument('--store', required=True, help='data/ml/feature_store.parquet')
    ap.add_argument('--out_prefix', required=True, help='e.g. tables/Table3_density')
    ap.add_argument('--panel_dir', required=True)
    ap.add_argument('--de', required=True, help='Table2_pseudobulk_de_qc.tsv (defines the early-decrease transcripts)')
    args = ap.parse_args()
    EARLY[:] = tg.early_decrease(args.de)
    st.apply()
    c = pd.read_parquet(args.cells)
    P = pseudobulk_quintiles(c, args.store)
    P.to_csv(args.out_prefix + '_quintiles.tsv', sep='\t', index=False)
    d = prepare(c)
    R = adjusted_effects(d)
    R.to_csv(args.out_prefix + '_adjusted.tsv', sep='\t', index=False)
    C = confounds(d)
    C.to_csv(args.out_prefix + '_confounds.tsv', sep='\t', index=False)
    pd.set_option('display.width', 250)
    print(P[['run_id', 'time_min', 'cell_line', 'score', 'Q1', 'Q5', 'Q5_minus_Q1', 'diff_lo', 'diff_hi']].round(3).to_string())
    print(R[R.adjust == 'area+cc+rna'].round(3).to_string())
    print(C.round(2).to_string())

    # A, B: response by crowding quintile
    for score, cons, ylab, title, name in [
            ('early', [('R0418', 15), ('R0421', 15)], 'Early-target log₂ FC, 15 vs 0 min', f'Early decrease ({len(EARLY)} transcripts)',
             'SuppFig5_A_early_by_crowding'),
            ('ieg', [('R0927', 30)], 'IEG log₂ FC, 30 vs 0 min', 'Immediate-early induction', 'SuppFig5_B_ieg_by_crowding')]:
        fig, ax = st.new_panel(2.3, 2.1)
        for cl in st.CELL_LINES:
            for i, (run, t) in enumerate(cons):
                r = P[(P.run_id == run) & (P.time_min == t) & (P.cell_line == cl)].iloc[0]
                y = np.array([r[f'Q{k}'] for k in range(1, 6)])
                lo = np.array([r[f'Q{k}_lo'] for k in range(1, 6)])
                hi = np.array([r[f'Q{k}_hi'] for k in range(1, 6)])
                x = np.arange(1, 6) + (i - 0.5 * (len(cons) - 1)) * 0.15
                ax.errorbar(x, y, yerr=[y - lo, hi - y], color=st.CELL_COLORS[cl], marker='o' if i == 0 else 's', ms=2.5,
                            lw=0.8, ls='-' if i == 0 else '--', label=cl if i == 0 else None)
        ax.axhline(0, color=st.GRID, lw=0.6, zorder=0)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(['1\nsparse', '2', '3', '4', '5\ncrowded'])
        ax.set_xlabel('Crowding quintile (within well)')
        ax.set_ylabel(ylab)
        ax.set_title(title, loc='left', fontweight='bold')
        if len(cons) > 1:
            ax.text(0.02, 0.02, 'solid R0418, dashed R0421', transform=ax.transAxes, fontsize=5, color=st.INK_2)
        ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=5, frameon=False)
        st.save_panel(fig, args.panel_dir, name)

    # C: adjusted crowded-minus-sparse differences
    r = R[R.adjust == 'area+cc+rna'].copy()
    r['lab'] = r.run_id + ' ' + r.time_min.astype(str) + '′ ' + np.where(r.score == 'early', 'early', 'IEG')
    r = r.sort_values(['cell_line', 'score', 'time_min', 'run_id']).reset_index(drop=True)
    fig, ax = st.new_panel(2.6, 3.0)
    for i, row in r.iterrows():
        ax.errorbar(row.Q5_minus_Q1, i, xerr=[[row.Q5_minus_Q1 - row.ci_lo], [row.ci_hi - row.Q5_minus_Q1]],
                    color=st.CELL_COLORS[row.cell_line], marker='o', ms=2.5, lw=0.8)
    ax.axvline(0, color=st.INK_2, lw=0.6)
    ax.set_yticks(range(len(r)))
    ax.set_yticklabels(r.cell_line + '  ' + r.lab, fontsize=4.5)
    ax.invert_yaxis()
    ax.set_xlabel('Crowded minus sparse response\n(early: SD units; IEG: log₂)')
    ax.set_title('Adjusted Q5 minus Q1', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'SuppFig5_C_adjusted_effects')


if __name__ == '__main__':
    main()
