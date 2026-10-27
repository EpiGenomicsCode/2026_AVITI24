#!/usr/bin/env python
"""Figure 3: stressor specificity of the acute response in A549 cells (runs R0716A and R0819A).

Each stressor x time well is compared with mock-treated wells of the same run (PyDESeq2, ~ run + condition, per
modality, whole-cell counts). The fold-change matrix of targets responsive to any stressor is decomposed by SVD;
the first component (the shared response axis) and each well's magnitude along it are reported, together with the
residual, stressor-specific signals (e.g. TNF-alpha-induced HSP27 Ser78 phosphorylation) and phospho-JNK relative to
total JNK per well (phospho log2 FC minus total log2 FC versus mock of the same run). The H2O2 response is
compared with the A549 H2O2 response measured in the earlier time-course runs (R0418, R0421).
"""
import argparse
import logging
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from scipy.stats import pearsonr, ttest_1samp

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st
import targets as tg

logging.getLogger('pydeseq2').setLevel(logging.ERROR)
STRESSORS = ['H2O2', 'TNFa', 'CdCl2', 'DTT', 'LPS']
LABEL = {'H2O2': 'H₂O₂', 'TNFa': 'TNF-α', 'CdCl2': 'CdCl₂', 'DTT': 'DTT', 'LPS': 'LPS'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sums', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--de_timecourse', required=True)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    ap.add_argument('--out_table', required=True)
    args = ap.parse_args()
    st.apply()
    feats = tg.target_level([l.strip() for l in open(args.features) if l.strip()])
    whole = [f for f in feats if '_Nuclear' not in f and '.CP' not in f]
    s = pd.read_csv(args.sums, sep='\t')
    s = s[s.run_id.isin(['R0716A', 'R0819A'])].copy()
    s.index = s.run_id + '_' + s.Well
    s['condition'] = np.where(s.treatment == 'none', 'mock', s.treatment + '-' + s.time_min.astype(str))
    res = []
    for mod in ['RNA', 'protein']:
        F = [f for f in whole if f.endswith('.B01') == (mod == 'protein')]
        counts = s[F].round().astype(int)
        counts = counts.loc[:, counts.sum() > 0]
        dds = DeseqDataSet(counts=counts, metadata=s[['run_id', 'condition']].rename(columns={'run_id': 'run'}),
                           design_factors=['run', 'condition'], ref_level=['condition', 'mock'], refit_cooks=True,
                           inference=DefaultInference(n_cpus=8), quiet=True)
        dds.deseq2()
        for cond in sorted(set(s.condition) - {'mock'}):
            ds = DeseqStats(dds, contrast=['condition', cond, 'mock'], inference=DefaultInference(n_cpus=8), quiet=True)
            ds.summary()
            r = ds.results_df.rename_axis('feature').reset_index()
            r['condition'], r['modality'] = cond, mod
            res.append(r)
    res = pd.concat(res, ignore_index=True)
    res['target'] = res.feature.str.rsplit('.', n=1).str[0]
    res.to_csv(args.out_table, sep='\t', index=False)

    conds = [f'{x}-{t}' for x in STRESSORS for t in (5, 15)]
    M = res.pivot_table(index='feature', columns='condition', values='log2FoldChange')[conds]
    Pq = res.pivot_table(index='feature', columns='condition', values='padj')[conds]
    resp = Pq.index[(Pq < args.alpha).any(axis=1)]
    nsig = (Pq < args.alpha).sum()
    # shared response axis: rank-1 SVD of the responsive-target x condition fold-change matrix
    U, S, Vt = np.linalg.svd(M.loc[resp].values, full_matrices=False)
    ve = S ** 2 / (S ** 2).sum()
    axis = pd.Series(U[:, 0], index=resp)
    if axis.loc[[f for f in resp if f.startswith('GADD45G')]].mean() > 0:
        axis = -axis                                     # orient: GADD45G decreases along the axis
    # per-run magnitude along the axis (log2 CPM of each well minus mock wells of the same run)
    lc = pd.DataFrame(index=s.index)
    for mod in ['RNA', 'protein']:
        F = [f for f in whole if f.endswith('.B01') == (mod == 'protein')]
        lc[F] = np.log2(s[F].div(s[F].sum(1), axis=0) * 1e6 + 10)
    rel = lc[resp].sub(lc[resp].groupby(s.run_id).transform(lambda v: v[s.loc[v.index, 'condition'] == 'mock'].mean()))
    mag = pd.DataFrame({'run_id': s.run_id, 'condition': s.condition, 'magnitude': rel.values @ axis.values})
    mag = mag[mag.condition != 'mock']
    mag.to_csv(args.out_table.replace('.tsv', '_shared_axis_magnitude.tsv'), sep='\t', index=False)
    axis.rename('loading').to_csv(args.out_table.replace('.tsv', '_shared_axis_loadings.tsv'), sep='\t')
    resid = M.loc[resp].values - np.outer(U[:, 0] * S[0], Vt[0])
    # agreement between conditions: Pearson r of the fold-change profiles of every pair of conditions (responsive targets)
    cc = M.loc[resp].corr()
    cc.to_csv(args.out_table.replace('.tsv', '_condition_correlation.tsv'), sep='\t')
    off = cc.values[np.triu_indices(len(conds), 1)]
    pd.DataFrame([{'n_responsive_targets': len(resp), 'n_conditions': len(conds),
                   'variance_explained_component1': ve[0], 'variance_explained_component2': ve[1],
                   'pairwise_r_min': off.min(), 'pairwise_r_median': np.median(off), 'pairwise_r_max': off.max(),
                   'residual_sd': resid.std(), 'fold_change_sd': M.loc[resp].values.std()}]).to_csv(
        args.out_table.replace('.tsv', '_shared_axis_summary.tsv'), sep='\t', index=False)

    lab = lambda c: f"{LABEL[c.split('-')[0]]} {c.split('-')[1]}′"
    # A: responsive targets per condition
    fig, ax = st.new_panel(2.2, 2.0)
    for k, c in enumerate(conds):
        d = res[(res.condition == c) & (res.padj < args.alpha)]
        ax.bar(k, (d.log2FoldChange > 0).sum(), color='#e34948', width=0.8)
        ax.bar(k, -(d.log2FoldChange < 0).sum(), color='#2a78d6', width=0.8)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([lab(c) for c in conds], rotation=90, fontsize=5)
    ax.axhline(0, color=st.INK_2, linewidth=0.6)
    ax.set_ylabel('Significant targets (↓ / ↑)')
    ax.set_title('Responsive targets vs mock', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig3_A_responsive_targets')
    # B: magnitude along the shared axis
    fig, ax = st.new_panel(2.2, 2.0)
    order = mag.groupby('condition').magnitude.mean().reindex(conds)
    ax.bar(range(len(conds)), order.values, color='#9a9993', width=0.75)
    for k, c in enumerate(conds):
        v = mag[mag.condition == c].magnitude
        ax.scatter([k] * len(v), v, s=6, color=st.INK, zorder=3)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([lab(c) for c in conds], rotation=90, fontsize=5)
    ax.set_ylabel('Score on shared axis')
    ax.set_title(f'One shared axis ({100 * ve[0]:.1f}% of squared fold change)', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig3_B_shared_axis')
    # C: defining targets of the shared axis
    fig, ax = st.new_panel(2.2, 2.0)
    top = pd.concat([axis.nsmallest(8), axis.nlargest(8)]).sort_values()
    ax.barh(range(len(top)), top.values, color=['#2a78d6' if v < 0 else '#e34948' for v in top.values], height=0.7)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([st.short_name(f) for f in top.index], fontsize=4.8)
    ax.axvline(0, color=st.INK_2, linewidth=0.6)
    ax.set_xlabel('Loading')
    ax.set_title('Targets defining the axis', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig3_C_axis_loadings')
    # D: stressor-specific signal: phospho-HSP27 S78 per run
    vs_mock = lambda col: col - col.groupby(s.run_id).transform(lambda x: x[s.loc[x.index, 'condition'] == 'mock'].mean())

    def per_run_bars(v, title, name, ylabel, highlight=None):
        d = pd.DataFrame({'run': s.run_id, 'condition': s.condition, 'v': v})
        d = d[d.condition != 'mock']
        mean = d.groupby('condition').v.mean().reindex(conds)
        fig, ax = st.new_panel(2.2, 2.0)
        ax.bar(range(len(conds)), mean.values, color=['#e34948' if c == highlight else '#c9c8c3' for c in conds], width=0.75)
        for j, c in enumerate(conds):
            ax.scatter([j] * (d.condition == c).sum(), d[d.condition == c].v, s=6, color=st.INK, zorder=3)
        ax.axhline(0, color=st.INK_2, linewidth=0.6)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels([lab(c) for c in conds], rotation=90, fontsize=5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc='left', fontweight='bold')
        st.save_panel(fig, args.panel_dir, name)
        return d

    per_run_bars(vs_mock(lc['phosS78-HSP27.B01']), 'pHSP27 S78', 'Fig3_E_pHSP27',
                 'log₂ FC vs mock (per run)', highlight='TNFa-15')
    # D: phospho-JNK relative to total JNK (phospho log2 FC minus total log2 FC, per well vs mock of the same run)
    pj, tj = 'phosT183-JNK1_phosT183-JNK2_phosT221-JNK3.B01', 'JNK1_JNK2_JNK3.B01'
    ratio = per_run_bars(vs_mock(lc[pj]) - vs_mock(lc[tj]), 'pJNK relative to total JNK', 'Fig3_D_pJNK_total_ratio',
                         'log₂ FC (phospho − total) vs mock')
    ratio = ratio.assign(pJNK_log2FC=vs_mock(lc[pj]), total_JNK_log2FC=vs_mock(lc[tj])).rename(
        columns={'v': 'pJNK_minus_total_log2FC', 'run': 'run_id'})
    ratio.index.name = 'well'
    ratio.to_csv(args.out_table.replace('_de.tsv', '_pjnk_ratio.tsv'), sep='\t')
    tt = ttest_1samp(ratio.pJNK_minus_total_log2FC, 0)
    print(f'pJNK/total JNK: {(ratio.pJNK_minus_total_log2FC > 0).sum()} of {len(ratio)} wells positive, '
          f'mean {ratio.pJNK_minus_total_log2FC.mean():.4f} log2, t-test P = {tt.pvalue:.2g}')
    # H2O2 response in the stressor runs vs the earlier time-course runs (reported in the console log; no panel)
    tc = pd.read_csv(args.de_timecourse, sep='\t')
    tc = tc[tc.cell_line == 'A549']
    rr = []
    for t in (5, 15):
        a = tc[tc.contrast == f'{t}_vs_0'].set_index('feature').log2FoldChange
        b = M[f'H2O2-{t}']
        j = a.index.intersection(b.index)
        rr.append((t, pearsonr(a[j], b[j])[0]))
    print(nsig.to_string())
    print(f'shared axis variance explained: {ve[:3].round(3)}; residual SD {resid.std():.3f} vs LFC SD {M.loc[resp].values.std():.3f}')
    print(mag.groupby('condition').magnitude.mean().reindex(conds).round(3).to_dict())
    print(rr)
    print(f'condition fold-change profiles: {len(resp)} responsive targets; pairwise r min {off.min():.3f}, median {np.median(off):.3f}')


if __name__ == '__main__':
    main()
