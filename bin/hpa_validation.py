#!/usr/bin/env python
"""Orthogonal validation of AVITI24 RNA measurements against bulk RNA-seq (Human Protein Atlas cell-line atlas).

AVITI24: untreated wells of panel-v2 runs (QC-passing cells), summed counts -> log2 CPM per cell line. HPA: nTPM -> log2(nTPM + 1). Genes: panel transcripts present in HPA.
  * absolute concordance: Spearman correlation across genes within each cell line;
  * relative concordance: per gene, z-scores across the four cell lines; pooled and per-gene Pearson r;
  * identity matching: each AVITI24 cell-line profile (z-scored per gene across the four lines) is correlated with
    every HPA cell line (z-scored per gene across all HPA lines) and the rank of the true line is reported.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st

HPA_NAME = {'A549': 'A-549', 'HCT116': 'HCT 116', 'HepG2': 'Hep-G2', 'MCF7': 'MCF-7'}
LINES = ['A549', 'HCT116', 'HepG2', 'MCF7']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sums', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--hpa', required=True)
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    ap.add_argument('--out_table', required=True)
    args = ap.parse_args()
    st.apply()
    feats = [l.strip() for l in open(args.features) if l.strip()]
    rna = [f for f in feats if '_Nuclear' not in f and '.CP' not in f and not f.endswith('.B01') and not f.startswith('GAPDH')]
    ws = pd.read_csv(args.sums, sep='\t')
    ws = ws[(ws.time_min == 0) & ws.cell_line.isin(LINES) & (ws.run_id != 'R0927')]
    cpm = ws[rna].div(ws[rna].sum(1), axis=0) * 1e6
    av = np.log2(cpm.groupby(ws.cell_line).mean() + 1)
    av.columns = [c.split('.')[0] for c in av.columns]
    hpa = pd.read_csv(args.hpa, sep='\t', usecols=['Gene name', 'Cell line', 'nTPM'])
    hpa = hpa[hpa['Gene name'].isin(av.columns)].pivot_table(index='Cell line', columns='Gene name', values='nTPM', aggfunc='mean')
    hpa = np.log2(hpa + 1)
    genes = [g for g in av.columns if g in hpa.columns and hpa[g].std() > 0]
    av, hpa = av[genes], hpa[genes]
    h5 = hpa.loc[[HPA_NAME[l] for l in LINES]]
    h5.index = LINES
    rows = []
    for l in LINES:
        rows.append({'cell_line': l, 'n_genes': len(genes), 'spearman_across_genes': spearmanr(av.loc[l], h5.loc[l])[0]})
    za = (av.loc[LINES] - av.loc[LINES].mean()) / av.loc[LINES].std()
    zh = (h5 - h5.mean()) / h5.std()
    ok = za.columns[(za.notna().all()) & (zh.notna().all())]
    pooled = pearsonr(za[ok].values.ravel(), zh[ok].values.ravel())
    per_gene = pd.Series({g: pearsonr(za[g], zh[g])[0] for g in ok})
    zall = (hpa - hpa.mean()) / hpa.std()
    match, allr = [], {}
    for l in LINES:
        r = zall[ok].apply(lambda v: pearsonr(v, za.loc[l, ok])[0], axis=1).sort_values(ascending=False)
        allr[l] = r
        match.append({'cell_line': l, 'true_hpa_line': HPA_NAME[l], 'rank_of_true_line': int(list(r.index).index(HPA_NAME[l]) + 1),
                      'n_hpa_lines': len(r), 'top_match': r.index[0], 'r_top': r.iloc[0], 'r_true': r[HPA_NAME[l]]})
    res = pd.DataFrame(rows).merge(pd.DataFrame(match), on='cell_line')
    res['pooled_relative_r'] = pooled[0]
    res['median_per_gene_r'] = per_gene.median()
    res.to_csv(args.out_table, sep='\t', index=False)
    per_gene.rename('per_gene_r').to_csv(args.out_table.replace('.tsv', '_per_gene.tsv'), sep='\t')
    print(res.round(3).to_string())
    print(f'relative concordance pooled r = {pooled[0]:.3f} (P = {pooled[1]:.1e}); median per-gene r = {per_gene.median():.2f}; '
          f'genes with r > 0: {(per_gene > 0).mean():.2f} of {len(per_gene)}')

    fig, ax = st.new_panel(2.2, 2.2)
    for l in LINES:
        ax.scatter(h5.loc[l], av.loc[l], s=2, color=st.CELL_COLORS[l], alpha=0.5, linewidths=0, label=l)
    ax.set_xlabel('HPA bulk RNA-seq, log₂(nTPM + 1)')
    ax.set_ylabel('AVITI24, log₂(CPM + 1)')
    ax.text(0.03, 0.97, 'Spearman ρ ' + ', '.join(f"{r.cell_line} {r.spearman_across_genes:.2f}" for r in res.itertuples()),
            transform=ax.transAxes, fontsize=4, va='top', wrap=True)
    ax.set_title('Absolute (across genes)', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'SuppFig2_A_absolute')
    fig, ax = st.new_panel(2.2, 2.2)
    for l in LINES:
        ax.scatter(zh.loc[l, ok], za.loc[l, ok], s=2, color=st.CELL_COLORS[l], alpha=0.5, linewidths=0, label=l)
    ax.set_xlabel(f'HPA (z across {len(LINES)} lines)')
    ax.set_ylabel(f'AVITI24 (z across {len(LINES)} lines)')
    ax.text(0.03, 0.97, f'r = {pooled[0]:.2f}; median per-gene r = {per_gene.median():.2f}', transform=ax.transAxes, fontsize=5, va='top')
    ax.legend(fontsize=4.5, loc='lower right', markerscale=3, handletextpad=0.1)
    ax.set_title('Relative (across lines)', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'SuppFig2_B_relative')
    fig, ax = st.new_panel(2.2, 2.2)
    rng = np.random.default_rng(0)
    for i, l in enumerate(LINES):
        r = allr[l]
        ax.scatter(r.values, i + rng.uniform(-0.25, 0.25, len(r)), s=0.8, color='#c9c8c3', linewidths=0, rasterized=True)
        ax.scatter([r[HPA_NAME[l]]], [i], s=22, color=st.CELL_COLORS[l], edgecolors=st.INK, linewidths=0.5, zorder=3)
        rk = int(list(r.index).index(HPA_NAME[l]) + 1)
        lab = f'rank {rk}' + (f' (top: {r.index[0]}, an MCF-7 derivative)' if l == 'MCF7' and rk > 1 else '')
        ax.text(r[HPA_NAME[l]], i + 0.32, lab, fontsize=4.5, ha='right', color=st.INK_2)
    ax.set_yticks(range(len(LINES)))
    ax.set_yticklabels(LINES)
    ax.set_xlabel(f'r with {len(allr[LINES[0]]):,} HPA cell lines')
    ax.set_title('Identity matching', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'SuppFig2_C_identity')


if __name__ == '__main__':
    main()
