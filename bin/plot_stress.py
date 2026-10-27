#!/usr/bin/env python
"""Figure 2: replicate-aware H2O2 stress response.

A  log2 fold change (DESeq2, ~ run + time) for every target significant (FDR < alpha) in at least one
   cell line x time contrast; rows clustered (Ward), columns grouped by cell line.
B  Number of significantly increased / decreased targets per cell line and exposure time.
C  Trajectories of exemplar targets: model log2 fold change per cell line (lines) and per-run
   size-factor-normalized log2 fold change (points).
Also writes the target cluster assignments.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, leaves_list, linkage

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st

CONTRASTS = ['5_vs_0', '15_vs_0', '30_vs_0']


def per_run_lfc(sums, sf, features, cell_line, modality):
    s = sums[sums.cell_line == cell_line].copy()
    s.index = s.run_id + '_' + s.Well
    f = sf[(sf.cell_line == cell_line) & (sf.modality == modality)].set_index('well')['size_factor']
    s = s.loc[f.index]
    norm = s[features].div(f, axis=0)
    out = []
    for run, d in s.groupby('run_id'):
        base = norm.loc[d.index[d.time_min == 0]].iloc[0]
        for idx in d.index[d.time_min != 0]:
            lfc = np.log2((norm.loc[idx] + 0.5) / (base + 0.5))
            out.append(pd.DataFrame({'feature': features, 'lfc': lfc.values, 'run_id': run,
                                     'time_min': d.loc[idx, 'time_min']}))
    return pd.concat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--de', required=True)
    ap.add_argument('--sums', required=True)
    ap.add_argument('--size_factors', required=True)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--n_clusters', type=int, default=6)
    ap.add_argument('--exemplars', nargs='+', required=True, help='feature names for panel B')
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    ap.add_argument('--out_clusters', required=True)
    args = ap.parse_args()
    st.apply()

    de = pd.read_csv(args.de, sep='\t')
    de['col'] = de.cell_line + '|' + de.contrast
    sig = de.loc[de.padj < args.alpha, 'feature'].unique()
    M = de[de.feature.isin(sig)].pivot_table(index='feature', columns='col', values='log2FoldChange')
    P = de[de.feature.isin(sig)].pivot_table(index='feature', columns='col', values='padj')
    cols = [f'{c}|{k}' for c in st.CELL_LINES for k in CONTRASTS]
    M, P = M[cols].fillna(0), P[cols].fillna(1)
    Z = linkage(M.values, method='ward')
    clusters = fcluster(Z, args.n_clusters, 'maxclust')
    order = leaves_list(Z)
    M, P, clusters = M.iloc[order], P.iloc[order], clusters[order]
    # renumber clusters top-to-bottom
    remap = {c: i + 1 for i, c in enumerate(pd.unique(clusters))}
    clusters = np.array([remap[c] for c in clusters])
    pd.DataFrame({'feature': M.index, 'cluster': clusters}).merge(
        de[['feature', 'target', 'modality']].drop_duplicates(), on='feature').to_csv(args.out_clusters, sep='\t', index=False)

    # --- A: heatmap
    fig, ax = st.new_panel(2.3, 6.4)
    lim = 1.5
    im = ax.imshow(M.values, aspect='auto', cmap=st.DIVERGING, vmin=-lim, vmax=lim, interpolation='nearest')
    yy, xx = np.where(P.values < args.alpha)
    ax.scatter(xx, yy, s=0.6, c=st.INK, marker='.', linewidths=0)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.split('|')[1].split('_')[0] + '′' for c in cols], fontsize=5)
    for i, cl in enumerate(st.CELL_LINES):
        ax.text(i * 3 + 1, -0.012 * len(M), cl, ha='center', va='bottom', fontsize=6, color=st.CELL_COLORS[cl], fontweight='bold')
        if i:
            ax.axvline(i * 3 - 0.5, color='white', linewidth=1.5)
    ax.set_yticks([])
    # cluster bands and labels
    for c in np.unique(clusters):
        idx = np.where(clusters == c)[0]
        ax.plot([-1.2, -1.2], [idx.min() - 0.4, idx.max() + 0.4], color=st.INK_2, linewidth=1.2, clip_on=False)
        ax.text(-1.6, idx.mean(), str(c), ha='right', va='center', fontsize=6)
        if c > 1:
            ax.axhline(idx.min() - 0.5, color='white', linewidth=0.8)
    lab = set(args.exemplars) | set(de.loc[(de.padj < 1e-6), 'feature'])
    rows = [i for i, f in enumerate(M.index) if f in lab]
    for i in rows:
        ax.text(len(cols) - 0.3, i, st.short_name(M.index[i]), fontsize=4.2, va='center', ha='left', color=st.INK_2)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_title(f'H₂O₂ response (n = {len(M)} targets, FDR < {args.alpha})', loc='left', fontweight='bold', pad=14)
    cax = ax.inset_axes([0.15, -0.075, 0.6, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[-lim, 0, lim])
    cb.set_label('log₂ fold change vs 0 min', fontsize=5)
    cb.ax.tick_params(labelsize=5, length=2)
    st.save_panel(fig, args.panel_dir, 'Fig2_A_heatmap')

    # --- B: exemplar trajectories
    sums = pd.read_csv(args.sums, sep='\t')
    sf = pd.read_csv(args.size_factors, sep='\t')
    for k, feat in enumerate(args.exemplars[:9]):
        fig, ax = st.new_panel(1.45, 1.25)
        mod = 'protein' if feat.endswith('.B01') else 'RNA'
        for cl in st.CELL_LINES:
            d = de[(de.feature == feat) & (de.cell_line == cl)]
            t = [0] + [int(c.split('_')[0]) for c in d.contrast]
            y = [0] + list(d.log2FoldChange)
            o = np.argsort(t)
            ax.plot(np.array(t)[o], np.array(y)[o], color=st.CELL_COLORS[cl], linewidth=1.2, label=cl)
            pr = per_run_lfc(sums, sf, [feat], cl, mod)
            ax.scatter(pr.time_min, pr.lfc, s=6, color=st.CELL_COLORS[cl], edgecolors='white', linewidths=0.3, zorder=3)
        ax.axhline(0, color=st.GRID, linewidth=0.6, zorder=0)
        ax.set_xticks([0, 5, 15, 30])
        name = feat.rsplit('.', 1)[0]
        ax.set_title(st.short_name(feat) if mod == 'protein' else f'$\\it{{{name}}}$', fontsize=6.5)
        ax.set_ylabel('log₂ FC')
        ax.set_xlabel('min H₂O₂')
        st.save_panel(fig, args.panel_dir, f'Fig2_C_{name}')
    # legend shared by the exemplar panels
    fig, ax = st.new_panel(1.45, 0.6)
    hl = [plt.Line2D([], [], color=st.CELL_COLORS[cl], linewidth=1.2) for cl in st.CELL_LINES]
    hl += [plt.Line2D([], [], color=st.INK_2, linestyle='', marker='o', markersize=2.5)]
    ax.legend(hl, st.CELL_LINES + ['individual runs'], fontsize=5, loc='center', ncol=2, handlelength=1.2,
              title='Line: model estimate', title_fontsize=5, frameon=False)
    ax.axis('off')
    st.save_panel(fig, args.panel_dir, 'Fig2_C_legend')

    # --- C: counts of significant targets
    fig, ax = st.new_panel(7.2, 1.8)
    width = 0.8
    xt, xl = [], []
    for i, cl in enumerate(st.CELL_LINES):
        for j, c in enumerate(CONTRASTS):
            x = i * 4 + j
            d = de[(de.cell_line == cl) & (de.contrast == c) & (de.padj < args.alpha)]
            for mod, hatch in [('RNA', None), ('protein', '////')]:
                up = ((d.modality == mod) & (d.log2FoldChange > 0)).sum()
                dn = ((d.modality == mod) & (d.log2FoldChange < 0)).sum()
                base_up = 0 if mod == 'RNA' else ((d.modality == 'RNA') & (d.log2FoldChange > 0)).sum()
                base_dn = 0 if mod == 'RNA' else ((d.modality == 'RNA') & (d.log2FoldChange < 0)).sum()
                ax.bar(x, up, width, bottom=base_up, color='#e34948', hatch=hatch, edgecolor='white', linewidth=0.3)
                ax.bar(x, -dn, width, bottom=-base_dn, color='#2a78d6', hatch=hatch, edgecolor='white', linewidth=0.3)
            xt.append(x)
            xl.append(c.split('_')[0] + '′')
        ax.text(i * 4 + 1, 1.02, cl, transform=ax.get_xaxis_transform(), ha='center', fontsize=6,
                color=st.CELL_COLORS[cl], fontweight='bold')
    ax.axhline(0, color=st.INK_2, linewidth=0.6)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, fontsize=5.5)
    ax.set_ylabel('Significant targets\n(↓ decreased · ↑ increased)')
    ax.legend([plt.Rectangle((0, 0), 1, 1, color='#e34948'), plt.Rectangle((0, 0), 1, 1, color='#2a78d6'),
               plt.Rectangle((0, 0), 1, 1, facecolor='#9a9993', hatch='////', edgecolor='white')],
              ['increased', 'decreased', 'protein (hatched)'], ncol=3, loc='lower right', bbox_to_anchor=(1.0, 1.06), fontsize=5.5)
    ax.set_title('Significant targets per cell line and exposure time', loc='left', fontweight='bold', pad=12)
    st.save_panel(fig, args.panel_dir, 'Fig2_B_significant_counts')
    print(f"targets in heatmap: {len(M)}; cluster sizes: {pd.Series(clusters).value_counts().sort_index().to_dict()}")


if __name__ == '__main__':
    main()
