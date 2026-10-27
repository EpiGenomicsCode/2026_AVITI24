#!/usr/bin/env python
"""Figure 5: cell-cycle inference from multiomic profiles and its orthogonal validation.

A  PCA of S + G2/M genes (untreated cells), colored by cell-cycle position (cyclic color map), with the segment boundaries
   used in Figure 6 (positions 0.15, 0.5, 0.85) drawn as rays from the centroid and the direction of progression.
B  S and G2/M scores along the cell-cycle position.
C  DNA content (integrated nuclear DNA stain, relative to G1 cells of the same well) along the position:
   independent imaging readout of the RNA-derived ordering.
D  Periodic targets (cell-cycle position explains >= 3% of variance, median across lines): mean expression in 20 position bins (untreated cells), z-scored, k-means
   clustered on the concatenated profiles of all four cell lines; ordered by peak position.
Also writes per-target periodicity statistics (eta^2 across bins, peak position, cross-line profile correlation).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch
from scipy.stats import circmean
from sklearn.cluster import KMeans

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st

NB = 20

CLUSTER_MARKERS = [('CCND1', 'Line-specific'), ('MCM4', 'G1/S'), ('RRM2', 'Late S'), ('CDK1', 'G2'),
                   ('PLK1', 'Mitotic')]                # cluster names, each identified by one member gene
# genes named for the clusters in the Results; only these are labeled on the heatmap
RESULTS_GENES = {'MCM3', 'MCM4', 'PCNA', 'UNG', 'ATAD2', 'RRM2', 'TYMS', 'CDCA5', 'CDK1', 'HMGB2', 'MKI67', 'TACC3', 'UBE2C',
                 'PLK1', 'AURKA', 'TOP2A', 'TPX2', 'CCND1', 'YWHAZ'}


# cyclic, mid-lightness map: G1 teal -> S purple -> G2/M orange -> back to G1 (0 and 1 are the same color)
CC_CMAP = LinearSegmentedColormap.from_list('aviti_cc', [(0, '#1a9e8f'), (0.15, '#3f86c9'), (0.325, '#7b5ea7'), (0.5, '#c4499a'),
                                                        (0.675, '#e2703a'), (0.85, '#c9a227'), (1, '#1a9e8f')])
BOUNDS = [0.15, 0.5, 0.85]           # segment boundaries used in Fig. 6 (G1 >= 0.85 or < 0.15; S 0.15-0.5; G2/M 0.5-0.85)
SEG_MID = {'G1': 0.0, 'S': 0.325, 'G2/M': 0.675}


def angle_at(d, p, w=0.01):
    """Circular mean angle in the PC1-PC2 plane of the cells within w of cell-cycle position p."""
    dp = np.abs((d.cc_position.values - p + 0.5) % 1 - 0.5)
    m = dp < w
    return circmean(np.arctan2(d.PC2.values[m], d.PC1.values[m]), high=np.pi, low=-np.pi)


def ray_end(a, box, shrink=1.0):
    """Distance from the origin to the edge of box (x0, x1, y0, y1) along angle a."""
    x0, x1, y0, y1 = box
    c, s_ = np.cos(a), np.sin(a)
    t = [v / c for v in (x0, x1) if c != 0 and v / c > 0] + [v / s_ for v in (y0, y1) if s_ != 0 and v / s_ > 0]
    return shrink * min(t)


def panel_a(c, panel_dir):
    rng = np.random.default_rng(0)
    fig, axes = st.new_panel_grid(7.2, 1.75, 1, 4, gridspec_kw={'wspace': 0.12})
    halo = [pe.withStroke(linewidth=1.8, foreground='white')]
    # one axis box and scale for all four lines; equal axis scaling, because positions are angles in the (unscaled)
    # PC1-PC2 plane
    q = c.groupby('cell_line')[['PC1', 'PC2']]
    lo, hi = q.quantile(0.002).min().values, q.quantile(0.998).max().values
    pad = 0.1 * (hi - lo)
    box = (lo[0] - pad[0], hi[0] + pad[0], lo[1] - pad[1], hi[1] + pad[1])
    for i, cl in enumerate(st.CELL_LINES):
        ax = axes[0, i]
        d = c[c.cell_line == cl]      # rays and labels from all cells; points from a random subsample
        s = d.iloc[rng.choice(len(d), size=min(8000, len(d)), replace=False)]
        sc_ = ax.scatter(s.PC1, s.PC2, c=s.cc_position, cmap=CC_CMAP, vmin=0, vmax=1, s=0.6, linewidths=0, rasterized=True)
        for p in BOUNDS:
            a = angle_at(d, p)
            r = ray_end(a, box, 0.84)
            ax.plot([0, r * np.cos(a)], [0, r * np.sin(a)], color=st.INK, linewidth=0.6, linestyle=(0, (3, 2)), zorder=3)
            ax.text(r * np.cos(a), r * np.sin(a), f'{p:g}', fontsize=5, color=st.INK_2, path_effects=halo, zorder=4,
                    ha='left' if np.cos(a) > 0.3 else ('right' if np.cos(a) < -0.3 else 'center'),
                    va='bottom' if np.sin(a) > 0.3 else ('top' if np.sin(a) < -0.3 else 'center'))
        for seg, p in SEG_MID.items():
            a = angle_at(d, p)
            r = 0.55 * ray_end(a, box)
            ax.text(r * np.cos(a), r * np.sin(a), seg, fontsize=6.5, fontweight='bold', ha='center', va='center',
                    color=st.INK, path_effects=halo, zorder=5)
        # direction of progression: arc from G1 into S
        a0, a1 = angle_at(d, 0.06), angle_at(d, 0.24)
        r0, r1 = 0.3 * ray_end(a0, box), 0.3 * ray_end(a1, box)
        ax.add_patch(FancyArrowPatch((r0 * np.cos(a0), r0 * np.sin(a0)), (r1 * np.cos(a1), r1 * np.sin(a1)),
                                     connectionstyle=f"arc3,rad={-0.3 * np.sign(np.sin(a1 - a0))}", arrowstyle='-|>',
                                     mutation_scale=6, color=st.INK, linewidth=0.8, zorder=5, path_effects=halo))
        ax.plot(0, 0, marker='+', color=st.INK, markersize=4, markeredgewidth=0.8, zorder=5)
        ax.set_xlim(box[0], box[1])
        ax.set_ylim(box[2], box[3])
        ax.set_aspect('equal', adjustable='box')
        ax.set_title(cl, color=st.CELL_COLORS[cl], fontweight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel('PC1')
        if i == 0:
            ax.set_ylabel('PC2')
            ax.text(0, 1.28, 'Cell-cycle projection (S + G2/M genes, untreated cells)', transform=ax.transAxes, fontweight='bold')
        if i == 3:
            cax = ax.inset_axes([1.06, 0.0, 0.05, 1.0])
            cb = fig.colorbar(sc_, cax=cax, ticks=[0] + BOUNDS + [1])
            cb.ax.set_yticklabels(['0', '0.15', '0.5', '0.85', '1'])
            cb.ax.tick_params(labelsize=5, length=2)
            cb.set_label('Cell-cycle position', fontsize=5)
            for b in BOUNDS:
                cb.ax.axhline(b, color='white', linewidth=0.8)
            for seg, (lo_, hi_) in [('G1', (0, 0.15)), ('S', (0.15, 0.5)), ('G2/M', (0.5, 0.85)), ('G1', (0.85, 1))]:
                cb.ax.text(0.5, (lo_ + hi_) / 2, seg, fontsize=4.2, fontweight='bold', color='white', rotation=90,
                           ha='center', va='center', transform=cb.ax.transData)
    st.save_panel(fig, panel_dir, 'Fig5_A_projection')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--eta2_min', type=float, default=0.03, help='minimum median eta^2 (variance explained by position)')
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    ap.add_argument('--out_table', required=True)
    args = ap.parse_args()
    st.apply()

    feats = [l.strip() for l in open(args.features) if l.strip()]
    whole = [f for f in feats if '_Nuclear' not in f and '.CP' not in f and not f.startswith('GAPDH')]
    rna = [f for f in whole if not f.endswith('.B01')]
    prot = [f for f in whole if f.endswith('.B01')]
    c = pd.read_parquet(args.cells)
    c = c[c.time_min == 0].reset_index(drop=True)
    s = pd.read_parquet(args.store, columns=['run_id', 'Well', 'Cell'] + whole)
    c = c.merge(s, on=['run_id', 'Well', 'Cell'], how='left')
    X = np.nan_to_num(c[whole].to_numpy(np.float32))
    # log-normalize within modality
    for F in (rna, prot):
        ix = [whole.index(f) for f in F]
        lib = X[:, ix].sum(1, keepdims=True)
        X[:, ix] = np.log1p(X[:, ix] / np.maximum(lib, 1) * 1e3)
    c['bin'] = np.minimum((c.cc_position * NB).astype(int), NB - 1)

    prof, stats_rows = {}, []
    for cl in st.CELL_LINES:
        m = (c.cell_line == cl).values
        Xc = X[m] - pd.DataFrame(X[m]).groupby(c.loc[m, 'run_id'].values).transform('mean').values  # remove run offsets
        df = pd.DataFrame(Xc, columns=whole)
        b = c.loc[m, 'bin'].values
        means = df.groupby(b).mean()
        tot = ((df - df.mean()) ** 2).sum()
        betw = (means.sub(df.mean(), axis=1) ** 2).mul(pd.Series(b).value_counts().sort_index(), axis=0).sum()
        eta2 = betw / tot
        prof[cl] = means
        for f in whole:
            stats_rows.append({'cell_line': cl, 'feature': f, 'eta2': eta2[f], 'peak_position': (means[f].idxmax() + 0.5) / NB})
    st_df = pd.DataFrame(stats_rows)
    per = st_df.groupby('feature').eta2.median()
    periodic = per[per >= args.eta2_min].index.tolist()
    Z = {cl: (prof[cl][periodic] - prof[cl][periodic].mean()) / (prof[cl][periodic].std() + 1e-9) for cl in st.CELL_LINES}
    M = np.hstack([Z[cl].T.values for cl in st.CELL_LINES])
    km = KMeans(args.k, n_init=20, random_state=0).fit(M)
    # order clusters by peak position of the cluster mean (pooled lines)
    meanprof = np.mean([np.vstack([Z[cl].T.values[km.labels_ == k].mean(0) for k in range(args.k)]) for cl in st.CELL_LINES], axis=0)
    corder = np.argsort([np.argmax(p) for p in meanprof])
    remap = {old: new + 1 for new, old in enumerate(corder)}
    lab = np.array([remap[l] for l in km.labels_])
    peak = np.mean([Z[cl].T.values.argmax(1) for cl in st.CELL_LINES], axis=0)
    order = np.lexsort((peak, lab))
    # name each cluster by the cell-cycle stage of a member marker gene (Results, Fig. 5D)
    short = [st.short_name(f) for f in periodic]
    cname = {lab[short.index(g)]: name for g, name in CLUSTER_MARKERS}
    assert sorted(cname) == list(range(1, args.k + 1)), cname
    cross = []
    for f in periodic:
        P = np.vstack([Z[cl][f].values for cl in st.CELL_LINES])
        C = np.corrcoef(P)
        cross.append(C[np.triu_indices(4, 1)].mean())
    ptab = pd.DataFrame({'feature': periodic, 'cluster': lab, 'cluster_name': [cname[l] for l in lab], 'median_eta2': per[periodic].values,
                         'mean_cross_line_r': cross})
    st_df = st_df.merge(ptab, on='feature', how='left')
    st_df.to_csv(args.out_table, sep='\t', index=False)

    panel_a(c, args.panel_dir)
    xb = (np.arange(NB) + 0.5) / NB
    g = c.groupby(['cell_line', 'bin'])
    for j, (col, lab_, title, name) in enumerate([('S_score', 'S score', 'S-phase score', 'Fig5_B_S_score'),
                                                   ('G2M_score', 'G2/M score', 'G2/M score', 'Fig5_B_G2M_score'),
                                                   ('dna_content', 'DNA content (× G1)', 'DNA content (independent)', 'Fig5_C_dna_content')]):
        fig, ax = st.new_panel(1.75, 1.6) if j < 2 else st.new_panel(3.4, 1.6)
        for cl in st.CELL_LINES:
            if col == 'dna_content':
                q = g[col].quantile([0.25, 0.5, 0.75]).unstack().loc[cl]
                ax.fill_between(xb, q[0.25], q[0.75], color=st.CELL_COLORS[cl], alpha=0.12, linewidth=0)
                ax.plot(xb, q[0.5], color=st.CELL_COLORS[cl], linewidth=1.2, label=cl)
            else:
                ax.plot(xb, g[col].mean().loc[cl], color=st.CELL_COLORS[cl], linewidth=1.2, label=cl)
        ax.set_xlabel('Cell-cycle position')
        ax.set_ylabel(lab_)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.axhline(0 if col != 'dna_content' else 1, color=st.GRID, linewidth=0.6, zorder=0)
        if j == 2:
            ax.legend(fontsize=5, loc='upper left')
            ax.set_ylim(0.6, 2.6)
        st.save_panel(fig, args.panel_dir, name)
    # D: periodic heatmap, 4 cell lines side by side
    fig, axes = st.new_panel_grid(7.2, 4.6, 1, 4, gridspec_kw={'wspace': 0.5})
    for i, cl in enumerate(st.CELL_LINES):
        ax = axes[0, i]
        H = Z[cl].T.values[order]
        im = ax.imshow(H, aspect='auto', cmap=st.DIVERGING, vmin=-2, vmax=2, interpolation='nearest')
        ax.set_xticks([0, NB / 2 - 0.5, NB - 1])
        ax.set_xticklabels(['0', '0.5', '1'])
        ax.set_xlabel('Cell-cycle position')
        ax.set_title(cl, color=st.CELL_COLORS[cl], fontweight='bold', fontsize=6.5)
        ax.set_yticks([])
        ls = lab[order]
        for k in np.unique(ls):
            idx = np.where(ls == k)[0]
            if idx.min() > 0:
                ax.axhline(idx.min() - 0.5, color='white', linewidth=0.8)
            if i == 0:
                ax.text(-1.5, idx.mean(), cname[k].replace('Weakly ', 'Weakly\n'), ha='right', va='center', fontsize=6)
        if i == 0:
            ax.text(-0.15, 1.10, f'Periodic targets (n = {len(periodic)}; k-means on all lines)', transform=ax.transAxes,
                    fontweight='bold')
        if i == 3:
            cax = ax.inset_axes([1.45, 0.0, 0.08, 0.25])
            cb = fig.colorbar(im, cax=cax)
            cb.set_label('z-score', fontsize=5)
            cb.ax.tick_params(labelsize=5)
            names = np.array(periodic)[order]
            show = set(ptab.sort_values('median_eta2', ascending=False).groupby('cluster').head(2).feature)
            show = {f for f in show if st.short_name(f) in RESULTS_GENES}
            for k in np.unique(ls):
                idx = np.where(ls == k)[0]
                if len(idx) < 5:     # small cluster: one combined label
                    ax.text(NB - 0.3, idx.mean(), ', '.join(st.short_name(f) for f in names[idx]), fontsize=4.2,
                            va='center', ha='left')
                    continue
                for yy in idx:
                    if names[yy] in show:
                        ax.text(NB - 0.3, yy, st.short_name(names[yy]), fontsize=4.2, va='center', ha='left')
    st.save_panel(fig, args.panel_dir, 'Fig5_D_periodic_heatmaps')
    print(f'periodic targets: {len(periodic)} (RNA {sum(f in rna for f in periodic)}, protein {sum(f in prot for f in periodic)}); '
          f'cluster sizes {pd.Series(lab).value_counts().sort_index().to_dict()}; median cross-line r {np.median(cross):.2f}')
    print(ptab.sort_values(['cluster', 'median_eta2'], ascending=[True, False]).groupby('cluster').head(6).to_string())


if __name__ == '__main__':
    main()
