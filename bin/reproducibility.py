#!/usr/bin/env python
"""Figure 1 data panels: technical reproducibility and multimodal concordance.

C  Replicate-run concordance (R0418 vs R0421) of per-well mean RNA and protein counts, untreated cells.
D  Pearson correlation between all untreated wells of the panel-v2 runs (log2 CPM of RNA counts), hierarchically
   clustered: wells group by cell line across five runs and two chemistry periods. Identity of the panel-v1 run
   (R0927) wells is verified separately by run-centered correlation to the v2 cell-line centroids (table).
E  Replicate-run R^2 for every cell line x exposure time, per modality.
F  RNA-protein concordance for the 18 targets measured by both a probe set and an antibody:
   per-target z-scores across the four cell lines.
G  Per-target RNA-protein correlation across the four cell lines.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st
import targets as tg

PAIRS = {'AKT1': 'AKT1', 'CDK1': 'CDK1', 'CDK2': 'CDK2', 'cFOS': 'FOS', 'Chk1': 'CHEK1', 'cMyc': 'MYC',
         'ERK1_ERK2': 'MAPK3', 'HSP70': 'HSPA1A', 'JNK1_JNK2_JNK3': 'MAPK8', 'JunD': 'JUND', 'MEK1': 'MAP2K1',
         'p38': 'MAPK14', 'p53': 'TP53', 'PAK1': 'PAK1', 'Plk1': 'PLK1', 'Rb': 'RB1', 'Smad2': 'SMAD2', 'TAK1': 'MAP3K7'}
RUN_COLORS = {'R0927': '#d9d8d3', 'R0418': '#b4b3ad', 'R0421': '#8f8e88', 'R0716A': '#5c5b57', 'R0819A': '#262624'}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--means', required=True)
    ap.add_argument('--sums', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    ap.add_argument('--out_table', required=True)
    args = ap.parse_args()
    st.apply()

    feats = tg.target_level([l.strip() for l in open(args.features) if l.strip()])
    whole = [f for f in feats if '_Nuclear' not in f and '.CP' not in f]
    prot = [f for f in whole if f.endswith('.B01')]
    rna = [f for f in whole if not f.endswith('.B01')]
    wm = pd.read_csv(args.means, sep='\t')
    ws = pd.read_csv(args.sums, sep='\t')
    lg = lambda v: np.log10(v + 1e-3)

    def well(run, cl, t, F):
        return wm[(wm.run_id == run) & (wm.cell_line == cl) & (wm.time_min == t) & (wm.use == 'main')][F].iloc[0].astype(float)

    rows = []
    for cl in st.CELL_LINES:
        for t in [0, 5, 15]:
            for mod, F in [('RNA', rna), ('protein', prot)]:
                a, b = lg(well('R0418', cl, t, F)), lg(well('R0421', cl, t, F))
                rows.append({'cell_line': cl, 'time_min': t, 'modality': mod, 'n_targets': len(F),
                             'r2': pearsonr(a, b)[0] ** 2})
    rep = pd.DataFrame(rows)

    # C: replicate scatter, untreated (four cell lines in a 2 x 2 grid)
    fig, axes = st.new_panel_grid(3.4, 3.4, 2, 2, gridspec_kw={'wspace': 0.35, 'hspace': 0.55})
    for i, cl in enumerate(st.CELL_LINES):
        ax = axes[i // 2, i % 2]
        for mod, F, mk, al in [('RNA', rna, 'o', 0.45), ('protein', prot, '^', 0.95)]:
            a, b = lg(well('R0418', cl, 0, F)), lg(well('R0421', cl, 0, F))
            ax.scatter(a, b, s=5 if mod == 'RNA' else 9, marker=mk, color=st.CELL_COLORS[cl], alpha=al,
                       edgecolors='white' if mod == 'protein' else 'none', linewidths=0.3, label=mod)
        lims = [-3.2, 1.6]
        ax.plot(lims, lims, color=st.GRID, linewidth=0.6, zorder=0)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        r = rep[(rep.cell_line == cl) & (rep.time_min == 0)].set_index('modality').r2
        ax.text(0.04, 0.96, f"RNA R² = {r['RNA']:.3f}\nprotein R² = {r['protein']:.3f}", transform=ax.transAxes,
                va='top', fontsize=5.2, color=st.INK_2)
        ax.set_title(cl, color=st.CELL_COLORS[cl], fontweight='bold')
        if i >= 2:
            ax.set_xlabel('R0418 log₁₀ counts/cell')
        if i % 2 == 0:
            ax.set_ylabel('R0421 log₁₀ counts/cell')
        if i == 0:
            ax.text(-0.45, 1.25, 'Replicate runs, untreated cells', transform=ax.transAxes, fontweight='bold')
        if i == 3:
            ax.legend(loc='lower right', fontsize=5, markerscale=1.2, handletextpad=0.2)
    st.save_panel(fig, args.panel_dir, 'Fig1_C_replicate_scatter')

    # D: well-well correlation, untreated wells, all runs
    fig, ax = st.new_panel(4.6, 3.2)
    u = ws[(ws.time_min == 0) & ws.cell_line.isin(st.CELL_LINES) & (ws.run_id != 'R0927')].copy()
    u = u.reset_index(drop=True)
    cpm = np.log2(u[rna].div(u[rna].sum(1), axis=0) * 1e6 + 1)
    C = np.corrcoef(cpm.values)
    # pairwise well correlations, classified by run and cell line (Results: replicate wells vs runs vs lines)
    iu = np.triu_indices(len(u), 1)
    pw = pd.DataFrame({'run_a': u.run_id.values[iu[0]], 'well_a': u.Well.values[iu[0]], 'cell_line_a': u.cell_line.values[iu[0]],
                       'run_b': u.run_id.values[iu[1]], 'well_b': u.Well.values[iu[1]], 'cell_line_b': u.cell_line.values[iu[1]],
                       'pearson_r': C[iu]})
    pw['comparison'] = (pd.Series(np.where(pw.run_a == pw.run_b, 'same run', 'different runs')) + ', '
                        + pd.Series(np.where(pw.cell_line_a == pw.cell_line_b, 'same cell line', 'different cell lines')))
    pw.to_csv(args.out_table.replace('.tsv', '_well_correlation.tsv'), sep='\t', index=False)
    pws = pw.groupby('comparison').pearson_r.agg(['count', 'min', 'median', 'max']).reset_index()
    pws.to_csv(args.out_table.replace('.tsv', '_well_correlation_summary.tsv'), sep='\t', index=False)
    print(pws.round(4).to_string(index=False))
    o = leaves_list(linkage(cpm.values, 'average', metric='correlation'))
    u, C = u.iloc[o].reset_index(drop=True), C[np.ix_(o, o)]
    im = ax.imshow(C, cmap='seismic', vmin=np.percentile(C, 2), vmax=1, interpolation='nearest')
    n = len(u)
    for j, r in u.iterrows():
        ax.add_patch(plt.Rectangle((j - 0.5, -2.6), 1, 1.0, color=st.CELL_COLORS[r.cell_line], clip_on=False))
        ax.add_patch(plt.Rectangle((j - 0.5, -1.5), 1, 1.0, color=RUN_COLORS[r.run_id], clip_on=False))
    ax.text(-1, -2.1, 'cell line', ha='right', va='center', fontsize=5)
    ax.text(-1, -1.0, 'run', ha='right', va='center', fontsize=5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -2.7)
    ax.set_title(f'RNA profiles of untreated wells (n = {n}, {u.run_id.nunique()} runs)', loc='left', fontweight='bold', pad=8)
    cax = ax.inset_axes([1.02, 0.55, 0.025, 0.4])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label('Pearson r (log₂ CPM)', fontsize=5)
    cb.ax.tick_params(labelsize=5)
    hl = [plt.Rectangle((0, 0), 1, 1, color=st.CELL_COLORS[c]) for c in st.CELL_LINES]
    runs = [r for r in RUN_COLORS if r != 'R0927']
    hl += [plt.Rectangle((0, 0), 1, 1, color=RUN_COLORS[r]) for r in runs]
    ax.legend(hl, st.CELL_LINES + runs, fontsize=4.8, loc='lower left',
              bbox_to_anchor=(1.01, -0.05), ncol=2, handlelength=1, columnspacing=0.6)
    st.save_panel(fig, args.panel_dir, 'Fig1_D_well_correlation')

    # E: replicate R^2 summary
    fig, ax = st.new_panel(1.6, 2.4)
    for k, (mod, mk) in enumerate([('RNA', 'o'), ('protein', '^')]):
        for cl in st.CELL_LINES:
            d = rep[(rep.modality == mod) & (rep.cell_line == cl)]
            ax.plot(np.arange(3) + 4 * k, d.r2, marker=mk, color=st.CELL_COLORS[cl], linewidth=0.8, markersize=3.5)
    ax.set_xticks([0, 1, 2, 4, 5, 6])
    ax.set_xticklabels(['0', '5', '15'] * 2, fontsize=5)
    ax.text(1, -0.14, 'RNA (min)', transform=ax.get_xaxis_transform(), ha='center', fontsize=5.5)
    ax.text(5, -0.14, 'protein (min)', transform=ax.get_xaxis_transform(), ha='center', fontsize=5.5)
    ax.set_ylabel('Replicate-run R²')
    ax.set_ylim(0.75, 1.0)
    ax.set_title('Replicate runs,\nall conditions', loc='left', fontweight='bold', pad=8)
    st.save_panel(fig, args.panel_dir, 'Fig1_E_replicate_r2')

    # F: RNA-protein concordance
    b = ws[(ws.time_min == 0) & (ws.run_id.isin(['R0418', 'R0421'])) & (ws.use == 'main')].copy()
    b[prot] = b[prot].div(b[prot].sum(1), axis=0) * 1e6   # normalize within modality (CPM)
    b[rna] = b[rna].div(b[rna].sum(1), axis=0) * 1e6
    base = b.groupby('cell_line')[whole].mean()
    rows_f = []
    for p_, r_ in PAIRS.items():
        pv, rv = np.log2(base[f'{p_}.B01'] + 1), np.log2(base[[c for c in rna if c.split('.')[0] == r_][0]] + 1)
        z = lambda v: (v - v.mean()) / v.std(ddof=0)
        for cl in st.CELL_LINES:
            rows_f.append({'protein': p_, 'rna': r_, 'cell_line': cl, 'z_protein': z(pv)[cl], 'z_rna': z(rv)[cl]})
    fr = pd.DataFrame(rows_f)
    fig, ax = st.new_panel(3.2, 2.2)
    for cl in st.CELL_LINES:
        d = fr[fr.cell_line == cl]
        ax.scatter(d.z_rna, d.z_protein, s=12, color=st.CELL_COLORS[cl], edgecolors='white', linewidths=0.3, label=cl)
    r, p = pearsonr(fr.z_rna, fr.z_protein)
    ax.axhline(0, color=st.GRID, linewidth=0.6, zorder=0)
    ax.axvline(0, color=st.GRID, linewidth=0.6, zorder=0)
    ax.text(0.03, 0.95, f'r = {r:.2f}, P = {p:.1e}\n{len(PAIRS)} targets × 4 cell lines', transform=ax.transAxes, va='top', fontsize=5.5)
    ax.set_xlabel('RNA, log₂ CPM (z-score across cell lines)')
    ax.set_ylabel('Protein, log₂ CPM (z-score)')
    ax.legend(fontsize=5, loc='upper left', bbox_to_anchor=(1.0, 1.0), handletextpad=0.1)
    ax.set_title('RNA-protein concordance', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig1_F_rna_protein_scatter')
    # G: per-target correlation
    fig, ax = st.new_panel(3.2, 2.2)
    per = fr.groupby('protein').apply(lambda d: pearsonr(d.z_rna, d.z_protein)[0], include_groups=False).sort_values()
    ax.barh(range(len(per)), per.values, color=['#9a9993' if v < 0 else '#52514e' for v in per.values], height=0.7)
    ax.set_yticks(range(len(per)))
    ax.set_yticklabels([f'{k} / {PAIRS[k]}' for k in per.index], fontsize=4.5)
    ax.axvline(0, color=st.INK_2, linewidth=0.6)
    ax.set_xlabel('Per-target r across cell lines')
    ax.set_xlim(-1, 1)
    ax.set_title('Per-target RNA-protein correlation', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig1_G_per_target_r')

    # identity check for panel-v1 run wells: run-centered correlation with v2 centroids
    allw = ws[ws.cell_line.isin(st.CELL_LINES + ['Mix-2', 'Mix-3'])].reset_index(drop=True)
    L = np.log2(allw[rna].div(allw[rna].sum(1), axis=0) * 1e6 + 1)
    ref = L[allw.run_id.isin(['R0418', 'R0421']) & (allw.time_min == 0)].groupby(allw.cell_line).mean()
    refc = ref - ref.mean()
    v1 = allw.run_id == 'R0927'
    cen = L[v1] - L[v1 & allw.cell_line.isin(st.CELL_LINES)].mean()
    ident = pd.DataFrame({cl: cen.apply(lambda r: np.corrcoef(r, refc.loc[cl])[0, 1], axis=1) for cl in ref.index})
    ident.insert(0, 'well', (allw.loc[v1, 'Well'] + ' ' + allw.loc[v1, 'cell_line'] + ' ' + allw.loc[v1, 'time_min'].astype(str) + 'min').values)
    ident.round(3).to_csv(args.out_table.replace('.tsv', '_R0927_identity.tsv'), sep='\t', index=False)
    rep.to_csv(args.out_table, sep='\t', index=False)
    fr.to_csv(args.out_table.replace('.tsv', '_rna_protein.tsv'), sep='\t', index=False)
    print(rep.groupby('modality').r2.describe().round(3))
    print(f'RNA-protein pooled r = {r:.3f} (P = {p:.2e}); per-target median r = {per.median():.2f}')


if __name__ == '__main__':
    main()
