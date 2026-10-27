#!/usr/bin/env python
"""Figure 6: coupling of the acute H2O2 response to cell-cycle state.

Cells are assigned to cell-cycle segments from their position (G1: >= 0.85 or < 0.15; S: 0.15-0.5; G2/M: 0.5-0.85,
defined from the S and G2/M score and DNA-content profiles). For every well x segment, counts are summed and
differential abundance is tested within each segment (PyDESeq2, ~ run + time, per cell line and modality).
Phase dependence of each target's response is tested with Cochran's Q across the three segment estimates
(df = 2), BH-adjusted per cell line x contrast. Segment occupancy per well is also reported.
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
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st
import targets as tg

logging.getLogger('pydeseq2').setLevel(logging.ERROR)
SEGMENTS = ['G1', 'S', 'G2/M']
SEG_COLORS = {'G1': '#1a9e8f', 'S': '#7b5ea7', 'G2/M': '#262624'}   # distinct in hue and lightness
SEG_MARKERS = {'G1': 'o', 'S': 's', 'G2/M': '^'}


def segment(pos):
    return np.where((pos >= 0.85) | (pos < 0.15), 'G1', np.where(pos < 0.5, 'S', 'G2/M'))


def deseq(counts, meta):
    meta = meta.copy()
    meta['time'] = 't' + meta['time_min'].astype(str)
    dds = DeseqDataSet(counts=counts, metadata=meta[['run', 'time']], design_factors=['run', 'time'],
                       ref_level=['time', 't0'], refit_cooks=True, inference=DefaultInference(n_cpus=8), quiet=True)
    dds.deseq2()
    out = []
    for t in sorted(meta.time_min.unique()):
        if t:
            ds = DeseqStats(dds, contrast=['time', f't{t}', 't0'], inference=DefaultInference(n_cpus=8), quiet=True)
            ds.summary()
            r = ds.results_df.rename_axis('feature').reset_index()
            r['contrast'] = f'{t}_vs_0'
            out.append(r)
    return pd.concat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--de', required=True, help='whole-cell DE table, used to select responsive targets')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    ap.add_argument('--out_table', required=True)
    args = ap.parse_args()
    st.apply()

    feats = [l.strip() for l in open(args.features) if l.strip()]
    whole = tg.target_level([f for f in feats if '_Nuclear' not in f and '.CP' not in f])
    c = pd.read_parquet(args.cells)
    c['segment'] = segment(c.cc_position.values)
    s = tg.collapse(pd.read_parquet(args.store, columns=['run_id', 'Well', 'Cell'] + tg.probe_level(whole)))
    c = c.merge(s, on=['run_id', 'Well', 'Cell'], how='left')
    c[whole] = c[whole].fillna(0)

    occ = c.groupby(['cell_line', 'run_id', 'Well', 'time_min']).segment.value_counts(normalize=True).rename('fraction').reset_index()
    sums = c.groupby(['cell_line', 'run_id', 'Well', 'time_min', 'segment'])[whole].sum().reset_index()

    res = []
    for cl in st.CELL_LINES:
        for seg in SEGMENTS:
            d = sums[(sums.cell_line == cl) & (sums.segment == seg)].copy()
            d.index = d.run_id + '_' + d.Well
            meta = d[['run_id', 'time_min']].rename(columns={'run_id': 'run'})
            for mod in ['RNA', 'protein']:
                F = [f for f in whole if f.endswith('.B01') == (mod == 'protein')]
                counts = d[F].round().astype(int)
                counts = counts.loc[:, counts.sum() > 0]
                r = deseq(counts, meta)
                r['cell_line'], r['segment'], r['modality'] = cl, seg, mod
                res.append(r)
        print(f'{cl}: segment-resolved DE done', flush=True)
    res = pd.concat(res, ignore_index=True)

    # Cochran's Q heterogeneity across segments
    w = res.pivot_table(index=['cell_line', 'contrast', 'feature'], columns='segment', values=['log2FoldChange', 'lfcSE'])
    b = w['log2FoldChange'][SEGMENTS].values
    se = w['lfcSE'][SEGMENTS].values
    wt = 1 / se ** 2
    bbar = (wt * b).sum(1) / wt.sum(1)
    Q = (wt * (b - bbar[:, None]) ** 2).sum(1)
    het = pd.DataFrame({'Q': Q, 'p_het': stats.chi2.sf(Q, 2), 'pooled_lfc': bbar}, index=w.index).reset_index()
    for k, sg in enumerate(SEGMENTS):
        het[f'lfc_{sg}'] = b[:, k]
        het[f'se_{sg}'] = se[:, k]
    het = het.dropna(subset=['Q'])
    het['padj_het'] = het.groupby(['cell_line', 'contrast']).p_het.transform(lambda p: multipletests(p, method='fdr_bh')[1])
    de = pd.read_csv(args.de, sep='\t')
    resp = de[de.padj < args.alpha][['cell_line', 'contrast', 'feature']].assign(responsive=True)
    het = het.merge(resp, on=['cell_line', 'contrast', 'feature'], how='left').fillna({'responsive': False})
    het['target'] = het.feature.str.rsplit('.', n=1).str[0]
    res.to_csv(args.out_table.replace('.tsv', '_segment_de.tsv'), sep='\t', index=False)
    het.to_csv(args.out_table, sep='\t', index=False)
    occ.to_csv(args.out_table.replace('.tsv', '_occupancy.tsv'), sep='\t', index=False)

    # ---------------- figure
    # A: occupancy per segment vs time, per cell line (per-run points)
    fig, axes = st.new_panel_grid(7.2, 1.7, 1, 4, gridspec_kw={'wspace': 0.5})
    for i, cl in enumerate(st.CELL_LINES):
        ax = axes[0, i]
        o = occ[occ.cell_line == cl]
        for seg in SEGMENTS:
            d = o[o.segment == seg]
            ax.scatter(d.time_min, d.fraction, s=8, color=SEG_COLORS[seg], marker=SEG_MARKERS[seg], edgecolors='white', linewidths=0.3,
                       zorder=3)
            m = d.groupby('time_min').fraction.mean()
            ax.plot(m.index, m.values, color=SEG_COLORS[seg], linewidth=1.2)
        ax.set_xticks([0, 5, 15, 30])
        ax.set_ylim(0, 0.6)
        ax.set_title(cl, color=st.CELL_COLORS[cl], fontweight='bold')
        ax.set_xlabel('min H₂O₂')
        if i == 0:
            ax.set_ylabel('Fraction of cells')
            ax.text(-0.35, 1.25, 'Cell-cycle phase occupancy', transform=ax.transAxes, fontweight='bold')
        if i == 3:
            hl = [plt.Line2D([], [], color=SEG_COLORS[g], marker=SEG_MARKERS[g], markersize=3, linewidth=1.2) for g in SEGMENTS]
            ax.legend(hl, SEGMENTS, fontsize=5, loc='upper right', handlelength=1.5)
    st.save_panel(fig, args.panel_dir, 'Fig6_A_occupancy')
    # B: segment-resolved LFC for responsive targets (heatmap), 15 and 30 min
    for j, ct in enumerate(['15_vs_0', '30_vs_0']):
        h = het[(het.contrast == ct) & het.responsive]
        if ct == '30_vs_0':  # single-run contrast: show targets responsive at 30 min in any line
            feats30 = de[(de.contrast == ct) & (de.padj < args.alpha)].feature.unique()
            h = het[(het.contrast == ct) & het.feature.isin(feats30)]
        tops = h.sort_values('p_het').drop_duplicates('feature').feature.tolist()[:25]
        fig, ax = st.new_panel(3.4, 0.6 + 0.1 * len(tops))
        cols = [(cl, sg) for cl in st.CELL_LINES for sg in SEGMENTS]
        H = np.full((len(tops), len(cols)), np.nan)
        hh = het[het.contrast == ct].set_index(['feature', 'cell_line'])
        for r_, f in enumerate(tops):
            for k, (cl, sg) in enumerate(cols):
                if (f, cl) in hh.index:
                    H[r_, k] = hh.loc[(f, cl), f'lfc_{sg}']
        im = ax.imshow(H, aspect='auto', cmap=st.DIVERGING, vmin=-1.5, vmax=1.5, interpolation='nearest')
        ax.set_yticks(range(len(tops)))
        ax.set_yticklabels([st.short_name(f) for f in tops], fontsize=4.5)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([sg for _, sg in cols], fontsize=4.2, rotation=90)
        for i_, cl in enumerate(st.CELL_LINES):
            ax.text(3 * i_ + 1, 1.01, cl, transform=ax.get_xaxis_transform(), ha='center', va='bottom', fontsize=5.5,
                    color=st.CELL_COLORS[cl], fontweight='bold')
            if i_:
                ax.axvline(3 * i_ - 0.5, color='white', linewidth=1.5)
        ax.set_title(f"Phase-resolved response, {ct.split('_')[0]} min", loc='left', fontweight='bold', pad=12)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.08)
        cb.set_label('log₂ FC', fontsize=5)
        cb.ax.tick_params(labelsize=5)
        st.save_panel(fig, args.panel_dir, f"Fig6_{'B' if j == 0 else 'C'}_segment_heatmap_{ct.split('_')[0]}min")
    # D: immediate-early fold change across the cell cycle (10 position bins, 30 min, run R0927; bootstrap 95% CI)
    fig, ax = st.new_panel(2.9, 2.3)
    ieg = [f for f in ['FOS.B04', 'JUN.B02', 'DDIT3.B07', 'DUSP1.B03', 'NR4A1.B07'] if f in whole]
    rna_f = [f for f in whole if not f.endswith('.B01')]
    lib = c[rna_f].sum(1).clip(lower=1)
    c['ieg_score'] = c[ieg].sum(1) / lib * 1e4
    c['pbin'] = np.minimum((c.cc_position * 10).astype(int), 9)
    rng = np.random.default_rng(0)
    prof_rows = []
    for cl in st.CELL_LINES:
        d = c[(c.cell_line == cl) & (c.run_id == 'R0927')]
        est, lo, hi = [], [], []
        for b in range(10):
            x0 = d[(d.time_min == 0) & (d.pbin == b)].ieg_score.values
            x1 = d[(d.time_min == 30) & (d.pbin == b)].ieg_score.values
            e = np.log2(x1.mean() / x0.mean())
            bs = [np.log2(rng.choice(x1, len(x1)).mean() / rng.choice(x0, len(x0)).mean()) for _ in range(200)]
            est.append(e)
            lo.append(np.percentile(bs, 2.5))
            hi.append(np.percentile(bs, 97.5))
            prof_rows.append({'cell_line': cl, 'bin': b, 'lfc': e, 'ci_lo': lo[-1], 'ci_hi': hi[-1]})
        xb = (np.arange(10) + 0.5) / 10
        ax.fill_between(xb, lo, hi, color=st.CELL_COLORS[cl], alpha=0.15, linewidth=0)
        ax.plot(xb, est, color=st.CELL_COLORS[cl], linewidth=1.2, marker='o', markersize=2.5, label=cl)
    for x0_, x1_, lab_ in [(0, 0.15, 'G1'), (0.15, 0.5, 'S'), (0.5, 0.85, 'G2/M'), (0.85, 1, 'G1')]:
        ax.text((x0_ + x1_) / 2, 1.01, lab_, transform=ax.get_xaxis_transform(), ha='center', fontsize=5, color=st.INK_2)
    ax.axhline(0, color=st.GRID, linewidth=0.6)
    ax.set_xlabel('Cell-cycle position')
    ax.set_ylabel('IEG score log₂ FC, 30 vs 0 min')
    ax.legend(fontsize=5, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    ax.set_title('Immediate-early induction across the cycle', loc='left', fontweight='bold', pad=10)
    pd.DataFrame(prof_rows).to_csv(args.out_table.replace('.tsv', '_ieg_by_position.tsv'), sep='\t', index=False)
    st.save_panel(fig, args.panel_dir, 'Fig6_E_ieg_by_position')
    fig, ax = st.new_panel(2.6, 2.3)
    for cl in st.CELL_LINES:
        d = het[(het.cell_line == cl) & (het.contrast == '15_vs_0') & het.responsive]
        ax.scatter(d['lfc_G1'], d['lfc_G2/M'], s=8, color=st.CELL_COLORS[cl], edgecolors='white', linewidths=0.3, label=cl)
    lim = [-2.5, 1.5]
    ax.plot(lim, lim, color=st.GRID, linewidth=0.6, zorder=0)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    d = het[(het.contrast == '15_vs_0') & het.responsive]
    r, p = stats.pearsonr(d['lfc_G1'], d['lfc_G2/M'])
    ax.text(0.03, 0.95, f'r = {r:.2f}', transform=ax.transAxes, va='top', fontsize=5.5)
    ax.set_xlabel('log₂ FC in G1 cells (15 min)')
    ax.set_ylabel('log₂ FC in G2/M cells (15 min)')
    ax.legend(fontsize=5, loc='lower right', handletextpad=0.2)
    ax.set_title('G1 vs G2/M response (15 min),\nresponsive targets', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig6_D_G1_vs_G2M')
    print(het[het.responsive & (het.padj_het < args.alpha)].sort_values('p_het').head(20)[
        ['cell_line', 'contrast', 'target', 'lfc_G1', 'lfc_S', 'lfc_G2/M', 'padj_het']].round(3).to_string())


if __name__ == '__main__':
    main()
