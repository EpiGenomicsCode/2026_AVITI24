#!/usr/bin/env python
"""Supplementary Figure 1: per-well cell counts before/after QC, nucleus segmentation failure, total RNA counts."""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st

RUN_ORDER = ['R0927', 'R0418', 'R0421', 'R0716A', 'R0819A']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--summary', required=True)
    ap.add_argument('--qc_dir', required=True)
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    args = ap.parse_args()
    st.apply()
    s = pd.read_csv(args.summary, sep='\t')
    s['run_id'] = pd.Categorical(s['run_id'], RUN_ORDER, ordered=True)
    trt_order = {'none': 0, 'H2O2': 1, 'TNFa': 2, 'CdCl2': 3, 'DTT': 4, 'LPS': 5}
    line_order = {c: i for i, c in enumerate(st.CELL_LINES + ['Mix-2', 'Mix-3'])}
    s = s.assign(_l=s.cell_line.map(line_order), _t=s.treatment.map(trt_order))
    s = s.sort_values(['run_id', '_l', '_t', 'time_min']).drop(columns=['_l', '_t']).reset_index(drop=True)
    s['color'] = s['cell_line'].map(st.CELL_COLORS).fillna('#9a9993')

    x = np.arange(len(s))
    # run separators and labels
    bounds = {r: (d.index.min(), d.index.max()) for r, d in s.groupby('run_id', observed=True)}
    show = {'H2O2': 'H₂O₂', 'TNFa': 'TNF-α', 'CdCl2': 'CdCl₂'}
    labels = [f"{r.cell_line} {show.get(r.treatment, r.treatment) if r.treatment != 'none' else ''}{'' if r.time_min == 0 else f' {r.time_min}′'}".strip()
              for r in s.itertuples()]

    def finish(fig, ax, name, ticklabels):
        # A, B and C share the same well order on x; only C carries the well labels
        ax.set_xlim(-0.7, len(s) - 0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels if ticklabels else [], rotation=90, fontsize=4.5)
        for run, (lo, hi) in bounds.items():
            if lo > 0:
                ax.axvline(lo - 0.5, color=st.GRID, linewidth=0.8, zorder=0)
            ax.text((lo + hi) / 2, 1.0, run, transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                    fontsize=6, color=st.INK_2)
        st.save_panel(fig, args.panel_dir, name)

    fig, ax = st.new_panel(7.2, 1.9)
    ax.bar(x, s['n_cells'] / 1e3, width=0.8, color='#e3e2de', label='all cells')
    ax.bar(x, s['n_pass'] / 1e3, width=0.8, color=s['color'], label='QC-passing')
    ax.set_ylabel('Cells per well (×10³)')
    ax.set_title('Cells per well before and after QC', loc='left', fontweight='bold', pad=14)
    handles = [plt.Rectangle((0, 0), 1, 1, color=st.CELL_COLORS[c]) for c in st.CELL_LINES]
    handles += [plt.Rectangle((0, 0), 1, 1, color='#9a9993'), plt.Rectangle((0, 0), 1, 1, color='#e3e2de')]
    ax.legend(handles, st.CELL_LINES + ['mixed lines', 'removed by QC'], ncol=6, loc='upper left',
              bbox_to_anchor=(0, 1.42), handlelength=1, columnspacing=1)
    finish(fig, ax, 'SuppFig1_A_cells_per_well', False)

    fig, ax = st.new_panel(7.2, 1.9)
    ax.bar(x, s['pct_no_nucleus'], width=0.8, color=s['color'])
    ax.set_ylabel('No nucleus segmented (%)')
    ax.set_title('Cells without a segmented nucleus', loc='left', fontweight='bold', pad=14)
    finish(fig, ax, 'SuppFig1_B_no_nucleus', False)

    fig, ax = st.new_panel(7.2, 1.9)
    data = []
    for run in RUN_ORDER:
        q = pd.read_parquet(os.path.join(args.qc_dir, f'{run}_qc.parquet'), columns=['Well', 'total_rna', 'pass_qc'])
        for w in s.loc[s.run_id == run, 'Well']:
            data.append(np.log10(q.loc[(q.Well == w) & q.pass_qc, 'total_rna'] + 1).values)
    bp = ax.boxplot(data, positions=x, widths=0.6, showfliers=False, patch_artist=True,
                    medianprops={'color': st.INK, 'linewidth': 0.8}, whiskerprops={'linewidth': 0.6},
                    capprops={'linewidth': 0.6}, boxprops={'linewidth': 0.6})
    for patch, c in zip(bp['boxes'], s['color']):
        patch.set_facecolor(c)
    ax.set_ylabel('log₁₀ total RNA counts per cell')
    ax.set_title('RNA counts per QC-passing cell', loc='left', fontweight='bold', pad=14)
    finish(fig, ax, 'SuppFig1_C_rna_counts', True)


if __name__ == '__main__':
    main()
