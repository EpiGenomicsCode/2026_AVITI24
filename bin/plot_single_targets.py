#!/usr/bin/env python
"""Supplementary Figure 3: per-cell distributions of exemplar targets across the treatment course.

For each target and cell line, the distribution of whole-cell counts per QC-passing cell (0, 1, 2, 3, >=4) is shown
for every well, grouped by run so that each exposure time is compared with untreated cells of the same run.
Numbers above bars are mean counts per cell. Heterogeneity of the response is summarized by the Fano factor
(variance / mean) of treated relative to untreated cells of the same run (table): a response confined to a
subpopulation of cells inflates the Fano factor, whereas a population-wide shift leaves it near 1-fold.

To calibrate the observed change, each treated well is compared with the Fano fold change expected under two scenarios
that reproduce its mean fold change f. Baseline counts of the same run are modeled as negative binomial, whose Fano
factor is 1 + phi * mean, with phi estimated from the baseline mean and Fano factor. (i) Uniform shift: the expected
count of every cell is multiplied by f. (ii) Responding subpopulation: a fraction p of cells (0.5 or 0.2) raises its
expected count so that the population mean increases f-fold, and the other cells are unchanged.
"""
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

TARGETS = ['FOS.B04', 'JUN.B02', 'DDIT3.B07', 'NR4A1.B07', 'GADD45G.B03', 'MAP3K5.B05', 'phosY15-CDK2.B01', 'phosS317-Chk1.B01']
GROUPS = [('R0418', [0, 5, 15]), ('R0421', [0, 5, 15]), ('R0927', [0, 30])]
BIN_COLORS = ['#f0efec', '#c9c8c3', '#9a9993', '#5f5e5a', '#262624']
SUBPOP_FRACTIONS = (0.5, 0.2)


def expected_fano_fold(m0, fano0, f, p=None):
    """Fano fold change expected for a mean fold change f, from a negative-binomial baseline (mean m0, Fano fano0).

    p=None: every cell's expected count is multiplied by f. Otherwise a fraction p of cells responds so that the
    population mean is m0 * f, and the remaining cells keep the baseline distribution.
    """
    if not (m0 > 0 and fano0 > 0 and f > 1):
        return np.nan
    phi = (fano0 - 1) / m0                       # NB: var = m + phi * m^2
    m1 = m0 * f
    if p is None:
        return (1 + phi * m1) / fano0
    mr = m0 * (1 + (f - 1) / p)                  # responder mean
    second = (1 - p) * (m0 + (1 + phi) * m0 ** 2) + p * (mr + (1 + phi) * mr ** 2)
    return ((second - m1 ** 2) / m1) / fano0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    ap.add_argument('--out_table', required=True)
    args = ap.parse_args()
    st.apply()
    s = pd.read_parquet(args.store, columns=['run_id', 'cell_line', 'time_min', 'use', 'pass_qc'] + TARGETS)
    s = s[s.pass_qc & (s['use'] == 'main') & s.run_id.isin(['R0418', 'R0421', 'R0927'])]
    fig, axes = st.new_panel_grid(7.2, 9.6, len(TARGETS), 4, sharex=True, gridspec_kw={'hspace': 0.55, 'wspace': 0.25})
    rows = []
    for i, f in enumerate(TARGETS):
        for j, cl in enumerate(st.CELL_LINES):
            ax = axes[i, j]
            x, xt, xl = 0, [], []
            for run, times in GROUPS:
                base = s[(s.run_id == run) & (s.cell_line == cl) & (s.time_min == 0)][f].dropna()
                for t in times:
                    v = s[(s.run_id == run) & (s.cell_line == cl) & (s.time_min == t)][f].dropna()
                    frac = [(v == k).mean() for k in range(4)] + [(v >= 4).mean()]
                    bottom = 0
                    for k, fr in enumerate(frac):
                        ax.bar(x, fr, bottom=bottom, color=BIN_COLORS[k], width=0.8, linewidth=0)
                        bottom += fr
                    ax.text(x, 1.02, f'{v.mean():.1f}', ha='center', va='bottom', fontsize=3.6, color=st.INK_2)
                    fano = v.var() / v.mean() if v.mean() > 0 else np.nan
                    fano0 = base.var() / base.mean() if base.mean() > 0 else np.nan
                    fold = v.mean() / base.mean() if base.mean() > 0 else np.nan
                    row = {'feature': f, 'cell_line': cl, 'run_id': run, 'time_min': t, 'n_cells': len(v),
                           'mean': v.mean(), 'frac_zero': (v == 0).mean(), 'fano': fano,
                           'mean_fold_vs_0': fold, 'fano_fold_vs_0': fano / fano0 if fano0 else np.nan}
                    if t > 0:
                        row['fano_fold_expected_uniform'] = expected_fano_fold(base.mean(), fano0, fold)
                        for p in SUBPOP_FRACTIONS:
                            row[f'fano_fold_expected_{int(p * 100)}pct_responders'] = expected_fano_fold(base.mean(), fano0, fold, p)
                    rows.append(row)
                    xt.append(x)
                    xl.append(f'{t}')
                    x += 1
                x += 0.6
            ax.set_ylim(0, 1.12)
            ax.set_yticks([0, 0.5, 1])
            ax.tick_params(labelsize=4.5)
            if j == 0:
                ax.set_ylabel(st.short_name(f) if f.endswith('.B01') else f'$\\it{{{f.split(".")[0]}}}$', fontsize=6)
            else:
                ax.set_yticklabels([])
            if i == 0:
                ax.set_title(cl, color=st.CELL_COLORS[cl], fontweight='bold', fontsize=6.5, pad=8)
            if i == len(TARGETS) - 1:
                ax.set_xticks(xt)
                ax.set_xticklabels(xl, fontsize=4.5)
                ax.set_xlabel('min (R0418 | R0421 | R0927)', fontsize=5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in BIN_COLORS]
    fig.legend(handles, ['0', '1', '2', '3', '≥4'], title='Counts per cell', fontsize=5, title_fontsize=5.5,
               loc='upper center', ncol=5, bbox_to_anchor=(0.5, 0.935))
    fig.text(0.06, 0.5, 'Fraction of cells', rotation=90, va='center', fontsize=6.5)
    st.save_panel(fig, args.panel_dir, 'SuppFig3_targets')
    r = pd.DataFrame(rows)
    r.to_csv(args.out_table, sep='\t', index=False)
    resp = r[(r.time_min > 0) & (r.mean_fold_vs_0 > 1.4)]
    print(resp[['feature', 'cell_line', 'run_id', 'time_min', 'mean_fold_vs_0', 'fano_fold_vs_0', 'frac_zero']].round(2).to_string())
    print('median Fano fold for responses with >=1.4x mean increase:', resp.fano_fold_vs_0.median().round(2))
    exp_cols = ['fano_fold_expected_uniform'] + [f'fano_fold_expected_{int(p * 100)}pct_responders' for p in SUBPOP_FRACTIONS]
    print(f'n = {len(resp)}; median expected Fano fold:', resp[exp_cols].median().round(2).to_dict())


if __name__ == '__main__':
    main()
