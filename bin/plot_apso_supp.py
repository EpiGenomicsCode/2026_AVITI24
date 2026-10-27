#!/usr/bin/env python
"""Supplementary Figure 6: APSO feature importance for every class (cell line and cell line x time models).

Rows: union of the top-N features of each class (by importance), hierarchically clustered; columns: classes.
Importance is scaled to the maximum absolute value within each class.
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

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--importance', nargs='+', required=True, help='Table6_*_importance.tsv files')
    ap.add_argument('--titles', nargs='+', required=True)
    ap.add_argument('--top', type=int, default=15)
    ap.add_argument('--names', nargs='+', required=True, help='SVG file name (without extension) for each panel')
    ap.add_argument('--widths', nargs='+', type=float, default=[2.2, 4.8], help='panel widths in inches')
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    args = ap.parse_args()
    st.apply()
    for f, title, name, width in zip(args.importance, args.titles, args.names, args.widths):
        fig, ax = st.new_panel(width, 9.0)
        I = pd.read_csv(f, sep='\t', index_col=0)
        I = I[[c for c in I.columns if not c.startswith('obs_')]]
        order = sorted(I.columns, key=lambda c: (st.CELL_LINES.index(c.split('_')[0]), int(c.split('_')[1])))
        I = I[order].div(I[order].abs().max(axis=0), axis=1)
        feats = sorted(set().union(*[I[c].nlargest(args.top).index for c in I.columns]))
        H = I.loc[feats]
        H = H.iloc[leaves_list(linkage(H.values, 'average', metric='correlation'))]
        im = ax.imshow(H.values, aspect='auto', cmap=st.DIVERGING, vmin=-1, vmax=1, interpolation='nearest')
        ax.set_yticks(range(len(H)))
        ax.set_yticklabels([st.short_name(x) for x in H.index], fontsize=3.2)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([c.replace('_', ' ') + ('′' if not c.endswith('_0') or len(order) > 4 else '') for c in order],
                           rotation=90, fontsize=5)
        ax.set_title(f'{title}\n({len(H)} features: top {args.top} per class)', loc='left', fontweight='bold', fontsize=6.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.06 if width < 3 else 0.03, pad=0.03, shrink=0.4)
        cb.set_label('Scaled APSO importance', fontsize=5)
        cb.ax.tick_params(labelsize=5)
        st.save_panel(fig, args.panel_dir, name)


if __name__ == '__main__':
    main()
