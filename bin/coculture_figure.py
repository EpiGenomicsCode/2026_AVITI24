#!/usr/bin/env python
"""Figure 4: the immediate-early (IEG) response is cell-intrinsic and does not spread to neighboring cells.

Run R0927: pure wells and co-cultures (Mix-2: A549 + MCF7; Mix-3: A549 + MCF7 + HepG2), untreated and 30 min H2O2.
Cells of mixed wells are assigned to cell lines by gradient-boosted trees trained on pure wells, excluding the IEG
probes (FOS, JUN, DDIT3, DUSP1, NR4A1; both compartments) so that identity calls are independent of the response.
IEG score: summed IEG counts per 10,000 RNA counts.
A  co-culture layout (one imaging tile, Mix-3);
B  IEG score of each cell line in pure and mixed wells, untreated vs 30 min (median and interquartile range);
C  30-min fold changes of all targets in mixed vs pure wells (from coculture_response.py);
D  IEG score of MCF7 cells in mixed wells against the number of A549 cells among their 6 nearest neighbors.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.spatial import cKDTree
from scipy.stats import linregress, pearsonr
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st

IEG = ['FOS.B04', 'JUN.B02', 'DDIT3.B07', 'DUSP1.B03', 'NR4A1.B07']
LINES = ['A549', 'HCT116', 'HepG2', 'MCF7']
CTX = ['pure', 'Mix-2', 'Mix-3']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--harmonized_dir', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--profiles', required=True, help='Table3_coculture_response_profiles.tsv')
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    ap.add_argument('--out_table', required=True)
    args = ap.parse_args()
    st.apply()
    feats = [l.strip() for l in open(args.features) if l.strip()]
    rna = [f for f in feats if '_Nuclear' not in f and '.CP' not in f and not f.endswith('.B01') and not f.startswith('GAPDH')]
    s = pd.read_parquet(args.store, columns=['run_id', 'Well', 'Cell', 'cell_line', 'time_min', 'pass_qc', 'X', 'Y'] + feats)
    s = s[(s.run_id == 'R0927') & s.pass_qc].reset_index(drop=True)
    s = s.merge(pd.read_parquet(os.path.join(args.harmonized_dir, 'R0927.parquet'), columns=['Well', 'Cell', 'Tile']), on=['Well', 'Cell'])
    X = np.nan_to_num(s[feats].to_numpy(np.float32))
    excl = set(IEG) | {f.rsplit('.', 1)[0] + '_Nuclear.' + f.rsplit('.', 1)[1] for f in IEG}
    cf = [i for i, f in enumerate(feats) if f not in excl]
    pure = s.cell_line.isin(LINES).values
    fmax = X[pure][:, cf].max(0)
    fmax[fmax == 0] = 1
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.2, subsample=0.8, colsample_bytree=0.5,
                            tree_method='hist', device=os.environ.get('AVITI24_XGB_DEVICE', 'cuda'), random_state=0)
    clf.fit(X[pure][:, cf] / fmax, s.cell_line[pure].map({l: i for i, l in enumerate(LINES)}))
    P = clf.predict_proba(X[:, cf] / fmax)
    # accuracy of this IEG-free classifier on held-out pure-well cells (80/20 split; evaluation only, the calls above
    # use the classifier trained on all pure-well cells)
    yp = s.cell_line[pure].map({l: i for i, l in enumerate(LINES)}).to_numpy()
    tr, te = train_test_split(np.arange(len(yp)), test_size=0.2, stratify=yp, random_state=0)
    ev = xgb.XGBClassifier(**clf.get_params())
    ev.fit(X[pure][tr][:, cf] / fmax, yp[tr])
    cm = confusion_matrix(yp[te], ev.predict(X[pure][te][:, cf] / fmax), normalize='true')
    pd.DataFrame({'cell_line': LINES, 'held_out_accuracy': np.diag(cm),
                  'n_held_out_cells': [int((yp[te] == k).sum()) for k in range(len(LINES))]}).to_csv(
        args.out_table.replace('.tsv', '_classifier_accuracy.tsv'), sep='\t', index=False)
    print('IEG-free classifier, pure-well held-out accuracy:', dict(zip(LINES, np.diag(cm).round(4))))
    s['pred'] = np.where(pure, s.cell_line, np.array(LINES)[P.argmax(1)])
    s['pmax'] = np.where(pure, 1.0, P.max(1))
    R = np.nan_to_num(s[rna].to_numpy(np.float32))
    s['ieg'] = np.nan_to_num(s[IEG].to_numpy(np.float32)).sum(1) / np.maximum(R.sum(1), 1) * 1e4
    s['context'] = np.where(pure, 'pure', s.cell_line)
    hc = (s.pmax > 0.95) & s.pred.isin(['A549', 'MCF7', 'HepG2'])

    # A: layout
    fig, ax = st.new_panel(2.3, 2.5)
    d = s[(s.cell_line == 'Mix-3') & (s.time_min == 0)]
    d = d[d.Tile == d.Tile.value_counts().index[0]]
    for l in ['A549', 'MCF7', 'HepG2']:
        e = d[d.pred == l]
        ax.scatter(e.X, e.Y, s=1.2, color=st.CELL_COLORS[l], linewidths=0, label=l, rasterized=True)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=5, loc='upper left', bbox_to_anchor=(0, -0.02), ncol=3, markerscale=4, handletextpad=0.2)
    ax.set_title('Co-culture (Mix-3, one tile)', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig4_A_tile_layout')
    # B: IEG score by line x context x time
    fig, ax = st.new_panel(4.6, 2.3)
    rows, x = [], 0
    ticks, tl = [], []
    for l in ['A549', 'HepG2', 'MCF7']:
        for c in CTX:
            plotted = False
            for t, mk in ((0, 'o'), (30, 's')):
                e = s[hc & (s.pred == l) & (s.context == c) & (s.time_min == t)].ieg
                if len(e) < 200:
                    continue
                q = e.quantile([0.25, 0.5, 0.75])
                ax.plot([x, x], [q[0.25], q[0.75]], color=st.CELL_COLORS[l], linewidth=1)
                ax.scatter(x, q[0.5], color=st.CELL_COLORS[l] if t == 30 else 'white', edgecolors=st.CELL_COLORS[l],
                           s=18, marker='o', zorder=3, linewidths=1)
                rows.append({'cell_line': l, 'context': c, 'time_min': t, 'n': len(e), 'median': q[0.5], 'q25': q[0.25], 'q75': q[0.75]})
                x += 0.5
                plotted = True
            if plotted:
                ticks.append(x - 0.75)
                tl.append(f'{l}\n{c}')
                x += 0.6
        x += 0.6
    ax.set_xticks(ticks)
    ax.set_xticklabels(tl, fontsize=5)
    ax.set_ylabel('IEG score (per 10⁴ RNA counts)')
    ax.scatter([], [], color='white', edgecolors=st.INK, s=18, label='untreated')
    ax.scatter([], [], color=st.INK, s=18, label='30 min H₂O₂')
    ax.legend(fontsize=5, loc='upper right')
    ax.set_title('IEG response of each cell line alone and in co-culture', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig4_B_ieg_by_context')
    pd.DataFrame(rows).to_csv(args.out_table, sep='\t', index=False)
    # C: response of all targets, mixed vs pure
    fig, ax = st.new_panel(2.3, 2.3)
    pr = pd.read_csv(args.profiles, sep='\t')
    w = pr.pivot_table(index=['cell_line', 'feature'], columns='context', values='lfc').reset_index()
    rr = []
    for l in ['A549', 'HepG2', 'MCF7']:
        for c, mk in (('Mix-2', 'o'), ('Mix-3', '^')):
            e = w[(w.cell_line == l) & w[c].notna()] if c in w else None
            if e is None or e.empty:
                continue
            ax.scatter(e['pure'], e[c], s=3, marker=mk, color=st.CELL_COLORS[l], alpha=0.5, linewidths=0)
            ieg = e[e.feature.isin(IEG)]
            ax.scatter(ieg['pure'], ieg[c], s=14, marker=mk, color=st.CELL_COLORS[l], edgecolors=st.INK, linewidths=0.5)
            rr.append(pearsonr(e['pure'], e[c])[0])
    lim = [-1, 1.6]
    ax.plot(lim, lim, color=st.GRID, linewidth=0.6, zorder=0)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel('log₂ FC 30′ vs 0′, pure well')
    ax.set_ylabel('log₂ FC, same line in co-culture')
    ax.text(0.03, 0.97, f'all targets, r = {min(rr):.2f}–{max(rr):.2f}\noutlined: IEGs', transform=ax.transAxes, va='top', fontsize=5)
    ax.legend([plt.Line2D([], [], marker=m, linestyle='', color=st.INK_2, markersize=3) for m in ('o', '^')],
              ['Mix-2', 'Mix-3'], fontsize=5, loc='lower right', handletextpad=0.1)
    ax.set_title('Response preserved in co-culture', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig4_C_mixed_vs_pure')
    # D: MCF7 IEG vs number of A549 neighbors
    fig, ax = st.new_panel(4.6, 2.3)
    out = []
    for mix, ls in (('Mix-2', '-'), ('Mix-3', '--')):
        d = s[s.cell_line == mix].copy()
        nA = np.zeros(len(d), int)
        for (wl, tile), idx in d.groupby(['Well', 'Tile']).groups.items():
            e = d.loc[idx]
            _, nb = cKDTree(e[['X', 'Y']].values).query(e[['X', 'Y']].values, k=min(7, len(e)))
            nA[d.index.get_indexer(idx)] = (e.pred.values[nb[:, 1:]] == 'A549').sum(1)
        d['nA'] = np.minimum(nA, 5)
        for t in (0, 30):
            e = d[(d.pred == 'MCF7') & (d.pmax > 0.95) & (d.time_min == t)]
            g = e.groupby('nA').ieg.agg(['mean', 'sem', 'size'])
            ax.errorbar(g.index + (0.05 if t else -0.05), g['mean'], yerr=1.96 * g['sem'], color=st.CELL_COLORS['MCF7'],
                        linestyle=ls, marker='o' if t == 0 else 's', markersize=3, linewidth=0.9, capsize=1.5,
                        markerfacecolor='white' if t == 0 else st.CELL_COLORS['MCF7'], label=f'{mix}, {t}′')
            r = linregress(e.nA, e.ieg)
            out.append({'mix': mix, 'time_min': t, 'slope_per_A549_neighbor': r.slope, 'p': r.pvalue, 'n': len(e)})
        a = d[(d.pred == 'A549') & (d.pmax > 0.95)].groupby('time_min').ieg.mean()
        out[-1]['A549_ieg_0'], out[-1]['A549_ieg_30'] = a[0], a[30]
    ax.set_xticks(range(6))
    ax.set_xticklabels(['0', '1', '2', '3', '4', '≥5'])
    ax.set_xlabel('A549 cells among the 6 nearest neighbors of an MCF7 cell')
    ax.set_ylabel('MCF7 IEG score (mean ± 95% CI)')
    ax.legend(fontsize=5, ncol=2, loc='upper right')
    o = pd.DataFrame(out)
    ax.set_title('No spread to neighboring cells within 30 min', loc='left', fontweight='bold')
    o.to_csv(args.out_table.replace('.tsv', '_neighbor_test.tsv'), sep='\t', index=False)
    st.save_panel(fig, args.panel_dir, 'Fig4_D_neighbor_ieg')
    print(pd.DataFrame(rows).round(2).to_string())
    print(o.round(4).to_string())


if __name__ == '__main__':
    main()
