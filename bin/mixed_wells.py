#!/usr/bin/env python
"""Supplementary Figure 4: co-cultured (mixed-cell-line) wells of run R0927 (quality metrics).

Mix-2 (A549 + MCF7) and Mix-3 (A549 + MCF7 + HepG2) were seeded to reach equal proportions at the time of the
experiment, and each was profiled untreated and after 30 min of H2O2 alongside pure wells of each line.

1. Cell identity: gradient-boosted trees trained on pure wells of the same run (0 and 30 min; QC-passing cells),
   excluding a held-out set of marker probes (used in 3). Composition is corrected for the classifier's
   misclassification rates (non-negative least squares with the confusion matrix of held-out pure-well cells).
2. Spatial organization: for each cell, the fraction of its 10 nearest neighbors (same imaging tile) sharing its
   predicted identity, relative to the expectation under random relabeling within the tile.
3. Signal spillover: in high-confidence A549 cells of Mix-2, the held-out MCF7-marker signal as a function of the
   number of MCF7 cells among the 6 nearest neighbors (and vice versa); slope relative to the marker level of
   MCF7 cells estimates the fraction of a neighbor's marker signal assigned to the cell.
4. Cell-line-resolved response in a shared environment: 30 vs 0 min log2 fold change of immediate-early genes per
   predicted cell line within the mixed wells, compared with the corresponding pure wells.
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
from scipy.optimize import nnls
from scipy.spatial import cKDTree
from scipy.stats import linregress
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st

IEG = ['FOS.B04', 'JUN.B02', 'DDIT3.B07', 'DUSP1.B03', 'NR4A1.B07', 'DUSP2.B06']
LINES = ['A549', 'HCT116', 'HepG2', 'MCF7']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--harmonized_dir', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--n_markers', type=int, default=15)
    ap.add_argument('--all_cells', action='store_true', help='do not filter on QC (composition sensitivity analysis)')
    ap.add_argument('--panel_dir', help='folder for the per-panel SVG files (not used with --all_cells)')
    ap.add_argument('--out_table', required=True)
    args = ap.parse_args()
    if not args.all_cells and not args.panel_dir:
        ap.error('--panel_dir is required unless --all_cells is given')
    st.apply()
    rng = np.random.default_rng(0)
    feats = [l.strip() for l in open(args.features) if l.strip()]
    rna = [f for f in feats if '_Nuclear' not in f and '.CP' not in f and not f.endswith('.B01') and not f.startswith('GAPDH')]
    s = pd.read_parquet(args.store, columns=['run_id', 'Well', 'Cell', 'cell_line', 'time_min', 'use', 'pass_qc', 'X', 'Y'] + feats)
    s = s[(s.run_id == 'R0927') & (s.pass_qc | args.all_cells)].reset_index(drop=True)
    tile = pd.read_parquet(os.path.join(args.harmonized_dir, 'R0927.parquet'), columns=['Well', 'Cell', 'Tile'])
    s = s.merge(tile, on=['Well', 'Cell'], how='left')
    X = np.nan_to_num(s[feats].to_numpy(np.float32))
    lib = np.nan_to_num(s[rna].to_numpy(np.float32)).sum(1)

    # held-out marker probes (A549 vs MCF7), excluded from the classifier (both compartments)
    pure = s.cell_line.isin(LINES)
    cpm = pd.DataFrame(np.nan_to_num(s[rna].to_numpy(np.float32)) / np.maximum(lib, 1)[:, None] * 1e4, columns=rna)
    m_a = cpm[(s.cell_line == 'A549').values].mean()
    m_m = cpm[(s.cell_line == 'MCF7').values].mean()
    lr = np.log2((m_a + 1e-3) / (m_m + 1e-3))
    lr = lr[(m_a + m_m) > 0.05]
    mk_a = lr.sort_values(ascending=False).index[:2 * args.n_markers].tolist()
    mk_m = lr.sort_values().index[:2 * args.n_markers].tolist()
    held_a, held_m = mk_a[1::2], mk_m[1::2]          # every other marker held out
    held = set(held_a + held_m)
    excl = held | {f.rsplit('.', 1)[0] + '_Nuclear.' + f.rsplit('.', 1)[1] for f in held}
    cf = [i for i, f in enumerate(feats) if f not in excl]

    # 1. classifier on pure wells
    y = s.loc[pure, 'cell_line'].map({l: i for i, l in enumerate(LINES)}).to_numpy()
    Xp = X[pure.values][:, cf]
    fmax = Xp.max(0)
    fmax[fmax == 0] = 1
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)
    clf = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.2, subsample=0.8, colsample_bytree=0.5,
                            tree_method='hist', device=os.environ.get('AVITI24_XGB_DEVICE', 'cuda'), random_state=0)
    clf.fit(Xp[tr] / fmax, y[tr])
    cm = confusion_matrix(y[te], clf.predict(Xp[te] / fmax), normalize='true')
    print('pure-well held-out accuracy per line:', dict(zip(LINES, np.diag(cm).round(3))))
    acc_tbl = pd.DataFrame({'cell_line': LINES, 'held_out_accuracy': np.diag(cm), 'n_held_out_cells': [int((y[te] == k).sum()) for k in range(len(LINES))]})
    P = clf.predict_proba(X[:, cf] / fmax)
    s['pred'] = np.array(LINES)[P.argmax(1)]
    s['p_max'] = P.max(1)
    s.loc[pure.values, 'pred'] = s.loc[pure.values, 'cell_line']  # pure wells: true identity
    s.loc[pure.values, 'p_max'] = 1.0
    mix = s.cell_line.str.startswith('Mix')
    comp_rows = []
    for (w, cl, t), d in s[mix].groupby(['Well', 'cell_line', 'time_min']):
        obs = d.pred.value_counts(normalize=True).reindex(LINES, fill_value=0).values
        x, _ = nnls(cm.T, obs)
        x = x / x.sum()
        comp_rows.append({'Well': w, 'mix': cl, 'time_min': t, 'n_cells': len(d), **{f'obs_{l}': o for l, o in zip(LINES, obs)},
                          **{f'est_{l}': v for l, v in zip(LINES, x)}})
    comp = pd.DataFrame(comp_rows)
    print(comp.round(3).to_string())
    if args.all_cells:
        comp.to_csv(args.out_table.replace('.xlsx', '_composition_allcells.tsv'), sep='\t', index=False)
        return

    # 2. homotypic neighborhoods (within tile)
    hom_rows = []
    for (w, tl), d in s[mix].groupby(['Well', 'Tile']):
        if len(d) < 50:
            continue
        xy = d[['X', 'Y']].to_numpy()
        _, nb = cKDTree(xy).query(xy, k=11)
        lab = d.pred.to_numpy()
        same = (lab[nb[:, 1:]] == lab[:, None]).mean(1)
        perm = rng.permutation(lab)
        same_null = (perm[nb[:, 1:]] == perm[:, None]).mean(1)
        for l in np.unique(lab):
            m = lab == l
            hom_rows.append({'Well': w, 'mix': d.cell_line.iloc[0], 'Tile': tl, 'pred': l, 'n': int(m.sum()),
                             'same_obs': same[m].mean(), 'same_null': same_null[perm == l].mean() if (perm == l).any() else np.nan})
    hom = pd.DataFrame(hom_rows)
    homs = hom.groupby(['mix', 'pred']).apply(lambda d: pd.Series({'same_obs': np.average(d.same_obs, weights=d.n),
                                                                     'same_null': np.average(d.same_null.fillna(0), weights=d.n)}),
                                              include_groups=False).reset_index()
    homs['enrichment'] = homs.same_obs / homs.same_null
    print(homs.round(3).to_string())

    # 3. spillover in Mix-2: held-out marker score vs number of heterotypic neighbors
    sp_rows = []
    hc = s[s.cell_line.eq('Mix-2')]
    ma = cpm.loc[hc.index, held_a].sum(1)
    mm = cpm.loc[hc.index, held_m].sum(1)
    hc = hc.assign(score_a=ma.values, score_m=mm.values)
    nm = np.zeros(len(hc), dtype=int)
    for (w, tl), idx in hc.groupby(['Well', 'Tile']).groups.items():
        d = hc.loc[idx]
        xy = d[['X', 'Y']].to_numpy()
        _, nb = cKDTree(xy).query(xy, k=min(7, len(d)))
        lab = d.pred.to_numpy()
        nm[hc.index.get_indexer(idx)] = (lab[nb[:, 1:]] == 'MCF7').sum(1)
    hc = hc.assign(n_mcf7_nb=nm)
    for focal, other, col in [('A549', 'MCF7', 'score_m'), ('MCF7', 'A549', 'score_a')]:
        d = hc[(hc.pred == focal) & (hc.p_max > 0.95)]
        k = d.n_mcf7_nb if other == 'MCF7' else 6 - d.n_mcf7_nb
        ref = hc[(hc.pred == other) & (hc.p_max > 0.95)][col].mean()
        r = linregress(k, d[col])
        sp_rows.append({'focal': focal, 'neighbor': other, 'slope_per_neighbor': r.slope, 'intercept': r.intercept,
                        'p': r.pvalue, 'neighbor_type_level': ref, 'spillover_frac_per_neighbor': r.slope / ref,
                        'n_cells': len(d)})
        sp_rows[-1]['curve'] = d.groupby(k)[col].mean().to_dict()
    sp = pd.DataFrame(sp_rows)
    print(sp.drop(columns='curve').round(4).to_string())

    # 4. cell-line-resolved IEG response within shared wells
    rows4 = []
    lnorm = pd.DataFrame(np.nan_to_num(s[IEG].to_numpy(np.float32)) / np.maximum(lib, 1)[:, None] * 1e4, columns=IEG)
    for ctx in ['pure', 'Mix-2', 'Mix-3']:
        for l in ['A549', 'MCF7', 'HepG2']:
            if ctx == 'pure':
                sel = (s.cell_line == l)
            else:
                sel = (s.cell_line == ctx) & (s.pred == l) & (s.p_max > 0.9)
            if sel.sum() < 200 or s.loc[sel, 'time_min'].nunique() < 2:
                continue
            g = lnorm[sel.values].groupby(s.loc[sel, 'time_min'].values).mean()
            for f in IEG:
                rows4.append({'context': ctx, 'cell_line': l, 'feature': f, 'lfc_30_vs_0': np.log2((g.loc[30, f] + 1e-3) / (g.loc[0, f] + 1e-3)),
                              'n_cells': int(sel.sum())})
    r4 = pd.DataFrame(rows4)
    print(r4.pivot_table(index=['feature'], columns=['cell_line', 'context'], values='lfc_30_vs_0').round(2).to_string())

    with pd.ExcelWriter(args.out_table) as xw:
        acc_tbl.to_excel(xw, 'classifier_accuracy', index=False)
        comp.to_excel(xw, 'composition', index=False)
        homs.to_excel(xw, 'homotypic', index=False)
        sp.drop(columns='curve').to_excel(xw, 'spillover', index=False)
        r4.to_excel(xw, 'ieg_response', index=False)
        pd.DataFrame({'held_out_A549_markers': held_a, 'held_out_MCF7_markers': held_m}).to_excel(xw, 'held_out_markers', index=False)

    # ---------------- figure
    fig, ax = st.new_panel(2.3, 2.6)
    d = s[(s.cell_line == 'Mix-2') & (s.time_min == 0)]      # Mix-3 is shown in Fig. 4A
    tl = d.Tile.value_counts().index[0]
    d = d[d.Tile == tl]
    for l in ['A549', 'MCF7', 'HepG2', 'HCT116']:
        e = d[d.pred == l]
        ax.scatter(e.X, e.Y, s=1.2, color=st.CELL_COLORS[l], linewidths=0, label=f'{l} ({len(e)})', rasterized=True)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(fontsize=4.5, loc='upper left', bbox_to_anchor=(0, -0.02), ncol=2, markerscale=4, handletextpad=0.2)
    ax.set_title('Mix-2, one imaging tile', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'SuppFig4_A_tile')
    fig, ax = st.new_panel(1.9, 2.0)
    fall = args.out_table.replace('.xlsx', '_composition_allcells.tsv')
    if os.path.exists(fall):  # all-cell composition is preferred (QC removes most HepG2 cells of this run)
        comp = pd.read_csv(fall, sep='\t')
    xs = np.arange(len(comp))
    bottom = np.zeros(len(comp))
    for l in LINES:
        ax.bar(xs, comp[f'est_{l}'], bottom=bottom, color=st.CELL_COLORS[l], width=0.75, label=l)
        bottom += comp[f'est_{l}'].values
    for i, r in comp.iterrows():
        exp = [0.5, 0.5] if r.mix == 'Mix-2' else [1 / 3, 2 / 3]
        for e in exp:
            ax.plot([i - 0.38, i + 0.38], [e, e], color=st.INK, linewidth=0.8, linestyle='--')
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r.mix}\n{r.time_min}′" for r in comp.itertuples()], fontsize=5.5)
    ax.set_ylabel('Estimated fraction')
    ax.set_title('Composition, all cells\n(dashed: expected)', loc='left', fontweight='bold')
    ax.legend(fontsize=4.5, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    st.save_panel(fig, args.panel_dir, 'SuppFig4_D_composition')
    fig, ax = st.new_panel(1.9, 2.0)
    seeded = {'Mix-2': ['A549', 'MCF7'], 'Mix-3': ['A549', 'MCF7', 'HepG2']}   # lines seeded in each co-culture
    x, ticks, labels = 0.0, [], []
    for k, (mx, d) in enumerate(homs.groupby('mix')):
        d = d.set_index('pred')
        x0 = x
        for l in seeded[mx]:
            ax.bar(x, d.loc[l, 'enrichment'], color=st.CELL_COLORS[l], width=0.8)
            ticks.append(x); labels.append(l)
            x += 1
        # group label under the cell-line names, and a separator between the two co-cultures
        ax.text((x0 + x - 1) / 2, -0.30, mx, transform=ax.get_xaxis_transform(), ha='center', fontsize=6,
                fontweight='bold')
        ax.plot([x0 - 0.4, x - 0.6], [-0.24, -0.24], transform=ax.get_xaxis_transform(), color=st.INK_2,
                linewidth=0.6, clip_on=False)
        if k == 0:
            ax.axvline(x, color=st.GRID, linewidth=0.8)
        x += 1
    ax.axhline(1, color=st.INK_2, linewidth=0.6, linestyle=':')
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=90, fontsize=5)
    ax.set_ylabel('Same-type neighbors\n(observed / random)')
    ax.set_title('Homotypic clustering', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'SuppFig4_E_homotypic')
    fig, ax = st.new_panel(4.6, 2.4)
    for k, r in enumerate(sp_rows):
        cur = pd.Series(r['curve'])
        ax.plot(cur.index, cur.values / r['neighbor_type_level'], marker='o', markersize=3,
                color=st.CELL_COLORS[r['focal']], label=f"{r['focal']} cells: {r['neighbor']} markers "
                f"({100 * r['spillover_frac_per_neighbor']:.1f}% per neighbor)")
    ax.set_xlabel('Number of heterotypic cells among 6 nearest neighbors')
    ax.set_ylabel('Held-out marker signal\n(fraction of neighbor-type level)')
    ax.legend(fontsize=5, loc='upper left')
    ax.set_title('Signal spillover from neighboring cells (Mix-2)', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'SuppFig4_F_spillover')
    fig, ax = st.new_panel(2.3, 2.4)
    pv = r4.pivot_table(index='feature', columns=['cell_line', 'context'], values='lfc_30_vs_0')
    for l in ['A549', 'MCF7', 'HepG2']:
        if (l, 'pure') not in pv:
            continue
        for ctx, mk in [('Mix-2', 'o'), ('Mix-3', '^')]:
            if (l, ctx) in pv:
                ax.scatter(pv[(l, 'pure')], pv[(l, ctx)], color=st.CELL_COLORS[l], marker=mk, s=12, edgecolors='white',
                           linewidths=0.3, label=f'{l}, {ctx}')
    lim = [-0.5, 2.2]
    ax.plot(lim, lim, color=st.GRID, linewidth=0.6, zorder=0)
    ax.set_xlabel('log₂ FC 30′ vs 0′, pure wells')
    ax.set_ylabel('log₂ FC, same line in mixed wells')
    ax.legend(fontsize=4.5, loc='upper left')
    ax.set_title('IEG response in co-culture', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'SuppFig4_B_ieg_mixed_vs_pure')


if __name__ == '__main__':
    main()
