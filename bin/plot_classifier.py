#!/usr/bin/env python
"""Figure 8: classifier performance, generalization across runs and panel versions, and APSO feature attribution.

A  Test accuracy of the CNN and baselines for cell line (4 classes) and cell line x time, with random splits and
   held-out runs.
B  Held-out-run confusion matrix (cell line x time; both directions pooled), row-normalized.
C  Composition predicted by the held-out-run cell-line model for wells of other runs, including the panel-v1 run
   (R0927) and its mixed-cell-line wells.
D  APSO quality: fraction of swarms converging (global best p >= 0.9) and split-half stability of importances.
E  APSO feature importance for the top features of each cell line (QC model) next to the observed log2 ratio of
   that feature between the cell line and the others in real cells.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st

MODEL_COLORS = {'CNN': '#262624', 'logreg': '#8f8e88', 'xgboost': '#c9c8c3'}


def acc(models_dir, name, kind):
    f = os.path.join(models_dir, name, 'summary.json' if kind == 'CNN' else f'{kind}_summary.json')
    return json.load(open(f))['test_acc'] if os.path.exists(f) else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models_dir', required=True)
    ap.add_argument('--composition', required=True, help='Table6 well composition (held-out-run 4-class model)')
    ap.add_argument('--apso_prefix', required=True, help='Table6 prefix for the 4-class QC model')
    ap.add_argument('--top', type=int, default=10)
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    ap.add_argument('--out_tables_prefix', required=True, help='prefix for the accuracy and mixed-well deconvolution tables')
    args = ap.parse_args()
    st.apply()
    M = args.models_dir
    tasks = [('Cell line\nrandom split', ['qc_4class']), ('Cell line\nheld-out run', ['loro_4class_train0418', 'loro_4class_train0421']),
             ('Line × time\nrandom split', ['qc_16class']), ('Line × time\nheld-out run', ['loro_12class_train0418', 'loro_12class_train0421'])]
    fig, ax = st.new_panel(3.0, 1.9)
    rows = []
    for i, (lab, names) in enumerate(tasks):
        for j, kind in enumerate(['CNN', 'logreg', 'xgboost']):
            v = [acc(M, n, kind) for n in names]
            ax.bar(i + (j - 1) * 0.27, np.nanmean(v), width=0.25, color=MODEL_COLORS[kind], label=kind if i == 0 else None)
            if len(v) > 1:
                ax.scatter([i + (j - 1) * 0.27] * len(v), v, s=4, color=st.INK, zorder=3)
            rows.append({'task': lab.replace('\n', ' '), 'model': kind, 'acc': np.nanmean(v)})
    chance = [0.25, 0.25, 1 / 16, 1 / 12]
    for i, c in enumerate(chance):
        ax.plot([i - 0.42, i + 0.42], [c, c], color=st.INK_2, linewidth=0.6, linestyle=':')
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([t[0] for t in tasks], fontsize=5.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Test accuracy')
    ax.legend(fontsize=5, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    ax.set_title('Classification accuracy (dotted: chance)', loc='left', fontweight='bold')
    pd.DataFrame(rows).to_csv(args.out_tables_prefix + '_accuracy.tsv', sep='\t', index=False)
    st.save_panel(fig, args.panel_dir, 'Fig8_A_accuracy')

    # B: held-out-run confusion, pooled
    fig, ax = st.new_panel(3.0, 2.6)
    preds = pd.concat([pd.read_parquet(os.path.join(M, n, 'test_predictions.parquet')) for n in tasks[3][1]])
    order = [f'{c}_{t}' for c in st.CELL_LINES for t in (0, 5, 15)]
    cm = pd.crosstab(preds.label, preds.pred, normalize='index').reindex(index=order, columns=order, fill_value=0)
    im = ax.imshow(cm.values, cmap='Greys', vmin=0, vmax=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o.split('_')[1] for o in order], fontsize=4.5)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([o.replace('_', ' ') + '′' for o in order], fontsize=4.5)
    for i, c in enumerate(st.CELL_LINES):
        ax.text(3 * i + 1, -1.0, c, ha='center', fontsize=5, color=st.CELL_COLORS[c], fontweight='bold')
        if i:
            ax.axvline(3 * i - 0.5, color=st.CELL_COLORS[c], linewidth=0.4)
            ax.axhline(3 * i - 0.5, color=st.CELL_COLORS[c], linewidth=0.4)
    ax.set_xlabel('Predicted (min)')
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.ax.tick_params(labelsize=5)
    ax.set_title('Held-out run, line × time', loc='left', fontweight='bold', pad=12)
    st.save_panel(fig, args.panel_dir, 'Fig8_B_confusion')
    # held-out-run line x time model, per training direction: line and time accuracy, and the time confusion among
    # cells whose cell line was assigned correctly
    drows = []
    for n in tasks[3][1]:
        p = pd.read_parquet(os.path.join(M, n, 'test_predictions.parquet'))
        cl, t = p.label.str.rsplit('_', n=1).str[0], p.label.str.rsplit('_', n=1).str[1].astype(int)
        pcl, pt = p.pred.str.rsplit('_', n=1).str[0], p.pred.str.rsplit('_', n=1).str[1].astype(int)
        ok = cl == pcl
        base = {'model': n, 'test_run': p.run_id.iloc[0], 'n_cells': len(p), 'line_accuracy': ok.mean(),
                'line_x_time_accuracy': (p.label == p.pred).mean(), 'time_accuracy': (t == pt).mean(),
                'time_accuracy_given_line': (t[ok] == pt[ok]).mean(),
                'treated_vs_untreated_accuracy_given_line': ((t[ok] > 0) == (pt[ok] > 0)).mean(),
                'five_vs_fifteen_accuracy_given_line': (t[ok & (t > 0)] == pt[ok & (t > 0)]).mean()}
        cm_t = pd.crosstab([cl[ok], t[ok]], pt[ok], normalize='index')
        for (c, tt), r in cm_t.iterrows():
            drows.append({**base, 'cell_line': c, 'true_time_min': tt,
                          **{f'predicted_{k}min': r.get(k, 0.0) for k in (0, 5, 15)}})
    pd.DataFrame(drows).to_csv(args.out_tables_prefix + '_heldout_time_by_direction.tsv', sep='\t', index=False)

    # C: composition of wells from other runs
    fig, ax = st.new_panel(7.2, 1.9)
    comp = pd.read_csv(args.composition, sep='\t')
    comp = comp[~comp.run_id.isin(['R0418', 'R0421'])]
    comp = comp[comp.treatment.isin(['none'])]
    labs = [c for c in comp.columns if c.endswith('_0')]
    comp['name'] = comp.run_id + ' ' + comp.Well + '\n' + comp.cell_line
    comp = comp.assign(_mix=comp.cell_line.str.startswith('Mix'))
    comp = comp.sort_values(['run_id', 'cell_line', 'Well'])
    bottom = np.zeros(len(comp))
    for l in labs:
        cl = l.split('_')[0]
        ax.bar(range(len(comp)), comp[l], bottom=bottom, color=st.CELL_COLORS[cl], width=0.85, label=cl)
        bottom += comp[l].values
    ax.set_xticks(range(len(comp)))
    names = comp['name'].tolist()
    ax.set_ylabel('Predicted fraction')
    ax.legend(fontsize=5, loc='lower right', bbox_to_anchor=(1.0, 1.02), ncol=4)
    # deconvolve mixed wells with the confusion rates of the pure wells of the same run (R0927)
    full = pd.read_csv(args.composition, sep='\t')
    pure = full[(full.run_id == 'R0927') & full.cell_line.isin(st.CELL_LINES) & (full.time_min == 0)].set_index('cell_line')
    Cm = pure.loc[[l.split('_')[0] for l in labs], labs].values
    dec = []
    for k, r_ in enumerate(comp.itertuples()):
        if r_.cell_line.startswith('Mix'):
            x, _ = nnls(Cm.T, np.array([getattr(r_, l) for l in labs]))
            x = x / x.sum()
            dec.append({'run_id': r_.run_id, 'Well': r_.Well, 'cell_line': r_.cell_line, **dict(zip(labs, x))})
            txt = '/'.join(f"{l.split('_')[0]} {v * 100:.0f}" for l, v in zip(labs, x) if v >= 0.01) + '%'
            names[k] = names[k] + '\n' + txt
    ax.set_xticklabels(names, fontsize=4.2, rotation=90)
    pd.DataFrame(dec).to_csv(args.out_tables_prefix + '_mixed_deconvolution.tsv', sep='\t', index=False)
    ax.set_title('Cell-line model (trained on R0418) applied to other runs, panel versions and mixed wells',
                 loc='left', fontweight='bold', pad=14)
    st.save_panel(fig, args.panel_dir, 'Fig8_C_composition')

    # D: APSO top features (4-class QC model)
    top = pd.read_csv(args.apso_prefix + '_top10.tsv', sep='\t')
    top = top[top['rank'] <= args.top]
    imp = pd.read_csv(args.apso_prefix + '_importance.tsv', sep='\t', index_col=0)
    feats = list(dict.fromkeys(top.feature))
    classes = [c for c in imp.columns if not c.startswith('obs_')]
    fig, axes = st.new_panel_grid(3.6, 3.2, 1, 2, gridspec_kw={'width_ratios': [2, 1], 'wspace': 0.15})
    ax, ax2 = axes[0]
    I = imp.loc[feats, classes]
    I = I.div(I.abs().max(axis=0), axis=1)
    im = ax.imshow(I.values, aspect='auto', cmap=st.DIVERGING, vmin=-1, vmax=1)
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels([st.short_name(f) for f in feats], fontsize=4.2)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([c.split('_')[0] for c in classes], fontsize=5.5)
    ax.set_title('APSO importance (scaled)', loc='left', fontweight='bold')
    O = imp.loc[feats, [f'obs_{c}' for c in classes]]
    im2 = ax2.imshow(O.values, aspect='auto', cmap=st.DIVERGING, vmin=-2, vmax=2)
    ax2.set_yticks([])
    ax2.set_xticks(range(len(classes)))
    ax2.set_xticklabels([c.split('_')[0] for c in classes], fontsize=5, rotation=90)
    ax2.set_title('Observed log₂ ratio', fontsize=6)
    cb = fig.colorbar(im2, ax=ax2, fraction=0.08, pad=0.05)
    cb.ax.tick_params(labelsize=5)
    st.save_panel(fig, args.panel_dir, 'Fig8_E_apso_importance')
    # E: APSO quality
    fig, ax = st.new_panel(1.5, 2.2)
    q = pd.read_csv(args.apso_prefix + '_quality.tsv', sep='\t')
    x = np.arange(len(q))
    ax.bar(x - 0.2, q.frac_gbest_p90, width=0.4, color='#52514e', label='converged')
    ax.bar(x + 0.2, q.split_half_r, width=0.4, color='#c9c8c3', label='split-half r')
    ax.set_xticks(x)
    ax.set_xticklabels([c.split('_')[0] for c in q['class']], fontsize=5, rotation=90)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=4.5, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    ax.set_title('APSO quality', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig8_D_apso_quality')
    agree = (np.sign(top.importance) == np.sign(top.observed_log2_ratio)).mean()
    print(pd.DataFrame(rows).pivot(index='task', columns='model', values='acc').round(3))
    print(f'APSO top features with positive observed log2 ratio: {(top.observed_log2_ratio > 0).mean():.2f}')


if __name__ == '__main__':
    main()
