#!/usr/bin/env python
"""Figure 7: subcellular (nuclear vs whole-cell) quantification and H2O2-induced redistribution.

Nuclear fraction per well = summed nuclear-compartment counts / summed whole-cell counts (QC-passing cells).
Nuclear enrichment = nuclear fraction / median nuclear-area fraction of the well (uniform-signal expectation).
Redistribution: logit(nuclear fraction) of each well is centered on the median over targets of the same modality in
that well, so that tests address target-specific redistribution rather than well-wide shifts in nuclear share (for
example from nuclear segmentation or cell spreading). Per cell line and target, centered logit ~ run + time (OLS on
wells); residual variances are moderated across targets with an empirical-Bayes prior as in limma (squeezeVar without
covariate: pooled variance and total df capped at the pooled residual df when the prior df is infinite), giving
moderated t-statistics; P-values are BH-adjusted within each cell line x contrast. Uncentered effects are also reported.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st
import targets as tg

# literature-expected predominant localization (UniProt / Human Protein Atlas)
EXPECTED = {
    'nuclear': ['p53', 'phosS46-p53', 'Rb', 'phosS807-Rb', 'cMyc', 'phosS62-cMyc', 'JunD', 'phosS100-JunD_phosS73-cJun',
                'cFOS', 'phosS32-cFos', 'CREB', 'phosS133-CREB', 'Chk1', 'phosS317-Chk1', 'ATM', 'phosS1981-ATM', 'p27', 'phosS10-p27'],
    'cytoplasmic': ['HSP60', 'Bcl2', 'AKT1', 'phosS473-AKT1', 'RAF1', 'phosS259-Raf1', 'MEK1', 'phosS298-MEK1', 'PAK1',
                    'phosT212-PAK1', 'HSP70', 'TAK1', 'phosS439-TAK1', 'phosT197-PKA', 'phosS393-PDPK1'],
}


def fit_fdist(s2, d):
    """limma fitFDist (method of moments on log variances) -> prior df d0 and prior variance s0^2."""
    s2 = s2[np.isfinite(s2) & (s2 > 0)]
    z = np.log(s2)
    e = z - special.digamma(d / 2) + np.log(d / 2)
    emean, evar = e.mean(), e.var(ddof=1) - special.polygamma(1, d / 2)
    if evar <= 0:
        return np.inf, s2.mean()  # limma fitFDist without covariate: pooled variance when d0 is infinite
    d0 = 2 * optimize.brentq(lambda x: special.polygamma(1, x) - evar, 1e-6, 1e6)
    s02 = np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2))
    return d0, s02


def moderated_lm(Y, design, contrasts):
    """Y: wells x targets; design: wells x p; contrasts: dict name -> column index. Returns long DataFrame."""
    X = design.values.astype(float)
    XtXi = np.linalg.pinv(X.T @ X)
    B = XtXi @ X.T @ Y.values
    R = Y.values - X @ B
    d = X.shape[0] - np.linalg.matrix_rank(X)
    s2 = (R ** 2).sum(0) / d
    d0, s02 = fit_fdist(s2, d)
    s2p = np.full_like(s2, s02) if np.isinf(d0) else (d0 * s02 + d * s2) / (d0 + d)
    dfp = min(d + d0, d * Y.shape[1])  # limma eBayes: df.total capped at the pooled residual df
    out = []
    for name, j in contrasts.items():
        se = np.sqrt(s2p * XtXi[j, j])
        t = B[j] / se
        p = 2 * stats.t.sf(np.abs(t), dfp)
        out.append(pd.DataFrame({'feature': Y.columns, 'contrast': name, 'delta_logit': B[j], 't_mod': t, 'pvalue': p,
                                 'df_prior': d0, 'df_resid': d}))
    return pd.concat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sums', required=True)
    ap.add_argument('--qc_dir', required=True)
    ap.add_argument('--harmonized_dir', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--panel_dir', required=True, help='folder for the per-panel SVG files')
    ap.add_argument('--out_table', required=True)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--de', required=True, help='whole-cell DE table (H2O2 time course)')
    ap.add_argument('--de_extended', required=True, help='whole-cell DE table (A549 extended)')
    args = ap.parse_args()
    st.apply()

    feats = tg.target_level([l.strip() for l in open(args.features) if l.strip()])
    whole = [f for f in feats if '_Nuclear' not in f and '.CP' not in f]
    nucname = {f: f.replace('.', '_Nuclear.', 1) if False else f.rsplit('.', 1)[0] + '_Nuclear.' + f.rsplit('.', 1)[1] for f in whole}
    ws = pd.read_csv(args.sums, sep='\t')
    ws = ws[ws.cell_line.isin(st.CELL_LINES) & ws['use'].isin(['main', 'multistress']) & ws.treatment.isin(['none', 'H2O2'])].reset_index(drop=True)

    # nuclear-area fraction per well (panel-v2 runs report NuclearArea)
    naf = {}
    for run in ws.run_id.unique():
        h = pd.read_parquet(os.path.join(args.harmonized_dir, f'{run}.parquet'), columns=['Well', 'Cell', 'Area'] +
                            (['NuclearArea'] if run != 'R0927' else []))
        if 'NuclearArea' not in h:
            continue
        q = pd.read_parquet(os.path.join(args.qc_dir, f'{run}_qc.parquet'), columns=['Well', 'Cell', 'pass_qc'])
        h = h.merge(q, on=['Well', 'Cell'])
        h = h[h.pass_qc]
        for w, d in h.groupby('Well'):
            naf[(run, w)] = float(np.median(d.NuclearArea / d.Area))
    ws['nuc_area_frac'] = [naf.get((r, w), np.nan) for r, w in zip(ws.run_id, ws.Well)]

    frac = pd.DataFrame({f: ws[nucname[f]] / ws[f] for f in whole})
    frac = frac.clip(1e-4, 1 - 1e-4)
    enrich = frac.div(ws['nuc_area_frac'], axis=0)

    # ---- baseline enrichment (untreated, R0418/R0421)
    base = (ws.time_min == 0) & ws.run_id.isin(['R0418', 'R0421'])
    be = np.log2(enrich[base]).groupby(ws.loc[base, 'cell_line']).mean().T
    be['mean'] = be.mean(axis=1)
    be['modality'] = ['protein' if f.endswith('.B01') else 'RNA' for f in be.index]
    be['target'] = [f.rsplit('.', 1)[0] for f in be.index]
    be['expected'] = be.target.map({t: k for k, v in EXPECTED.items() for t in v}).fillna('')

    # ---- redistribution: H2O2 time course (3 runs) and A549 extended
    res = []
    for label, runs, lines in [('H2O2_timecourse', ['R0927', 'R0418', 'R0421'], st.CELL_LINES),
                               ('A549_extended', ['R0927', 'R0418', 'R0421', 'R0716A', 'R0819A'], ['A549'])]:
        for cl in lines:
            m = (ws.cell_line == cl) & ws.run_id.isin(runs)
            Y = np.log(frac[m] / (1 - frac[m]))
            Y = Y.loc[:, ws.loc[m, whole].min() >= 20]  # require >= 20 counts in every well
            prot = Y.columns.str.endswith('.B01')
            Yc = Y.copy()
            for mask in (prot, ~prot):  # center each well on the median target of the same modality
                Yc.loc[:, mask] = Y.loc[:, mask].sub(Y.loc[:, mask].median(axis=1), axis=0)
            meta = ws.loc[m, ['run_id', 'time_min']]
            design = pd.get_dummies(meta.run_id, drop_first=True).astype(float)
            design.insert(0, 'intercept', 1.0)
            for t in sorted(meta.time_min.unique()):
                if t:
                    design[f't{t}'] = (meta.time_min == t).astype(float)
            cons = {f'{t}_vs_0': list(design.columns).index(f't{t}') for t in sorted(meta.time_min.unique()) if t}
            r = moderated_lm(Yc.reset_index(drop=True), design.reset_index(drop=True), cons)
            X = design.values.astype(float)
            Bu = np.linalg.pinv(X.T @ X) @ X.T @ Y.values  # uncentered effects (same design)
            r.insert(r.columns.get_loc('delta_logit') + 1, 'delta_logit_uncentered',
                     np.concatenate([Bu[j] for j in cons.values()]))
            r.insert(0, 'cell_line', cl)
            r.insert(0, 'analysis', label)
            res.append(r)
    res = pd.concat(res, ignore_index=True)
    res['padj'] = res.groupby(['analysis', 'cell_line', 'contrast']).pvalue.transform(lambda p: multipletests(p, method='fdr_bh')[1])
    res['modality'] = np.where(res.feature.str.endswith('.B01'), 'protein', 'RNA')
    res['target'] = res.feature.str.rsplit('.', n=1).str[0]
    res.to_csv(args.out_table, sep='\t', index=False)
    be.to_csv(args.out_table.replace('.tsv', '_baseline.tsv'), sep='\t')

    # ---------------- compartment-resolved fold changes (A549, four runs at 5/15 min)
    rna = [f for f in whole if not f.endswith('.B01')]
    a = ws[(ws.cell_line == 'A549') & ws.run_id.isin(['R0418', 'R0421', 'R0716A', 'R0819A'])]
    rows = []
    for run, d in a.groupby('run_id'):
        d = d.groupby('time_min').sum(numeric_only=True)            # pools duplicate mock wells
        tot = d[rna].sum(1)
        N = d[[nucname[f] for f in rna]].div(tot, axis=0)
        N.columns = rna
        Cy = (d[rna] - d[[nucname[f] for f in rna]].values).div(tot, axis=0)
        for t in [5, 15]:
            rows.append(pd.DataFrame({'run': run, 'time_min': t, 'feature': rna,
                                      'lfc_nuclear': np.log2((N.loc[t] + 1e-7) / (N.loc[0] + 1e-7)).values,
                                      'lfc_cytoplasmic': np.log2((Cy.loc[t] + 1e-7) / (Cy.loc[0] + 1e-7)).values}))
    comp = pd.concat(rows).groupby(['time_min', 'feature'])[['lfc_nuclear', 'lfc_cytoplasmic']].mean().reset_index()
    comp.to_csv(args.out_table.replace('.tsv', '_compartment_lfc_A549.tsv'), sep='\t', index=False)

    # ---------------- figure
    # A: protein nuclear enrichment, centered within cell line
    pb = be[be.modality == 'protein'].copy()
    for cl in st.CELL_LINES:
        pb[cl] = pb[cl] - pb[cl].median()
    pb['centered'] = pb[st.CELL_LINES].mean(axis=1)
    pb = pb.sort_values('centered')
    fig, ax = st.new_panel(5.0, 2.5)
    cols = pb.expected.map({'nuclear': '#52514e', 'cytoplasmic': '#c9c8c3'}).fillna('#ffffff')
    ax.bar(range(len(pb)), pb['centered'], color=cols, edgecolor=st.INK_2, linewidth=0.4, width=0.75)
    for cl in st.CELL_LINES:
        ax.scatter(range(len(pb)), pb[cl], s=3, color=st.CELL_COLORS[cl], zorder=3)
    ax.set_xticks(range(len(pb)))
    ax.set_xticklabels([st.short_name(t) for t in pb.target], rotation=90, fontsize=4.5)
    ax.axhline(0, color=st.INK_2, linewidth=0.6)
    ax.set_ylabel('Nuclear enrichment\n(log₂, centered within cell line)')
    nuc, cyt = pb.loc[pb.expected == 'nuclear', 'centered'], pb.loc[pb.expected == 'cytoplasmic', 'centered']
    u = stats.mannwhitneyu(nuc, cyt, alternative='greater')
    auc = u.statistic / (len(nuc) * len(cyt))
    ax.text(0.02, 0.95, f'expected nuclear vs cytoplasmic: AUC = {auc:.2f}, one-sided P = {u.pvalue:.1e}',
            transform=ax.transAxes, fontsize=5.5, va='top')
    hl = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor=st.INK_2, linewidth=0.4) for c in ['#52514e', '#c9c8c3', '#ffffff']]
    hl += [plt.Line2D([], [], marker='o', linestyle='', color=st.CELL_COLORS[c], markersize=3) for c in st.CELL_LINES]
    ax.legend(hl, ['expected nuclear', 'expected cytoplasmic', 'mixed / unassigned'] + st.CELL_LINES, fontsize=4.8,
              loc='lower right', ncol=2)
    ax.set_title('Protein localization, untreated cells', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig7_A_protein_localization')

    # B: nuclear vs cytoplasmic fold change of significantly changed transcripts (A549, 15 min)
    de_ext = pd.read_csv(args.de_extended, sep='\t')
    fig, ax = st.new_panel(2.0, 2.3)
    stats_b = {}
    for k, (sign, name, colr) in enumerate([(-1, 'decreased', '#2a78d6'), (1, 'increased', '#e34948')]):
        f = de_ext[(de_ext.contrast == '15_vs_0') & (de_ext.padj < args.alpha) & (de_ext.modality == 'RNA') &
                   (np.sign(de_ext.log2FoldChange) == sign)].feature
        d = comp[(comp.time_min == 15) & comp.feature.isin(f)]
        x0 = 3 * k
        for _, r_ in d.iterrows():
            ax.plot([x0, x0 + 1], [r_.lfc_nuclear, r_.lfc_cytoplasmic], color=colr, alpha=0.25, linewidth=0.5)
        ax.boxplot([d.lfc_nuclear, d.lfc_cytoplasmic], positions=[x0, x0 + 1], widths=0.5, showfliers=False,
                   medianprops={'color': st.INK, 'linewidth': 1})
        w = stats.wilcoxon(d.lfc_nuclear, d.lfc_cytoplasmic)
        stats_b[name] = (len(d), d.lfc_nuclear.median(), d.lfc_cytoplasmic.median(), w.pvalue)
        ax.text(x0 + 0.5, 1.02, f'{name}\n(n = {len(d)}; P = {w.pvalue:.0e})', transform=ax.get_xaxis_transform(),
                ha='center', fontsize=5)
    ax.set_xticks([0, 1, 3, 4])
    ax.set_xticklabels(['nuc', 'cyto', 'nuc', 'cyto'], fontsize=5.5)
    ax.axhline(0, color=st.GRID, linewidth=0.6)
    ax.set_ylabel('log₂ FC, 15 min vs 0 (A549, 4 runs)')
    ax.set_title('Compartment-resolved change', loc='left', fontweight='bold', pad=18)
    st.save_panel(fig, args.panel_dir, 'Fig7_B_compartment_change')

    # C: coupling of whole-cell change and nuclear-fraction change (Spearman rho), per line x time
    de_tc = pd.read_csv(args.de, sep='\t')
    mm = de_tc.merge(res[res.analysis == 'H2O2_timecourse'], on=['cell_line', 'contrast', 'feature'], suffixes=('', '_nf'))
    mm = mm[mm.modality == 'RNA']
    fig, ax = st.new_panel(2.6, 2.0)
    rho = mm.groupby(['cell_line', 'contrast']).apply(lambda d: stats.spearmanr(d.log2FoldChange, d.delta_logit)[0],
                                                       include_groups=False).unstack()
    rho = rho.loc[st.CELL_LINES, ['5_vs_0', '15_vs_0', '30_vs_0']]
    im = ax.imshow(rho.values, cmap=st.DIVERGING, vmin=-0.6, vmax=0.6)
    for i in range(rho.shape[0]):
        for j in range(rho.shape[1]):
            ax.text(j, i, f'{rho.values[i, j]:.2f}', ha='center', va='center', fontsize=5.5,
                    color='white' if abs(rho.values[i, j]) > 0.4 else st.INK)
    ax.set_xticks(range(3))
    ax.set_xticklabels(['5 min', '15 min', '30 min'])
    ax.set_yticks(range(4))
    ax.set_yticklabels(st.CELL_LINES)
    for t_, cl in zip(ax.get_yticklabels(), st.CELL_LINES):
        t_.set_color(st.CELL_COLORS[cl])
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label('ρ', fontsize=5)
    cb.ax.tick_params(labelsize=5)
    ax.set_title('Whole-cell change vs\nnuclear-fraction change (RNA)', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'Fig7_C_rho_heatmap')

    # D: exemplar nuclear-fraction trajectories (A549 extended model, per-run points)
    ex = ['NR4A1.B07', 'DDIT3.B07', 'MAPK8IP2.B06']
    m = (ws.cell_line == 'A549') & ws.run_id.isin(['R0927', 'R0418', 'R0421', 'R0716A', 'R0819A'])
    for k, f in enumerate(ex):
        fig, ax = st.new_panel(1.4, 1.4)
        fr = frac.loc[m, f]
        lg = np.log(fr / (1 - fr))
        meta = ws.loc[m, ['run_id', 'time_min']]
        dl = lg - lg.groupby(meta.run_id).transform(lambda v: v[meta.loc[v.index, 'time_min'] == 0].mean())
        ax.scatter(meta.time_min, dl, s=6, color=st.CELL_COLORS['A549'], edgecolors='white', linewidths=0.3)
        mean = dl.groupby(meta.time_min).mean()
        ax.plot(mean.index, mean.values, color=st.CELL_COLORS['A549'], linewidth=1.2)
        ax.axhline(0, color=st.GRID, linewidth=0.6, zorder=0)
        ax.set_xticks([0, 5, 15, 30])
        ax.set_xlabel('min H₂O₂')
        nm = f.rsplit('.', 1)[0]
        ax.set_title(f'A549, $\\it{{{nm}}}$', fontsize=6.5)
        ax.set_ylabel('Δ logit nuclear fraction\n(vs same-run 0 min)')
        st.save_panel(fig, args.panel_dir, f'Fig7_D_{nm}')
    print('compartment test (15 min, A549):', {k: tuple(np.round(v, 4)) for k, v in stats_b.items()})
    print('rho matrix:\n', rho.round(2))
    print(f'baseline AUC (centered) nuclear vs cytoplasmic = {auc:.2f} (P = {u.pvalue:.2e})')
    print(res[res.padj < args.alpha].groupby(['analysis', 'cell_line', 'contrast', 'modality']).size().to_string())


if __name__ == '__main__':
    main()
