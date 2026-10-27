#!/usr/bin/env python
"""Supplemental Table 4: quantitative evidence that the acute H2O2 response is largely independent of
cell-cycle phase.

a   Equivalence (TOST) of segment-specific log2 fold changes (G2/M vs G1, and all three pairwise differences) for
    responsive targets, from the PyDESeq2 segment estimates (Table4_phase_dependence.tsv; SE of a difference =
    sqrt(se1^2 + se2^2), conservative because segments share wells).
a'  Within-well paired test: per well, counts are summed per segment, converted to log2 CPM within modality (prior
    count 0.5) and differenced between segments of the same well, so that well-level technical variation cancels.
    Per cell line and target, the difference is modeled across wells as d ~ run + time (least squares) with residual
    variances moderated by an empirical-Bayes prior (limma method of moments); the time coefficient equals
    log2FC(segment B) - log2FC(segment A). Equivalence by TOST; significance two-sided, BH within line x contrast.
b   Variance decomposition of segment-resolved fold changes (4 lines x 3 segments per target) into line, segment and
    residual sums of squares, pooled over responsive targets, and compared with the sums expected from estimation
    noise alone; also for the immediate-early (IEG) score.
c   Bootstrap (cells within wells, and runs) of the G2/M - G1 difference in IEG-score log2 fold change.
d   IEG response by phase expressed as counts per cell and per unit cell area, relative to G1.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st
import targets as tg

SEGMENTS = ['G1', 'S', 'G2/M']
PAIRS = [('G1', 'S'), ('G1', 'G2/M'), ('S', 'G2/M')]
IEG = ['FOS.B04', 'JUN.B02', 'DDIT3.B07', 'DUSP1.B03', 'NR4A1.B07']
Z90 = stats.norm.ppf(0.95)


def segment(pos):
    return np.where((pos >= 0.85) | (pos < 0.15), 'G1', np.where(pos < 0.5, 'S', 'G2/M'))


def responsive_set(het, de, ct, alpha=0.05):
    """Targets responsive (whole-cell DE, FDR < alpha) in at least one line for this contrast."""
    return set(de[(de.contrast == ct) & (de.padj < alpha)].feature)


def variance_decomposition(het, de):
    rows, pooled = [], []
    for ct in ['5_vs_0', '15_vs_0', '30_vs_0']:
        feats = responsive_set(het, de, ct)
        h = het[(het.contrast == ct) & het.feature.isin(feats)]
        for f, g in h.groupby('feature'):
            if g.cell_line.nunique() < 4:
                continue
            g = g.set_index('cell_line').loc[st.CELL_LINES]
            X = g[['lfc_G1', 'lfc_S', 'lfc_G2/M']].values  # 4 x 3
            S2 = (g[['se_G1', 'se_S', 'se_G2/M']].values ** 2).mean()
            grand = X.mean()
            ss_line = 3 * ((X.mean(1) - grand) ** 2).sum()
            ss_seg = 4 * ((X.mean(0) - grand) ** 2).sum()
            ss_tot = ((X - grand) ** 2).sum()
            ss_res = ss_tot - ss_line - ss_seg
            rows.append({'contrast': ct, 'feature': f, 'ss_line': ss_line, 'ss_segment': ss_seg, 'ss_residual': ss_res,
                         'ss_total': ss_tot, 'noise_line': 3 * S2, 'noise_segment': 2 * S2, 'noise_residual': 6 * S2})
    return pd.DataFrame(rows)


def load_cells(cells_path, store, harm_dir, features):
    c = pd.read_parquet(cells_path)
    c['segment'] = segment(c.cc_position.values)
    feats = [l.strip() for l in open(features) if l.strip()]
    rna = [f for f in feats if '_Nuclear' not in f and '.CP' not in f and not f.endswith('.B01')]
    s = pd.read_parquet(store, columns=['run_id', 'Well', 'Cell'] + rna)
    s = s.merge(c[['run_id', 'Well', 'Cell']], on=['run_id', 'Well', 'Cell'])
    lib = s[rna].fillna(0).sum(1).clip(lower=1)
    x = s[['run_id', 'Well', 'Cell']].copy()
    x['lib'] = lib.values
    x['ieg'] = s[IEG].fillna(0).sum(1).values
    del s
    c = c.merge(x, on=['run_id', 'Well', 'Cell'], how='left')
    areas = []
    for r in c.run_id.unique():
        a = pd.read_parquet(os.path.join(harm_dir, f'{r}.parquet'), columns=['Cell', 'Well', 'Area'])
        a['run_id'] = r
        areas.append(a)
    c = c.merge(pd.concat(areas), on=['run_id', 'Well', 'Cell'], how='left')
    c['ieg_score'] = c.ieg / c.lib * 1e4
    c['ieg_per_area'] = c.ieg / c.Area * 1e3  # counts per 1,000 px (within-run comparisons only)
    return c


def lfc_by_segment(d, t, value):
    """log2 ratio of means (treated / untreated), per run, averaged over runs."""
    out = {}
    for seg in SEGMENTS:
        v = []
        for r, g in d.groupby('run_id'):
            x1 = g[(g.time_min == t) & (g.segment == seg)][value]
            x0 = g[(g.time_min == 0) & (g.segment == seg)][value]
            v.append(np.log2(x1.mean() / x0.mean()))
        out[seg] = np.mean(v)
    return out


def bootstrap_ieg(c, nboot, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for ct, runs in [('15_vs_0', ['R0418', 'R0421']), ('30_vs_0', ['R0927'])]:
        t = int(ct.split('_')[0])
        for cl in st.CELL_LINES:
            d = c[(c.cell_line == cl) & c.run_id.isin(runs) & c.time_min.isin([0, t])]
            groups = {k: g.ieg_score.values for k, g in d.groupby(['run_id', 'time_min', 'segment'])}
            point = lfc_by_segment(d, t, 'ieg_score')
            cells_only, hier = [], []
            for b in range(nboot):
                for mode, store in [('cells', cells_only), ('hier', hier)]:
                    rr = runs if mode == 'cells' else list(rng.choice(runs, len(runs)))
                    seg_l = {}
                    for seg in SEGMENTS:
                        v = []
                        for r in rr:
                            x1 = groups[(r, t, seg)]
                            x0 = groups[(r, 0, seg)]
                            v.append(np.log2(rng.choice(x1, len(x1)).mean() / rng.choice(x0, len(x0)).mean()))
                        seg_l[seg] = np.mean(v)
                    store.append([seg_l['G2/M'] - seg_l['G1'], max(seg_l.values()) - min(seg_l.values())])
            co, hi = np.array(cells_only), np.array(hier)
            rows.append({'contrast': ct, 'cell_line': cl, 'lfc_G1': point['G1'], 'lfc_S': point['S'], 'lfc_G2M': point['G2/M'],
                         'diff_G2M_minus_G1': point['G2/M'] - point['G1'],
                         'ci95_cells_lo': np.percentile(co[:, 0], 2.5), 'ci95_cells_hi': np.percentile(co[:, 0], 97.5),
                         'ci95_hier_lo': np.percentile(hi[:, 0], 2.5), 'ci95_hier_hi': np.percentile(hi[:, 0], 97.5),
                         'max_range': max(point.values()) - min(point.values()),
                         'max_range_ci95_hi_cells': np.percentile(co[:, 1], 97.5)})
    return pd.DataFrame(rows)


def size_scaling(c):
    rows = []
    for ct, runs in [('15_vs_0', ['R0418', 'R0421']), ('30_vs_0', ['R0927'])]:
        t = int(ct.split('_')[0])
        for cl in st.CELL_LINES:
            for r in runs:
                d = c[(c.cell_line == cl) & (c.run_id == r)]
                g1area = d[(d.time_min == 0) & (d.segment == 'G1')].Area.median()
                g1lib = d[(d.time_min == 0) & (d.segment == 'G1')].lib.median()
                for seg in SEGMENTS:
                    x0 = d[(d.time_min == 0) & (d.segment == seg)]
                    x1 = d[(d.time_min == t) & (d.segment == seg)]
                    rows.append({'contrast': ct, 'cell_line': cl, 'run_id': r, 'segment': seg,
                                 'area_rel_G1': x0.Area.median() / g1area, 'rna_rel_G1': x0.lib.median() / g1lib,
                                 'ieg_counts_0': x0.ieg.mean(), 'ieg_counts_t': x1.ieg.mean(),
                                 'delta_counts': x1.ieg.mean() - x0.ieg.mean(),
                                 'delta_per_area': x1.ieg_per_area.mean() - x0.ieg_per_area.mean(),
                                 'lfc_counts': np.log2(x1.ieg.mean() / x0.ieg.mean()),
                                 'lfc_per_area': np.log2(x1.ieg_per_area.mean() / x0.ieg_per_area.mean()),
                                 'lfc_score': np.log2(x1.ieg_score.mean() / x0.ieg_score.mean())})
    df = pd.DataFrame(rows)
    df = df.groupby(['contrast', 'cell_line', 'segment'], sort=False).mean(numeric_only=True).reset_index()
    for k in ['delta_counts', 'delta_per_area']:
        df[k + '_rel_G1'] = df[k] / df.groupby(['contrast', 'cell_line'])[k].transform(lambda s: s.iloc[0])
    return df


def fit_fdist(s2, df):
    """limma fitFDist (method of moments): prior df d0 and scale s0^2."""
    s2 = s2[np.isfinite(s2) & (s2 > 0)]
    z = np.log(s2)
    e = z - special.digamma(df / 2) + np.log(df / 2)
    emean = e.mean()
    evar = e.var(ddof=1) - special.polygamma(1, df / 2)
    if evar <= 0:
        return np.inf, np.exp(emean)
    d0 = 2 * optimize.brentq(lambda x: special.polygamma(1, x) - evar, 1e-8, 1e8)
    s02 = np.exp(emean + special.digamma(d0 / 2) - np.log(d0 / 2))
    return d0, s02


def paired_tests(cells_path, store, features, de):
    """Within-well paired test (see module docstring, part a')."""
    feats = [l.strip() for l in open(features) if l.strip()]
    whole = tg.target_level([f for f in feats if '_Nuclear' not in f and '.CP' not in f])
    c = pd.read_parquet(cells_path)
    c['segment'] = segment(c.cc_position.values)
    s = tg.collapse(pd.read_parquet(store, columns=['run_id', 'Well', 'Cell'] + tg.probe_level(whole)))
    c = c.merge(s, on=['run_id', 'Well', 'Cell'], how='left')
    c[whole] = c[whole].fillna(0)
    sums = c.groupby(['cell_line', 'run_id', 'Well', 'time_min', 'segment'])[whole].sum()
    del c, s
    rna = [f for f in whole if not f.endswith('.B01')]
    prot = [f for f in whole if f.endswith('.B01')]
    lcpm = pd.concat([np.log2((sums[F] + 0.5).div(sums[F].sum(1) + 1, axis=0) * 1e6) for F in (rna, prot)], axis=1)
    lcpm = lcpm.reset_index()

    rows = []
    for cl in st.CELL_LINES:
        L = lcpm[lcpm.cell_line == cl]
        wells = L[['run_id', 'Well', 'time_min']].drop_duplicates().sort_values(['run_id', 'time_min']).reset_index(drop=True)
        X = pd.get_dummies(wells.run_id, drop_first=True).astype(float)
        T = pd.get_dummies(wells.time_min.astype(str), prefix='t').astype(float).drop(columns='t_0')
        X = pd.concat([pd.Series(1.0, index=wells.index, name='int'), X, T], axis=1)
        XtXi = np.linalg.inv(X.T.values @ X.values)
        df_res = len(wells) - X.shape[1]
        for a, b in PAIRS:
            A = L[L.segment == a].set_index(['run_id', 'Well'])[whole]
            B = L[L.segment == b].set_index(['run_id', 'Well'])[whole]
            idx = list(zip(wells.run_id, wells.Well))
            D = (B.loc[idx] - A.loc[idx]).values  # wells x targets
            beta = XtXi @ X.values.T @ D
            resid = D - X.values @ beta
            s2 = (resid ** 2).sum(0) / df_res
            d0, s02 = fit_fdist(s2, df_res)
            s2post = (d0 * s02 + df_res * s2) / (d0 + df_res) if np.isfinite(d0) else np.full_like(s2, s02)
            dft = df_res + (d0 if np.isfinite(d0) else 1e6)
            tq = stats.t.ppf(0.95, dft)
            for tcol in [x for x in X.columns if x.startswith('t_')]:
                j = list(X.columns).index(tcol)
                se = np.sqrt(s2post * XtXi[j, j])
                ct = f"{tcol[2:]}_vs_0"
                for k, f in enumerate(whole):
                    rows.append({'cell_line': cl, 'contrast': ct, 'pair': f'{b}-{a}', 'feature': f, 'diff': beta[j, k],
                                 'se': se[k], 'lo90': beta[j, k] - tq * se[k], 'hi90': beta[j, k] + tq * se[k],
                                 'df_total': dft, 'd0': d0})
    r = pd.DataFrame(rows)
    resp = de[de.padj < 0.05][['cell_line', 'contrast', 'feature']]
    anyresp = resp[['contrast', 'feature']].drop_duplicates().assign(resp_any=True)
    r = r.merge(anyresp, on=['contrast', 'feature'], how='left').fillna({'resp_any': False})
    r = r.merge(resp.assign(resp_line=True), on=['cell_line', 'contrast', 'feature'], how='left').fillna({'resp_line': False})
    rr = r[r.resp_any]
    out = []
    for (ct, cl), g in rr.groupby(['contrast', 'cell_line']):
        w = g.pivot(index='feature', columns='pair', values=['lo90', 'hi90', 'diff', 'se'])
        rl = g.drop_duplicates('feature').set_index('feature').resp_line
        for subset, mask in [('responsive_any_line', np.ones(len(w), bool)), ('responsive_in_line', rl.loc[w.index].values)]:
            ww = w[mask]
            if not len(ww):
                continue
            rec = {'contrast': ct, 'cell_line': cl, 'subset': subset, 'n': len(ww),
                   'median_abs_diff_G2M_G1': ww['diff']['G2/M-G1'].abs().median(),
                   'median_se_G2M_G1': ww['se']['G2/M-G1'].median(), 'median_mdd80': 2.8 * ww['se']['G2/M-G1'].median()}
            for m in (0.25, 0.5):
                g1 = (ww['lo90']['G2/M-G1'] > -m) & (ww['hi90']['G2/M-G1'] < m)
                allp = np.all([(ww['lo90'][p] > -m) & (ww['hi90'][p] < m) for p in ww['lo90'].columns], axis=0)
                rec[f'frac_equiv_G2M_G1_{m}'] = g1.mean()
                rec[f'frac_equiv_allpairs_{m}'] = allp.mean()
                rec[f'n_nonequiv_{m}'] = int(((ww['lo90']['G2/M-G1'] > m) | (ww['hi90']['G2/M-G1'] < -m)).sum())
            out.append(rec)
    out = pd.DataFrame(out)
    print(out.round(3).to_string())
    print('prior df per cell line/pair:', r.groupby(['cell_line', 'pair']).d0.first().round(1).to_dict())
    ne = rr[(rr.pair == 'G2/M-G1') & ((rr.lo90 > 0.25) | (rr.hi90 < -0.25))]
    print('== non-equivalent at 0.25 (G2/M-G1) ==')
    print(ne[['contrast', 'cell_line', 'feature', 'resp_line', 'diff', 'se']].round(3).to_string())
    # significance of phase dependence in the paired model (two-sided, BH within line x contrast)
    g = rr[rr.pair == 'G2/M-G1'].copy()
    g['p'] = 2 * stats.t.sf(np.abs(g['diff'] / g['se']), g.df_total)
    g['padj'] = g.groupby(['cell_line', 'contrast']).p.transform(lambda p: multipletests(p, method='fdr_bh')[1])
    print('== paired G2/M-G1 significant (FDR<0.05) ==')
    print(g[g.padj < 0.05][['contrast', 'cell_line', 'feature', 'resp_line', 'diff', 'se', 'padj']].round(4).to_string())
    return out, g




def equivalence_simple(h, de, margins):
    rows = []
    for ct in ['5_vs_0', '15_vs_0', '30_vs_0']:
        feats = responsive_set(None, de, ct)
        resp_line = set(map(tuple, de[(de.contrast == ct) & (de.padj < 0.05)][['cell_line', 'feature']].values))
        g = h[(h.contrast == ct) & h.feature.isin(feats)]
        for r in g.to_dict('records'):
            lfc = {'G1': r['lfc_G1'], 'S': r['lfc_S'], 'G2/M': r['lfcG2M']}
            se = {'G1': r['se_G1'], 'S': r['se_S'], 'G2/M': r['seG2M']}
            if any(pd.isna(v) for v in list(lfc.values()) + list(se.values())):
                continue
            out = {'contrast': ct, 'cell_line': r['cell_line'], 'feature': r['feature'],
                   'responsive_in_line': (r['cell_line'], r['feature']) in resp_line, 'pooled_lfc': r['pooled_lfc']}
            keys = []
            for a, b in PAIRS:
                k = f'{a}-{b}'.replace('/', '')
                keys.append(k)
                diff = lfc[b] - lfc[a]
                sd = np.sqrt(se[a] ** 2 + se[b] ** 2)
                out[f'diff_{k}'], out[f'se_{k}'] = diff, sd
                out[f'lo90_{k}'], out[f'hi90_{k}'] = diff - Z90 * sd, diff + Z90 * sd
            out['mdd80_G1G2M'] = 2.8 * out['se_G1-G2M']
            out['max_abs_pairwise'] = max(abs(out[f'diff_{k}']) for k in keys)
            for m in margins:
                out[f'equiv_G1G2M_{m}'] = (out['lo90_G1-G2M'] > -m) and (out['hi90_G1-G2M'] < m)
                out[f'equiv_allpairs_{m}'] = all((out[f'lo90_{k}'] > -m) and (out[f'hi90_{k}'] < m) for k in keys)
                out[f'nonequiv_G1G2M_{m}'] = (out['lo90_G1-G2M'] > m) or (out['hi90_G1-G2M'] < -m)
            rows.append(out)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--het', required=True, help='Table4_phase_dependence.tsv')
    ap.add_argument('--de', required=True, help='Table2_pseudobulk_de_qc.tsv')
    ap.add_argument('--cells', required=True, help='data/cellcycle/cells.parquet')
    ap.add_argument('--store', required=True, help='data/ml/feature_store.parquet')
    ap.add_argument('--harm_dir', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--nboot', type=int, default=300)
    ap.add_argument('--out_prefix', required=True, help='e.g. tables/Table4_phase')
    args = ap.parse_args()
    st.apply()
    het = pd.read_csv(args.het, sep='\t')
    de = pd.read_csv(args.de, sep='\t')
    het = het.rename(columns={'lfc_G2/M': 'lfc_G2M', 'se_G2/M': 'se_G2M'})
    het['lfc_G2/M'], het['se_G2/M'] = het['lfc_G2M'], het['se_G2M']

    # a: equivalence from the segment-wise PyDESeq2 estimates (conservative)
    margins = [0.25, 0.5]
    eq = equivalence_simple(het.rename(columns={'lfc_G2M': 'lfcG2M', 'se_G2M': 'seG2M'}), de, margins)
    summ = []
    for subset, e in (('responsive_any_line', eq), ('responsive_in_line', eq[eq.responsive_in_line])):
        g = e.groupby(['contrast', 'cell_line']).agg(
            n=('feature', 'size'),
            **{f'frac_equiv_G2M_G1_{m}': (f'equiv_G1G2M_{m}', 'mean') for m in margins},
            **{f'frac_equiv_allpairs_{m}': (f'equiv_allpairs_{m}', 'mean') for m in margins},
            n_nonequiv_025=('nonequiv_G1G2M_0.25', 'sum'),
            median_se_diff=('se_G1-G2M', 'median'), median_mdd80=('mdd80_G1G2M', 'median'),
            median_abs_diff=('diff_G1-G2M', lambda x: np.median(np.abs(x)))).reset_index()
        summ.append(g.assign(subset=subset, method='segment-wise PyDESeq2 (conservative)'))
    summ = pd.concat(summ, ignore_index=True)
    summ.to_csv(args.out_prefix + '_equivalence_summary.tsv', sep='\t', index=False)
    print('== equivalence (segment-wise estimates), target responsive in that line ==')
    print(summ[summ.subset == 'responsive_in_line'].round(3).to_string())

    # a': within-well paired test
    psum, ptests = paired_tests(args.cells, args.store, args.features, de)
    psum.to_csv(args.out_prefix + '_paired_summary.tsv', sep='\t', index=False)
    ptests.to_csv(args.out_prefix + '_paired_tests.tsv', sep='\t', index=False)

    # b: variance decomposition
    vd = variance_decomposition(het.copy(), de)
    vs = []
    for ct, g in vd.groupby('contrast'):
        tot = g.ss_total.sum()
        vs.append({'contrast': ct, 'n_targets': len(g),
                   'pooled_share_line': g.ss_line.sum() / tot, 'pooled_share_segment': g.ss_segment.sum() / tot,
                   'pooled_share_residual': g.ss_residual.sum() / tot,
                   'median_share_line': (g.ss_line / g.ss_total).median(), 'median_share_segment': (g.ss_segment / g.ss_total).median(),
                   'median_share_residual': (g.ss_residual / g.ss_total).median(),
                   'segment_obs_over_noise': g.ss_segment.sum() / g.noise_segment.sum(),
                   'line_obs_over_noise': g.ss_line.sum() / g.noise_line.sum(),
                   'residual_obs_over_noise': g.ss_residual.sum() / g.noise_residual.sum()})
    vs = pd.DataFrame(vs)

    # c, d: cell level
    c = load_cells(args.cells, args.store, args.harm_dir, args.features)
    boot = bootstrap_ieg(c, args.nboot)
    boot.to_csv(args.out_prefix + '_ieg_bootstrap.tsv', sep='\t', index=False)
    print('== IEG score, G2/M - G1 log2FC difference ==')
    print(boot.round(3).to_string())
    for ct in ['15_vs_0', '30_vs_0']:
        b = boot[boot.contrast == ct].set_index('cell_line').loc[st.CELL_LINES]
        X = b[['lfc_G1', 'lfc_S', 'lfc_G2M']].values
        grand = X.mean()
        ssl, sss = 3 * ((X.mean(1) - grand) ** 2).sum(), 4 * ((X.mean(0) - grand) ** 2).sum()
        sst = ((X - grand) ** 2).sum()
        vs = pd.concat([vs, pd.DataFrame([{'contrast': ct + '_IEG_score', 'n_targets': 1, 'pooled_share_line': ssl / sst,
                                           'pooled_share_segment': sss / sst, 'pooled_share_residual': (sst - ssl - sss) / sst}])])
    vs.to_csv(args.out_prefix + '_variance.tsv', sep='\t', index=False)
    print('== variance decomposition ==')
    print(vs.round(3).to_string())
    sz = size_scaling(c)
    sz.to_csv(args.out_prefix + '_size_scaling.tsv', sep='\t', index=False)
    print('== IEG response by phase: counts, per area ==')
    print(sz[sz.contrast == '30_vs_0'][['cell_line', 'segment', 'area_rel_G1', 'rna_rel_G1', 'delta_counts_rel_G1',
                                         'delta_per_area_rel_G1']].round(3).to_string())


if __name__ == '__main__':
    main()
