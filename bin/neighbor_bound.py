#!/usr/bin/env python
"""Supplementary Figure 4C: how large a neighbor effect on the immediate-early (IEG) response can the co-cultures exclude?

Input: per-cell table from coculture_cells.py (R0927 Mix-2 and Mix-3 wells; one untreated and one 30-min H2O2 well
per mix). Focal cells: high-confidence (p > 0.95) QC-passing cells of the IEG-free classifier. Neighbors: other
cells of the same imaging tile (coordinates are tile-local; 0.48 um per pixel), QC-passing cells unless stated.

a) Published per-time slopes (MCF7 IEG score ~ number of A549 cells among the 6 nearest neighbors, capped at 5) and
   their 95% CI.
b) Stress-induced transfer: IEG ~ C(Well) + nA + nA:treated. With one well per treatment, the interaction equals
   the difference of the within-well slopes. Bounds are expressed as a fraction of the difference between the
   A549 and MCF7 IEG responses (30 vs 0 min means) in the same wells.
c) Permutation null: cell-line labels of neighbor cells shuffled within each tile (focal set fixed), 1000 times.
d) Non-independence: cluster-robust SE by tile and a linear mixed model with a tile random intercept.
e) Robustness: k = 3, 6, 10 nearest neighbors, uncapped counts, fraction of A549 among 6 neighbors, counts within
   20 and 50 um, Gaussian-kernel exposure (sigma 15 um), neighbor graph including QC-failing cells, log1p(IEG);
   reverse direction (A549 focal, MCF7 neighbors) and Mix-3 HepG2 comparisons.
f) Positive control: the same regression on held-out marker probe scores (signal spillover); minimum detectable
   interaction at 80% power from the cluster-robust SE and from the permutation SD.
"""
import argparse
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.spatial import cKDTree
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st

UM = 0.48  # um per pixel
Z80 = norm.ppf(0.975) + norm.ppf(0.8)
DEF_LABELS = {'k3': '3 nearest neighbors', 'k6_capped5 (published)': '6 nearest (capped at 5; main)',
              'k6_uncapped': '6 nearest, uncapped', 'k10': '10 nearest neighbors', 'frac_of_6': 'A549 fraction of 6 nearest',
              'radius_20um': 'within 20 µm', 'radius_30um': 'within 30 µm', 'radius_50um': 'within 50 µm',
              'kernel_sigma15um': 'Gaussian kernel, σ = 15 µm', 'kernel_sigma25um': 'Gaussian kernel, σ = 25 µm'}


def tile_groups(d):
    return {k: np.asarray(v) for k, v in d.groupby(['Well', 'Tile']).indices.items()}


def knn(d, groups, k):
    """Positional index (into d) of the k nearest other cells within the tile; -1 where the tile is too small."""
    nb = np.full((len(d), k), -1, dtype=np.int64)
    xy = d[['X', 'Y']].to_numpy(float)
    for idx in groups.values():
        kk = min(k + 1, len(idx))
        _, j = cKDTree(xy[idx]).query(xy[idx], k=kk)
        nb[idx, :kk - 1] = idx[j[:, 1:]]
    return nb


def exposure(d, groups, lab_is, mode, k=6, r_um=None, sigma_um=15.0, cap=None):
    """A549 (or other) exposure of every cell in d; lab_is is a boolean array (neighbor of the counted type)."""
    xy = d[['X', 'Y']].to_numpy(float)
    e = np.zeros(len(d))
    for idx in groups.values():
        tree = cKDTree(xy[idx])
        if mode in ('knn', 'frac'):
            kk = min(k + 1, len(idx))
            _, j = tree.query(xy[idx], k=kk)
            c = lab_is[idx][j[:, 1:]].sum(1)
            e[idx] = c / (kk - 1) if mode == 'frac' else c
        elif mode == 'radius':
            pairs = tree.query_ball_point(xy[idx], r=r_um / UM)
            e[idx] = [lab_is[idx][p].sum() - lab_is[idx][i] for i, p in enumerate(pairs)]
        elif mode == 'kernel':
            sp = tree.sparse_distance_matrix(tree, max_distance=3 * sigma_um / UM, output_type='coo_matrix')
            w = np.exp(-0.5 * (sp.data * UM / sigma_um) ** 2) * (sp.row != sp.col) * lab_is[idx][sp.col]
            e[idx] = np.bincount(sp.row, weights=w, minlength=len(idx))
    return np.minimum(e, cap) if cap is not None else e


def fit_interaction(f, y='ieg', x='nA', cov=''):
    """OLS IEG ~ C(Well) + x + x:treated with cluster-robust SE by tile, and MixedLM with tile random intercept."""
    m = smf.ols(f'{y} ~ C(Well) + {x} + {x}:treated{cov}', data=f).fit(cov_type='cluster', cov_kwds={'groups': f.tile_id})
    b, se = m.params[f'{x}:treated'], m.bse[f'{x}:treated']
    out = {'beta_int': b, 'se_cluster': se, 'lo': b - 1.96 * se, 'hi': b + 1.96 * se, 'p_cluster': m.pvalues[f'{x}:treated'],
           'beta_untreated': m.params[x], 'n': len(f), 'n_tiles': f.tile_id.nunique()}
    m0 = smf.ols(f'{y} ~ C(Well) + {x} + {x}:treated{cov}', data=f).fit()
    out['se_ols'] = m0.bse[f'{x}:treated']
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            mm = smf.mixedlm(f'{y} ~ treated + {x} + {x}:treated{cov}', data=f, groups=f.tile_id).fit(reml=True)
            out['beta_int_mixed'], out['se_mixed'] = mm.params[f'{x}:treated'], mm.bse[f'{x}:treated']
            out['p_mixed'] = mm.pvalues[f'{x}:treated']
        except Exception as ex:  # noqa: BLE001
            out['beta_int_mixed'] = out['se_mixed'] = out['p_mixed'] = np.nan
            print('mixedlm failed:', ex)
    return out


def within_slope(x, y):
    xc = x - x.mean()
    return (xc * (y - y.mean())).sum() / (xc ** 2).sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cells', required=True)
    ap.add_argument('--n_perm', type=int, default=1000)
    ap.add_argument('--out_prefix', required=True, help='prefix of the output tables (e.g. tables/Table3_neighbor)')
    ap.add_argument('--panel_dir', required=True, help='folder for the SVG panel')
    args = ap.parse_args()
    st.apply()
    rng = np.random.default_rng(0)
    c = pd.read_parquet(args.cells)
    c['tile_id'] = c.Well + '_' + c.Tile.astype(str)
    c['treated'] = (c.time_min == 30).astype(int)
    c['log_ieg'] = np.log1p(c.ieg)
    c['hc'] = c.pass_qc & (c.pmax_ieg > 0.95)
    rows_a, rows_b, rows_e, rows_f, perm_rows = [], [], [], [], []
    perm_null = {}

    for mix in ['Mix-2', 'Mix-3']:
        dq = c[(c.cell_line == mix) & c.pass_qc].reset_index(drop=True)   # published graph: QC-passing cells
        dall = c[c.cell_line == mix].reset_index(drop=True)              # sensitivity: all cells
        gq, gall = tile_groups(dq), tile_groups(dall)
        means = dq[dq.hc].groupby(['pred_ieg', 'time_min']).ieg.mean().unstack()
        resp = (means[30] - means[0])
        print(mix, 'mean IEG by line and time (hc):\n', means.round(1).to_string())

        def frame(d, groups, focal, nbr, **kw):
            e = exposure(d, groups, (d.pred_ieg == nbr).values, **kw)
            f = d.assign(nA=e)[(d.pred_ieg == focal) & d.hc].copy()
            return f

        # a) published per-time slopes (capped at 5), with CI
        f = frame(dq, gq, 'MCF7', 'A549', mode='knn', k=6, cap=5)
        for t in (0, 30):
            e = f[f.time_min == t]
            m = smf.ols('ieg ~ nA', data=e).fit()
            mc = smf.ols('ieg ~ nA', data=e).fit(cov_type='cluster', cov_kwds={'groups': e.tile_id})
            rows_a.append({'mix': mix, 'time_min': t, 'slope': m.params.nA, 'lo_ols': m.conf_int().loc['nA', 0],
                           'hi_ols': m.conf_int().loc['nA', 1], 'p_ols': m.pvalues.nA, 'lo_cluster': mc.conf_int().loc['nA', 0],
                           'hi_cluster': mc.conf_int().loc['nA', 1], 'n': len(e), 'mean_nA': e.nA.mean(),
                           'MCF7_mean_ieg': e.ieg.mean(), 'A549_mean_ieg': means.loc['A549', t],
                           'A549_minus_MCF7_ieg': means.loc['A549', t] - means.loc['MCF7', t]})

        # b) + d) interaction model, main definition (k = 6, capped at 5, as published)
        denom = resp['A549'] - resp['MCF7']
        r = fit_interaction(f)
        r.update({'mix': mix, 'A549_response': resp['A549'], 'MCF7_response': resp['MCF7'], 'A549_minus_MCF7_response': denom,
                  'transfer_frac_per_nb_hi': r['hi'] / denom, 'transfer_frac_per_nb_lo': r['lo'] / denom,
                  'transfer_frac_6nb_hi': 6 * r['hi'] / denom, 'mde80_cluster': Z80 * r['se_cluster'],
                  'mde80_frac_per_nb': Z80 * r['se_cluster'] / denom})

        # c) permutation null: shuffle neighbor labels within tile, focal set fixed
        nb = knn(dq, gq, 6)
        lab = (dq.pred_ieg == 'A549').values
        tile_code = dq.tile_id.astype('category').cat.codes.values
        srt = np.argsort(tile_code, kind='stable')
        fm = ((dq.pred_ieg == 'MCF7') & dq.hc).values
        fi = np.where(fm)[0]
        y = dq.ieg.values[fi]
        tr = dq.treated.values[fi]

        def stat(lab_arr):
            nA = np.minimum(np.where(nb[fi] >= 0, lab_arr[np.maximum(nb[fi], 0)], False).sum(1), 5).astype(float)
            return within_slope(nA[tr == 1], y[tr == 1]) - within_slope(nA[tr == 0], y[tr == 0])
        obs = stat(lab)
        null = np.empty(args.n_perm)
        for i in range(args.n_perm):
            lex = np.lexsort((rng.random(len(dq)), tile_code))
            lp = np.empty_like(lab)
            lp[srt] = lab[lex]
            null[i] = stat(lp)
        perm_null[mix] = null
        r.update({'beta_int_check': obs, 'perm_p': (np.sum(np.abs(null - null.mean()) >= abs(obs - null.mean())) + 1) / (args.n_perm + 1),
                  'perm_sd': null.std(), 'perm_mean': null.mean(), 'mde80_perm': Z80 * null.std(),
                  'mde80_perm_frac_per_nb': Z80 * null.std() / denom})
        rows_b.append(r)

        # adjusted for library size and local density (distance to the 6th nearest neighbor)
        xy = dq[['X', 'Y']].to_numpy(float)
        d6 = np.full(len(dq), np.nan)
        for idx in gq.values():
            kk = min(7, len(idx))
            dd, _ = cKDTree(xy[idx]).query(xy[idx], k=kk)
            d6[idx] = dd[:, -1] * UM
        f_adj = f.join(pd.Series(np.log(d6), index=dq.index, name='log_d6')).assign(log_lib=lambda z: np.log(z.lib))
        ra = fit_interaction(f_adj, cov=' + log_lib + log_d6 + log_lib:treated + log_d6:treated')
        rows_e.append({'mix': mix, 'focal': 'MCF7', 'neighbor': 'A549', 'outcome': 'ieg', 'note': 'adjusted for library size and local density',
                       'definition': 'k6_capped5 (published)', 'exposure_p10': np.nan, 'exposure_p90': np.nan,
                       **{k: ra[k] for k in ('beta_int', 'lo', 'hi', 'p_cluster', 'beta_int_mixed', 'p_mixed', 'n')},
                       'neighbor_minus_focal_response': denom, 'p90_vs_p10_frac_hi': ra['hi'] * 4 / denom, 'p90_vs_p10_frac_lo': ra['lo'] * 4 / denom})

        # tile scale: mean MCF7 IEG per tile vs A549 fraction of the tile (diffusible signals equilibrate over mm in 30 min)
        tl = dq.groupby('tile_id').apply(lambda z: pd.Series({'fracA549': (z.pred_ieg == 'A549').mean(), 'Well': z.Well.iloc[0],
                                                              'treated': z.treated.iloc[0],
                                                              'mcf7_ieg': z.ieg[(z.pred_ieg == 'MCF7') & z.hc].mean(),
                                                              'n_mcf7': ((z.pred_ieg == 'MCF7') & z.hc).sum()}), include_groups=False)
        tl = tl[tl.n_mcf7 >= 30].astype({'fracA549': float, 'mcf7_ieg': float, 'n_mcf7': float, 'treated': int})
        mt = smf.wls('mcf7_ieg ~ C(Well) + fracA549 + fracA549:treated', data=tl, weights=tl.n_mcf7).fit()
        lo_t, hi_t = mt.conf_int().loc['fracA549:treated']
        rng_f = tl.fracA549.max() - tl.fracA549.min()
        rows_e.append({'mix': mix, 'focal': 'MCF7', 'neighbor': 'A549', 'outcome': 'ieg (tile mean)', 'note': 'tile scale, WLS',
                       'definition': 'A549 fraction of tile', 'exposure_p10': tl.fracA549.min(), 'exposure_p90': tl.fracA549.max(),
                       'beta_int': mt.params['fracA549:treated'], 'lo': lo_t, 'hi': hi_t, 'p_cluster': mt.pvalues['fracA549:treated'],
                       'n': len(tl), 'neighbor_minus_focal_response': denom,
                       'p90_vs_p10_frac_hi': hi_t * rng_f / denom, 'p90_vs_p10_frac_lo': lo_t * rng_f / denom})

        # e) robustness of the interaction to the neighbor definition
        defs = [('k3', dict(mode='knn', k=3)), ('k6_capped5 (published)', dict(mode='knn', k=6, cap=5)),
                ('k6_uncapped', dict(mode='knn', k=6)), ('k10', dict(mode='knn', k=10)),
                ('frac_of_6', dict(mode='frac', k=6)), ('radius_20um', dict(mode='radius', r_um=20)),
                ('radius_30um', dict(mode='radius', r_um=30)), ('radius_50um', dict(mode='radius', r_um=50)),
                ('kernel_sigma15um', dict(mode='kernel', sigma_um=15)), ('kernel_sigma25um', dict(mode='kernel', sigma_um=25))]
        comps = [('MCF7', 'A549', dq, gq, 'ieg', ''), ('MCF7', 'A549', dall, gall, 'ieg', 'graph incl. QC-failing cells'),
                 ('MCF7', 'A549', dq, gq, 'log_ieg', 'log1p(IEG)'), ('A549', 'MCF7', dq, gq, 'ieg', 'reverse')]
        if mix == 'Mix-3':
            comps += [('HepG2', 'A549', dq, gq, 'ieg', ''), ('MCF7', 'HepG2', dq, gq, 'ieg', ''),
                      ('MCF7', 'HepG2', dall, gall, 'ieg', 'graph incl. QC-failing cells')]
        for focal, nbr, d, g, yv, note in comps:
            for name, kw in defs:
                if note and name != 'k6_capped5 (published)' and note != 'reverse':
                    continue
                d2 = d.copy()
                d2['nb_is'] = (d2.pred_ieg == nbr).values
                if nbr == 'responder':
                    d2['nb_is'] = d2.pred_ieg.isin(['A549', 'HepG2']).values
                e = exposure(d2, g, d2.nb_is.values, **kw)
                f2 = d2.assign(nA=e)[(d2.pred_ieg == focal) & d2.hc].copy()
                if len(f2) < 200 or f2.treated.nunique() < 2:
                    continue
                rr = fit_interaction(f2, y=yv)
                p10, p90 = np.percentile(f2.nA, [10, 90])
                if p90 - p10 <= 0:   # sparse exposure (e.g. 20-um radius): contrast of one neighbor
                    p10, p90 = 0.0, 1.0
                if yv == 'ieg':
                    dn = resp[nbr] - resp[focal] if nbr in resp else np.nan
                else:
                    lm = dq[dq.hc].groupby(['pred_ieg', 'time_min']).log_ieg.mean().unstack()
                    dn = (lm[30] - lm[0])[nbr] - (lm[30] - lm[0])[focal]
                rows_e.append({'mix': mix, 'focal': focal, 'neighbor': nbr, 'outcome': yv, 'note': note, 'definition': name,
                               'exposure_p10': p10, 'exposure_p90': p90, **{k: rr[k] for k in ('beta_int', 'lo', 'hi', 'p_cluster', 'beta_int_mixed', 'p_mixed', 'n')},
                               'neighbor_minus_focal_response': dn,
                               'p90_vs_p10_frac_hi': rr['hi'] * (p90 - p10) / dn, 'p90_vs_p10_frac_lo': rr['lo'] * (p90 - p10) / dn})

        # f) positive control: held-out marker spillover, same framework (marker-free classifier calls)
        if mix == 'Mix-2':
            dm = dq.copy()
            dm['hc_mk'] = dm.pass_qc & (dm.pmax_mk > 0.95)
            for focal, nbr, col in [('MCF7', 'A549', 'score_a'), ('A549', 'MCF7', 'score_m')]:
                e = exposure(dm, gq, (dm.pred_mk == nbr).values, mode='knn', k=6)
                f3 = dm.assign(nA=e)[(dm.pred_mk == focal) & dm.hc_mk].copy()
                m = smf.ols(f'{col} ~ C(Well) + nA', data=f3).fit(cov_type='cluster', cov_kwds={'groups': f3.tile_id})
                ref = dm[(dm.pred_mk == nbr) & dm.hc_mk][col].mean()
                own = dm[(dm.pred_mk == focal) & dm.hc_mk][col].mean()
                lo, hi = m.conf_int().loc['nA']
                rows_f.append({'mix': mix, 'focal': focal, 'neighbor': nbr, 'outcome': col, 'slope': m.params.nA, 'lo': lo, 'hi': hi,
                               'p_cluster': m.pvalues.nA, 'z': m.params.nA / m.bse.nA, 'neighbor_type_level': ref, 'focal_level': own,
                               'frac_per_nb': m.params.nA / (ref - own), 'frac_lo': lo / (ref - own), 'frac_hi': hi / (ref - own), 'n': len(f3)})
            # expected IEG slopes if IEG signal spilled over at the marker rate
            fr = np.mean([x['frac_per_nb'] for x in rows_f])
            for t in (0, 30):
                rows_f.append({'mix': mix, 'focal': 'MCF7', 'neighbor': 'A549', 'outcome': f'expected IEG slope at {t} min from spillover',
                               'slope': fr * (means.loc['A549', t] - means.loc['MCF7', t]), 'frac_per_nb': fr})
            rows_f.append({'mix': mix, 'focal': 'MCF7', 'neighbor': 'A549', 'outcome': 'expected IEG interaction from spillover',
                           'slope': fr * denom, 'frac_per_nb': fr})
            for t in (0, 30):
                a_ = [x for x in rows_a if x['mix'] == mix and x['time_min'] == t][0]
                se = (a_['hi_cluster'] - a_['lo_cluster']) / (2 * 1.96)
                ex = fr * (means.loc['A549', t] - means.loc['MCF7', t])
                rows_f.append({'mix': mix, 'focal': 'MCF7', 'neighbor': 'A549', 'outcome': f'observed minus spillover-expected IEG slope, {t} min',
                               'slope': a_['slope'] - ex, 'lo': a_['slope'] - ex - 1.96 * se, 'hi': a_['slope'] - ex + 1.96 * se,
                               'p_cluster': 2 * norm.sf(abs((a_['slope'] - ex) / se)), 'z': (a_['slope'] - ex) / se})

    A, B, Etab, F = map(pd.DataFrame, (rows_a, rows_b, rows_e, rows_f))
    os.makedirs(os.path.dirname(args.out_prefix) or '.', exist_ok=True)
    B.to_csv(args.out_prefix + '_transfer_bound.tsv', sep='\t', index=False)
    Etab.to_csv(args.out_prefix + '_robustness.tsv', sep='\t', index=False)
    pd.DataFrame(perm_null).to_csv(args.out_prefix + '_permutation.tsv', sep='\t', index=False)
    A.to_csv(args.out_prefix + '_per_time_slopes.tsv', sep='\t', index=False)
    F.to_csv(args.out_prefix + '_positive_control.tsv', sep='\t', index=False)
    pd.set_option('display.width', 250)
    for name, T in (('A', A), ('B', B), ('E', Etab), ('F', F)):
        print(f'--- {name}\n', T.round(4).to_string())

    # ---------------- panels
    # 1: interaction estimates with 95% CI across neighbor definitions, as fraction of the response difference
    e = Etab[(Etab.focal == 'MCF7') & (Etab.neighbor == 'A549') & (Etab.outcome == 'ieg') & (Etab.note == '')]
    fig, ax = st.new_panel(3.4, 2.4)
    ylab = []
    for i, (mix, mk) in enumerate((('Mix-2', 'o'), ('Mix-3', 's'))):
        g = e[e.mix == mix].reset_index(drop=True)
        for j, rr in g.iterrows():
            yy = j + (0.18 if i else -0.18)
            mid = rr.beta_int * (rr.exposure_p90 - rr.exposure_p10) / rr.neighbor_minus_focal_response
            ax.plot([100 * rr.p90_vs_p10_frac_lo, 100 * rr.p90_vs_p10_frac_hi], [yy, yy], color=st.CELL_COLORS['MCF7'], linewidth=1)
            ax.scatter(100 * mid, yy, marker=mk, s=14, color=st.CELL_COLORS['MCF7'] if i == 0 else 'white',
                       edgecolors=st.CELL_COLORS['MCF7'], zorder=3, linewidths=0.8, label=mix if j == 0 else None)
            if i == 0:
                ylab.append(DEF_LABELS.get(rr.definition, rr.definition))
    ax.axvline(0, color=st.INK_2, linewidth=0.6, linestyle=':')
    ax.set_yticks(range(len(ylab)))
    ax.set_yticklabels(ylab, fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xlabel('MCF7 response gained from high vs low A549 exposure\n(% of A549 minus MCF7 IEG response; 95% CI)')
    ax.legend(fontsize=5, loc='lower right')
    ax.set_title('Stress-induced transfer to MCF7 neighbors', loc='left', fontweight='bold')
    st.save_panel(fig, args.panel_dir, 'SuppFig4_C_neighbor_transfer_bound')


if __name__ == '__main__':
    main()
