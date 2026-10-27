#!/usr/bin/env python
"""Per-cell cell-cycle inference from the multiomic profile (one cell line at a time, runs pooled).

1. Phase labels: Tirosh et al. (2016) S and G2/M scores as in scanpy.tl.score_genes_cell_cycle, computed within
   each run on log-normalized RNA counts (normalize_total 1e4, log1p). Because the panel is enriched for cell-cycle
   genes, expression-matched control genes are drawn only from non-cell-cycle targets; phases are assigned with
   the scanpy rule (G1 if both scores < 0, otherwise the higher-scoring phase).
2. Cell-cycle angle: expression of the S + G2/M genes is z-scored within run, PCA is fitted on untreated cells and
   all cells are projected; the angle around the centroid of PC1/PC2 is rotated so that the circular mean of G1
   cells is 0 and oriented so that S precedes G2/M.
3. Rank-based position ("cell-cycle position", 0-1): angle converted to the empirical CDF of untreated cells, so
   untreated cells are uniform and shifts in treated conditions appear as changes in density (draft Option B).
4. DNA content: integrated nuclear DNA-stain signal normalized to the median of G1 cells in the same well.
5. Local density: inverse distance to the 10th nearest neighbor within the same imaging tile (coordinates are
   tile-local), as a percentile within the tile.
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import circmean
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')
S_GENES = ('MCM5 PCNA TYMS FEN1 MCM2 MCM4 RRM1 UNG GINS2 MCM6 CDCA7 DTL PRIM1 UHRF1 CENPU HELLS RFC2 RPA2 NASP RAD51AP1 '
           'GMNN WDR76 SLBP CCNE2 UBR7 POLD3 MSH2 ATAD2 RAD51 RRM2 CDC45 CDC6 EXO1 TIPIN DSCC1 BLM CASP8AP2 USP1 CLSPN '
           'POLA1 CHAF1B BRIP1 E2F8').split()
G2M_GENES = ('HMGB2 CDK1 NUSAP1 UBE2C BIRC5 TPX2 TOP2A NDC80 CKS2 NUF2 CKS1B MKI67 TMPO CENPF TACC3 PIMREG SMC4 CCNB2 '
             'CKAP2L CKAP2 AURKB BUB1 KIF11 ANP32E TUBB4B GTSE1 KIF20B HJURP CDCA3 JPT1 CDC20 TTK CDC25C KIF2C RANGAP1 '
             'NCAPD2 DLGAP5 CDCA2 CDCA8 ECT2 KIF23 HMMR AURKA PSRC1 ANLN LBR CKAP5 CENPE CTCF NEK2 G2E3 GAS2L3 CBX5 CENPA').split()


def score_genes(L, genes, gene_list, ctrl_pool, n_bins=25, ctrl_per_bin=50, seed=0):
    """Tirosh et al. (2016) / scanpy score_genes: mean expression of gene_list minus mean of expression-matched
    control genes; genes are binned by mean expression over all genes, controls are drawn only from ctrl_pool."""
    rng = np.random.default_rng(seed)
    means = pd.Series(L.mean(0), index=genes)
    bins = pd.qcut(means.rank(method='first'), n_bins, labels=False)
    idx = {g: i for i, g in enumerate(genes)}
    ctrl = set()
    for b in bins[gene_list].unique():
        cand = [g for g in bins.index[bins == b] if g in ctrl_pool]
        ctrl |= set(rng.choice(cand, size=min(ctrl_per_bin, len(cand)), replace=False)) if cand else set()
    return L[:, [idx[g] for g in gene_list]].mean(1) - L[:, [idx[g] for g in sorted(ctrl)]].mean(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--harmonized_dir', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--use', nargs='+', default=['main'])
    ap.add_argument('--treatments', nargs='+', default=['none', 'H2O2'])
    ap.add_argument('--cell_lines', nargs='+', default=['A549', 'HCT116', 'HepG2', 'MCF7'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--out_loadings', required=True)
    args = ap.parse_args()

    feats = [l.strip() for l in open(args.features) if l.strip()]
    rna = [f for f in feats if '_Nuclear' not in f and '.CP' not in f and not f.endswith('.B01')]
    genes = [f.split('.')[0] for f in rna]
    keep = [i for i, g in enumerate(genes) if g != 'GAPDH_1']
    rna = [rna[i] for i in keep]
    genes = [genes[i] for i in keep]
    s_genes = [g for g in S_GENES if g in genes]
    g2m_genes = [g for g in G2M_GENES if g in genes]
    cc = s_genes + g2m_genes

    store = pd.read_parquet(args.store, columns=['run_id', 'Well', 'Cell', 'cell_line', 'treatment', 'time_min', 'use',
                                                 'X', 'Y', 'pass_qc'] + rna)
    store = store[store.run_id.isin(args.runs) & store['use'].isin(args.use) & store.treatment.isin(args.treatments) &
                  store.cell_line.isin(args.cell_lines) & store.pass_qc].reset_index(drop=True)
    dna = []
    for run in args.runs:
        h = pd.read_parquet(os.path.join(args.harmonized_dir, f'{run}.parquet'), columns=['Well', 'Cell', 'Tile', 'Nucleus_Nuclear.CP01'])
        h['run_id'] = run
        dna.append(h)
    store = store.merge(pd.concat(dna), on=['run_id', 'Well', 'Cell'], how='left', validate='one_to_one')

    out, load = [], []
    for cl in args.cell_lines:
        d = store[store.cell_line == cl].reset_index(drop=True)
        X = np.nan_to_num(d[rna].to_numpy(np.float32))
        lib = X.sum(1, keepdims=True)
        L = np.log1p(X / np.maximum(lib, 1) * 1e4)
        phase = np.empty(len(d), dtype=object)
        s_score = np.zeros(len(d))
        g_score = np.zeros(len(d))
        Z = np.zeros((len(d), len(cc)), dtype=np.float32)
        ccidx = [genes.index(g) for g in cc]
        for run in d.run_id.unique():
            m = (d.run_id == run).values
            pool = set(g for g in genes if g not in cc)
            ss = score_genes(L[m], genes, s_genes, pool, seed=0)
            gs = score_genes(L[m], genes, g2m_genes, pool, seed=1)
            ph = np.where(ss > gs, 'S', 'G2M')                   # scanpy assignment rule
            ph[(ss < 0) & (gs < 0)] = 'G1'
            phase[m], s_score[m], g_score[m] = ph, ss, gs
            sub = L[m][:, ccidx]
            Z[m] = (sub - sub.mean(0)) / (sub.std(0) + 1e-6)
        ref = (d.time_min == 0).values
        pca = PCA(n_components=2, random_state=0).fit(Z[ref])
        P = pca.transform(Z)
        theta = np.arctan2(P[:, 1], P[:, 0])
        g1 = circmean(theta[ref & (phase == 'G1')], high=np.pi, low=-np.pi)
        theta = np.mod(theta - g1, 2 * np.pi)
        s_ang = circmean(theta[ref & (phase == 'S')], high=2 * np.pi, low=0)
        g_ang = circmean(theta[ref & (phase == 'G2M')], high=2 * np.pi, low=0)
        if s_ang > g_ang:                      # orient G1 -> S -> G2/M
            theta = np.mod(-theta, 2 * np.pi)
        ref_sorted = np.sort(theta[ref])
        pos = np.searchsorted(ref_sorted, theta, side='right') / len(ref_sorted)

        dna_norm = np.full(len(d), np.nan)
        dens = np.full(len(d), np.nan)
        for (run, well), idx in d.groupby(['run_id', 'Well']).groups.items():
            idx = np.asarray(idx)
            v = d.loc[idx, 'Nucleus_Nuclear.CP01'].to_numpy(float)
            g1m = np.median(v[phase[idx] == 'G1'])
            dna_norm[idx] = v / g1m
        for (run, well, tile), idx in d.groupby(['run_id', 'Well', 'Tile']).groups.items():  # coordinates are tile-local
            idx = np.asarray(idx)
            if len(idx) < 12:
                continue
            xy = d.loc[idx, ['X', 'Y']].to_numpy(float)
            dist, _ = cKDTree(xy).query(xy, k=11)
            inv = 1 / np.maximum(dist[:, 10], 1e-6)
            dens[idx] = pd.Series(inv).rank(pct=True).values
        o = d[['run_id', 'Well', 'Cell', 'cell_line', 'treatment', 'time_min']].copy()
        o['phase'] = phase
        o['S_score'] = s_score
        o['G2M_score'] = g_score
        o['PC1'] = P[:, 0]
        o['PC2'] = P[:, 1]
        o['theta'] = theta
        o['cc_position'] = pos
        o['dna_content'] = dna_norm
        o['local_density_pct'] = dens
        out.append(o)
        load.append(pd.DataFrame({'cell_line': cl, 'gene': cc, 'set': ['S'] * len(s_genes) + ['G2M'] * len(g2m_genes),
                                  'PC1': pca.components_[0], 'PC2': pca.components_[1]}))
        ph = pd.Series(phase[ref]).value_counts(normalize=True).round(3).to_dict()
        dn = pd.Series(dna_norm).groupby(phase).median().round(2).to_dict()
        print(f'{cl}: cells={len(d)} var_expl={pca.explained_variance_ratio_.round(3)} phase(0min)={ph} DNA median by phase={dn}', flush=True)
    pd.concat(out, ignore_index=True).to_parquet(args.out, index=False)
    pd.concat(load).to_csv(args.out_loadings, sep='\t', index=False)


if __name__ == '__main__':
    main()
