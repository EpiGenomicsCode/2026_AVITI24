#!/usr/bin/env python
"""Supplemental Table 4: the 93 S and G2/M reference genes used to order cells, compared with the targets that vary
along the ordering (Fig. 5D) and with the phase-resolved H2O2 response (Fig. 6).

Per target: whether it is a reference gene (S or G2/M set), whether it is periodic (median eta^2 >= threshold, as in
Table4_periodicity.tsv), its cluster and median peak position, and the cell lines in which it responded to H2O2 at each
time point (whole-cell FDR < alpha). Summary: overlap of the periodic and reference sets, the strongest periodic
protein per cell line, and for the reference genes the correlation of G1 and G2/M fold changes in each cell line.
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--loadings', required=True, help='Table4_cellcycle_pca_loadings.tsv')
    ap.add_argument('--periodicity', required=True, help='Table4_periodicity.tsv')
    ap.add_argument('--phase', required=True, help='Table4_phase_dependence.tsv')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--out_prefix', required=True)
    args = ap.parse_args()

    load = pd.read_csv(args.loadings, sep='\t').drop_duplicates('gene')
    refset = dict(zip(load.gene, load['set']))
    per = pd.read_csv(args.periodicity, sep='\t')
    het = pd.read_csv(args.phase, sep='\t')
    rna = lambda f: not f.endswith('.B01')
    base = lambda f: f.rsplit('.', 1)[0]

    feats = sorted(per.feature.unique())
    pk = per.groupby('feature').agg(median_eta2=('eta2', 'median'), median_peak_position=('peak_position', 'median'),
                                    cluster_name=('cluster_name', 'first'))
    rows = []
    for f in feats:
        resp = {ct: ','.join(sorted(het[(het.feature == f) & (het.contrast == ct) & het.responsive].cell_line))
                for ct in ('5_vs_0', '15_vs_0', '30_vs_0')}
        rows.append({'feature': f, 'modality': 'RNA' if rna(f) else 'protein',
                     'reference_set': refset.get(base(f), '') if rna(f) else '',
                     'periodic': isinstance(pk.loc[f, 'cluster_name'], str), 'cluster_name': pk.loc[f, 'cluster_name'],
                     'median_eta2': pk.loc[f, 'median_eta2'], 'median_peak_position': pk.loc[f, 'median_peak_position'],
                     'responsive_5min': resp['5_vs_0'], 'responsive_15min': resp['15_vs_0'],
                     'responsive_30min': resp['30_vs_0']})
    tab = pd.DataFrame(rows)
    tab.to_csv(f'{args.out_prefix}_genes.tsv', sep='\t', index=False)

    ref = tab[tab.reference_set != '']
    summ = [{'item': 'reference genes (S + G2/M)', 'value': len(ref)},
            {'item': 'periodic transcripts', 'value': int((tab.periodic & (tab.modality == 'RNA')).sum())},
            {'item': 'periodic transcripts that are reference genes', 'value': int((ref.periodic).sum())},
            {'item': 'periodic transcripts that are not reference genes',
             'value': int((tab.periodic & (tab.modality == 'RNA') & (tab.reference_set == '')).sum())},
            {'item': 'reference genes that are not periodic', 'value': int((~ref.periodic).sum())},
            {'item': 'periodic protein features', 'value': int((tab.periodic & (tab.modality == 'protein')).sum())},
            {'item': 'reference genes responsive at 15 min in at least one line', 'value': int((ref.responsive_15min != '').sum())}]
    prot = per[~per.feature.map(rna)]
    for cl, d in prot.groupby('cell_line'):
        top = d.sort_values('eta2').iloc[-1]
        summ.append({'item': f'strongest periodic protein feature, {cl}', 'value': f'{top.feature} eta2={top.eta2:.3f} '
                     f'peak={top.peak_position:.3f}'})
    rf = het[het.feature.isin(ref.feature)]
    for ct in ('5_vs_0', '15_vs_0', '30_vs_0'):
        for cl, d in rf[rf.contrast == ct].groupby('cell_line'):
            summ.append({'item': f'reference genes, r(G1, G2/M log2 FC), {cl}, {ct}',
                         'value': round(float(np.corrcoef(d.lfc_G1, d['lfc_G2/M'])[0, 1]), 3)})
    s = pd.DataFrame(summ)
    s.to_csv(f'{args.out_prefix}_summary.tsv', sep='\t', index=False)
    print(s.to_string(index=False))
    print(tab[tab.periodic & (tab.modality == 'RNA') & (tab.reference_set == '')]
          .sort_values('median_peak_position')[['feature', 'cluster_name', 'median_peak_position']].to_string(index=False))


if __name__ == '__main__':
    main()
