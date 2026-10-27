#!/usr/bin/env python
"""Supplemental Tables 1 and 2: detection of every count feature per well, and the share of targets that changed
significantly in each differential-abundance comparison (the assumption behind median-of-ratios size factors).

1. For every RNA and protein feature (whole-cell and nuclear compartments; GAPDH probe sets summed into one target),
   the minimum, median and maximum summed counts across the pure wells of the time-course runs (QC-passing cells),
   and the number of wells with zero counts.
2. For every cell line, modality and contrast of the time-course model and of the A549 extended model, the number of
   targets tested, the number significant (FDR < alpha) and their fraction.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import targets as tg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sums', required=True, help='per-well summed counts of QC-passing cells')
    ap.add_argument('--features', required=True)
    ap.add_argument('--de', required=True, help='whole-cell DE table (H2O2 time course)')
    ap.add_argument('--de_extended', required=True, help='whole-cell DE table (A549 extended)')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--out_detection', required=True)
    ap.add_argument('--out_fraction', required=True)
    args = ap.parse_args()

    feats = tg.target_level([l.strip() for l in open(args.features) if l.strip()])
    ws = pd.read_csv(args.sums, sep='\t')
    ws = ws[ws['use'] == 'main']
    cnt = [f for f in feats if '.CP' not in f and f in ws]
    S = ws[cnt]
    det = pd.DataFrame({'feature': cnt,
                        'modality': ['protein' if f.endswith('.B01') else 'RNA' for f in cnt],
                        'compartment': ['nuclear' if '_Nuclear' in f else 'whole cell' for f in cnt],
                        'n_wells': len(ws), 'min_well_counts': S.min().values, 'median_well_counts': S.median().values,
                        'max_well_counts': S.max().values, 'n_wells_zero': (S == 0).sum().values})
    det.to_csv(args.out_detection, sep='\t', index=False)

    rows = []
    for label, path in (('H2O2 time course', args.de), ('A549 extended', args.de_extended)):
        de = pd.read_csv(path, sep='\t')
        if 'cell_line' not in de:
            de['cell_line'] = 'A549'
        for (cl, mod, ct), d in de.groupby(['cell_line', 'modality', 'contrast']):
            rows.append({'model': label, 'cell_line': cl, 'modality': mod, 'contrast': ct, 'n_tested': len(d),
                         'n_significant': int((d.padj < args.alpha).sum()),
                         'fraction_significant': (d.padj < args.alpha).mean()})
    fr = pd.DataFrame(rows)
    fr.to_csv(args.out_fraction, sep='\t', index=False)

    print(f'{len(ws)} wells, {len(cnt)} count features; features with a zero-count well: {(det.n_wells_zero > 0).sum()}; '
          f'minimum whole-cell RNA well counts: {det[(det.modality == "RNA") & (det.compartment == "whole cell")].min_well_counts.min():.0f}')
    print(fr.groupby(['model', 'modality']).fraction_significant.max().round(3).to_string())


if __name__ == '__main__':
    main()
