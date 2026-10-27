#!/usr/bin/env python
"""Replicate-aware differential abundance on per-well pseudobulk counts (PyDESeq2).

For each cell line and modality (RNA, protein; whole-cell counts), well-level summed counts are modeled as
~ run + time, so each exposure time is contrasted with untreated cells from the same run while run-level
differences (chemistry, imaging, cell density) are absorbed by the run term. Size factors are estimated per
modality with the median-of-ratios method.
"""
import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats

sys.path.insert(0, os.path.dirname(__file__))
import targets as tg

logging.getLogger('pydeseq2').setLevel(logging.ERROR)


def modality(f):
    if '.CP' in f:
        return None
    return 'protein' if f.endswith('.B01') else 'RNA'


def fit(counts, meta, label, ref_time=0):
    meta = meta.copy()
    meta['time'] = 't' + meta['time_min'].astype(str)
    dds = DeseqDataSet(counts=counts, metadata=meta[['run', 'time']], design_factors=['run', 'time'],
                       ref_level=['time', f't{ref_time}'], refit_cooks=True,
                       inference=DefaultInference(n_cpus=8), quiet=True)
    dds.deseq2()
    out = []
    for t in sorted(meta['time_min'].unique()):
        if t == ref_time:
            continue
        st = DeseqStats(dds, contrast=['time', f't{t}', f't{ref_time}'], inference=DefaultInference(n_cpus=8), quiet=True)
        st.summary()
        r = st.results_df.copy()
        r['contrast'] = f'{t}_vs_{ref_time}'
        r['analysis'] = label
        out.append(r.rename_axis('feature').reset_index())
    sf = pd.Series(dds.obsm['size_factors'], index=counts.index, name='size_factor')
    return pd.concat(out), sf


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sums', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--use', nargs='+', default=['main'])
    ap.add_argument('--treatments', nargs='+', default=['none', 'H2O2'])
    ap.add_argument('--cell_lines', nargs='+', default=['A549', 'HCT116', 'HepG2', 'MCF7'])
    ap.add_argument('--label', default='H2O2_timecourse')
    ap.add_argument('--out_tsv', required=True)
    ap.add_argument('--out_size_factors')
    args = ap.parse_args()

    feats = tg.target_level([l.strip() for l in open(args.features) if l.strip()])
    feats = [f for f in feats if '_Nuclear' not in f and modality(f)]
    s = pd.read_csv(args.sums, sep='\t')
    s = s[s.run_id.isin(args.runs) & s['use'].isin(args.use) & s.treatment.isin(args.treatments)]
    results, sfs = [], []
    for cl in args.cell_lines:
        sub = s[s.cell_line == cl].copy()
        sub.index = sub.run_id + '_' + sub.Well
        meta = sub[['run_id', 'time_min']].rename(columns={'run_id': 'run'})
        for mod in ['RNA', 'protein']:
            fm = [f for f in feats if modality(f) == mod]
            counts = sub[fm].round().astype(int)
            counts = counts.loc[:, counts.sum() > 0]
            r, sf = fit(counts, meta, args.label)
            r.insert(0, 'modality', mod)
            r.insert(0, 'cell_line', cl)
            results.append(r)
            sfs.append(sf.to_frame().assign(cell_line=cl, modality=mod))
            print(f"{cl} {mod}: wells={len(counts)} features={counts.shape[1]} "
                  f"padj<0.05: " + ', '.join(f"{c}={((r.contrast == c) & (r.padj < 0.05)).sum()}" for c in r.contrast.unique()))
    res = pd.concat(results, ignore_index=True)
    res['target'] = res['feature'].str.replace(r'\.(B|CP)\d+$', '', regex=True)
    res.to_csv(args.out_tsv, sep='\t', index=False)
    if args.out_size_factors:
        pd.concat(sfs).rename_axis('well').reset_index().to_csv(args.out_size_factors, sep='\t', index=False)


if __name__ == '__main__':
    main()
