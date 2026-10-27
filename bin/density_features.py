#!/usr/bin/env python
"""Supplementary Figure 5 (step 1): per-cell local density, colony-edge metrics and response scores for the pure wells of
the H2O2 time-course runs.

Neighborhoods use ALL segmented cells (not only QC-passing cells), because physical crowding includes cells that fail QC.
Coordinates are tile-local, so neighbors are searched within (run, Well, Tile). Pixel size 0.48 um (R0418, R0421 report
paired um coordinates; R0927 has the same tile dimensions in pixels and is assumed to share the scale).

Per cell:
  dens50    neighbors within 50 um per 0.01 mm^2 (self excluded)
  d10       distance (um) to the 10th nearest neighbor
  gap50     largest empty angular sector (degrees) among neighbors within 50 um (360 if fewer than 2 neighbors)
  resultant length of the mean unit vector to neighbors within 50 um (0 = surrounded, 1 = all on one side)
  r10       resultant length of the mean unit vector to the 10 nearest neighbors (colony-edge metric independent of
            absolute density; about 0.3 for a cell surrounded at random, approaching 1 at an edge)
  border    True if within 50 um of the tile edge (neighborhood truncated; excluded from analysis)
Response scores (QC-passing cells):
  ieg       FOS, JUN, DDIT3, DUSP1, NR4A1 counts per 1e4 RNA counts
  early     early-decrease score: mean over the transcripts that decreased at 15 min in >= 3 cell lines (taken from
            Table2_pseudobulk_de_qc.tsv: GADD45G, FLT4, MAPK8IP1-3, SOS1, NCAPD2) of -z, z = log1p(counts per 1e4 RNA) standardized to the untreated
            cells of the same run and cell line (positive = response in the direction of the H2O2 change)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
import targets as tg

UM = 0.48
R_UM = 50.0
IEG = ['FOS.B04', 'JUN.B02', 'DDIT3.B07', 'DUSP1.B03', 'NR4A1.B07']
EARLY = []    # early-decrease transcripts, set in main() from the differential-abundance table (targets.early_decrease)
LINES = ['A549', 'HCT116', 'HepG2', 'MCF7']


def neighborhood(xy):
    n = len(xy)
    out = np.full((n, 5), np.nan)
    if n < 12:
        return out
    tree = cKDTree(xy)
    d, j = tree.query(xy, k=11)
    out[:, 1] = d[:, 10]
    v = xy[j[:, 1:]] - xy[:, None, :]
    u = v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-9)
    out[:, 4] = np.linalg.norm(u.mean(1), axis=1)
    nb = tree.query_ball_point(xy, R_UM)
    for i, idx in enumerate(nb):
        idx = [j for j in idx if j != i]
        out[i, 0] = len(idx) / (np.pi * R_UM ** 2) * 1e4
        if len(idx) < 2:
            out[i, 2], out[i, 3] = 360.0, 1.0 if idx else np.nan
            continue
        v = xy[idx] - xy[i]
        ang = np.sort(np.degrees(np.arctan2(v[:, 1], v[:, 0])))
        gaps = np.diff(np.concatenate([ang, [ang[0] + 360]]))
        out[i, 2] = gaps.max()
        u = v / np.linalg.norm(v, axis=1, keepdims=True)
        out[i, 3] = np.linalg.norm(u.mean(0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_dir', required=True, help='pipeline data folder ($DATA)')
    ap.add_argument('--features', required=True, help='00_data/features_796.txt')
    ap.add_argument('--runs', nargs='+', default=['R0418', 'R0421', 'R0927'])
    ap.add_argument('--de', required=True, help='Table2_pseudobulk_de_qc.tsv (defines the early-decrease transcripts)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    R = args.data_dir
    feats = [l.strip() for l in open(args.features) if l.strip()]
    EARLY[:] = tg.early_decrease(args.de)
    print('early-decrease transcripts:', EARLY)
    rna = [f for f in feats if '_Nuclear' not in f and '.CP' not in f and not f.endswith('.B01') and not f.startswith('GAPDH')]
    cc = pd.read_parquet(os.path.join(R, 'cellcycle', 'cells.parquet'), columns=['run_id', 'Well', 'Cell', 'cc_position'])
    parts = []
    for run in args.runs:
        h = pd.read_parquet(os.path.join(R, 'harmonized', f'{run}.parquet'), columns=['Cell', 'Well', 'Tile', 'X', 'Y', 'Area'])
        h['xu'], h['yu'] = h.X * UM, h.Y * UM
        nb = np.full((len(h), 5), np.nan)
        border = np.zeros(len(h), bool)
        for (w, t), idx in h.groupby(['Well', 'Tile']).indices.items():
            xy = h[['xu', 'yu']].to_numpy()[idx]
            nb[idx] = neighborhood(xy)
            lo, hi = xy.min(0), xy.max(0)
            border[idx] = ((xy - lo) < R_UM).any(1) | ((hi - xy) < R_UM).any(1)
        h[['dens50', 'd10', 'gap50', 'resultant', 'r10']] = nb
        h['border'] = border
        h['area_um2'] = h.Area * UM ** 2
        s = pd.read_parquet(os.path.join(R, 'ml', 'feature_store.parquet'),
                            columns=['run_id', 'Well', 'Cell', 'cell_line', 'treatment', 'time_min', 'pass_qc'] + rna,
                            filters=[('run_id', '=', run)])
        s = s[s.pass_qc & s.cell_line.isin(LINES)].reset_index(drop=True)
        X = np.nan_to_num(s[rna].to_numpy(np.float32))
        tot = X.sum(1)
        col = {f: i for i, f in enumerate(rna)}
        d = s[['run_id', 'Well', 'Cell', 'cell_line', 'treatment', 'time_min']].copy()
        d['total_rna'] = tot
        d['ieg'] = X[:, [col[f] for f in IEG]].sum(1) / np.maximum(tot, 1) * 1e4
        L = np.log1p(X[:, [col[f] for f in EARLY]] / np.maximum(tot, 1)[:, None] * 1e4)
        Z = np.zeros_like(L)
        for cl in LINES:
            m = (d.cell_line == cl).values
            ref = m & (d.time_min == 0).values
            mu, sd = L[ref].mean(0), L[ref].std(0)
            sd[sd == 0] = 1
            Z[m] = (L[m] - mu) / sd
        d['early'] = -Z.mean(1)
        del X, s
        d = d.merge(h[['Well', 'Cell', 'Tile', 'dens50', 'd10', 'gap50', 'resultant', 'r10', 'border', 'area_um2']], on=['Well', 'Cell'], how='left')
        parts.append(d)
        print(run, len(d), 'cells; border fraction', round(d.border.mean(), 3), flush=True)
    out = pd.concat(parts, ignore_index=True).merge(cc, on=['run_id', 'Well', 'Cell'], how='left')
    out.to_parquet(args.out, index=False)
    print(out.groupby(['run_id', 'cell_line', 'time_min']).agg(n=('Cell', 'size'), dens=('dens50', 'median'),
                                                                cc=('cc_position', lambda v: v.notna().mean())).round(2).to_string())


if __name__ == '__main__':
    main()
