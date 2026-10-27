#!/usr/bin/env python
"""Apply a trained cell classifier to selected wells and report per-well predicted class composition.

Used to test the cell-line model on mixed-cell-line wells (R0927 Mix-2: A549 + MCF7; Mix-3: A549 + MCF7 + HepG2)
and on pure wells from runs not used for training. Features are scaled with the model's stored per-feature maxima.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(__file__))
from apso import load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', required=True)
    ap.add_argument('--store', required=True)
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--times', nargs='*', type=int, default=[0])
    ap.add_argument('--qc', action='store_true')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, labels, feats = load_model(args.model, dev)
    fmax = np.array(torch.load(args.model, map_location='cpu', weights_only=False)['feature_max'], dtype=np.float32)
    s = pd.read_parquet(args.store, columns=['run_id', 'Well', 'cell_line', 'treatment', 'time_min', 'use', 'pass_qc'] + feats)
    s = s[s.run_id.isin(args.runs) & s.time_min.isin(args.times)]
    if args.qc:
        s = s[s.pass_qc]
    X = torch.tensor(np.nan_to_num(s[feats].to_numpy(np.float32)) / fmax, device=dev)
    with torch.no_grad():
        pred = torch.cat([model(X[i:i + 65536]).argmax(1) for i in range(0, len(X), 65536)]).cpu().numpy()
    s = s[['run_id', 'Well', 'cell_line', 'treatment', 'time_min', 'use']].copy()
    s['pred'] = np.array(labels)[pred]
    comp = s.groupby(['run_id', 'Well', 'cell_line', 'treatment', 'time_min', 'use']).pred.value_counts(normalize=True).unstack(fill_value=0)
    comp.insert(0, 'n_cells', s.groupby(['run_id', 'Well', 'cell_line', 'treatment', 'time_min', 'use']).size())
    comp.reset_index().to_csv(args.out, sep='\t', index=False)
    print(comp.round(3).to_string())


if __name__ == '__main__':
    main()
