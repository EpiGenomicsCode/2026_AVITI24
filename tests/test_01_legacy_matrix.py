#!/usr/bin/env python
"""Check that every row of the original AVITI24_Normal-Large.tsv excerpt occurs in the rebuilt matrix."""
import sys

import numpy as np
import pandas as pd

rebuilt, excerpt = sys.argv[1], sys.argv[2]
ex = pd.read_csv(excerpt, sep='\t', header=None)
mat = pd.read_csv(rebuilt, sep='\t', header=None)
M = np.nan_to_num(mat.iloc[:, 1:].to_numpy(np.float64))
fails = 0
for i, row in ex.iterrows():
    e = np.nan_to_num(row.iloc[1:].to_numpy(np.float64))
    hit = np.where((np.abs(M - e).max(axis=1) < 1e-6) & (mat[0].values == row[0]))[0]
    status = 'PASS' if len(hit) == 1 else f'FAIL ({len(hit)} matches)'
    fails += len(hit) != 1
    print(f"excerpt row {i} [{row[0]}]: {status}")
print(f"{len(ex) - fails}/{len(ex)} excerpt rows reproduced exactly")
sys.exit(1 if fails else 0)
