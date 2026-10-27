#!/usr/bin/env python
"""Contribution of each measurement modality to cell identity and treatment classification.

Feature sets (QC-passing cells): RNA (whole cell), protein (whole cell), cell paint (six stains, whole cell and
nuclear) + cell area, RNA + protein, nuclear compartment only, whole-cell compartment only, all 796 features
(+ area). Classifier: gradient-boosted trees (XGBoost, GPU), features scaled by the training-run maximum.
Tasks:
  cell_line_cross_run : untreated cells, train R0418 -> test R0421 and R0927 (panel v1)
  line_x_time_within  : cell line x time (0/5/15 min), random 80/20 split of R0418 + R0421
  time_cross_run      : exposure time (0/5/15) within each cell line, train R0418 -> test R0421 (mean over lines)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
import aviti_style as st


def fit_eval(Xtr, ytr, Xte, yte, seed=0, max_train=150000):
    classes = np.unique(ytr)
    enc = {c: i for i, c in enumerate(classes)}
    ytr = np.array([enc[c] for c in ytr])
    if len(ytr) > max_train:
        idx = train_test_split(np.arange(len(ytr)), train_size=max_train, stratify=ytr, random_state=seed)[0]
        Xtr, ytr = Xtr[idx], ytr[idx]
    fmax = Xtr.max(0)
    fmax[fmax == 0] = 1
    clf = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.2, subsample=0.8, colsample_bytree=0.6,
                            tree_method='hist', device=os.environ.get('AVITI24_XGB_DEVICE', 'cuda'), random_state=seed)
    clf.fit(Xtr / fmax, ytr)
    return accuracy_score(yte, classes[clf.predict(Xte / fmax)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--store', required=True)
    ap.add_argument('--harmonized_dir', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--out_table', required=True)
    args = ap.parse_args()
    feats = [l.strip() for l in open(args.features) if l.strip()]
    whole = [f for f in feats if '_Nuclear' not in f]
    sets = {
        'RNA': [f for f in whole if '.CP' not in f and not f.endswith('.B01')],
        'protein': [f for f in whole if f.endswith('.B01')],
        'cell paint + area': [f for f in feats if '.CP' in f] + ['Area'],
        'RNA + protein': [f for f in whole if '.CP' not in f],
        'nuclear compartment': [f for f in feats if '_Nuclear' in f],
        'whole-cell compartment': whole,
        'all features': feats + ['Area'],
    }
    s = pd.read_parquet(args.store, columns=['run_id', 'Well', 'Cell', 'cell_line', 'treatment', 'time_min', 'use', 'pass_qc'] + feats)
    s = s[s.pass_qc & (s['use'] == 'main')]
    area = pd.concat([pd.read_parquet(os.path.join(args.harmonized_dir, f'{r}.parquet'), columns=['Well', 'Cell', 'Area']).assign(run_id=r)
                      for r in ['R0927', 'R0418', 'R0421']])
    s = s.merge(area, on=['run_id', 'Well', 'Cell']).reset_index(drop=True)
    rows = []
    for name, F in sets.items():
        X = np.nan_to_num(s[F].to_numpy(np.float32))
        # cell line, cross run
        tr = ((s.run_id == 'R0418') & (s.time_min == 0)).values
        for test in ['R0421', 'R0927']:
            te = ((s.run_id == test) & (s.time_min == 0)).values
            rows.append({'features': name, 'n_features': len(F), 'task': f'cell line, train R0418 → test {test}',
                         'accuracy': fit_eval(X[tr], s.cell_line[tr].values, X[te], s.cell_line[te].values)})
        # line x time within run(s)
        m = s.run_id.isin(['R0418', 'R0421']).values
        lab = (s.cell_line + '_' + s.time_min.astype(str)).values
        i_tr, i_te = train_test_split(np.where(m)[0], test_size=0.2, stratify=lab[m], random_state=0)
        rows.append({'features': name, 'n_features': len(F), 'task': 'line × time, random split (R0418+R0421)',
                     'accuracy': fit_eval(X[i_tr], lab[i_tr], X[i_te], lab[i_te])})
        # time within line, cross run
        accs = []
        for cl in st.CELL_LINES:
            tr = ((s.run_id == 'R0418') & (s.cell_line == cl)).values
            te = ((s.run_id == 'R0421') & (s.cell_line == cl)).values
            accs.append(fit_eval(X[tr], s.time_min[tr].values, X[te], s.time_min[te].values))
        rows.append({'features': name, 'n_features': len(F), 'task': 'time within line, train R0418 → test R0421',
                     'accuracy': float(np.mean(accs))})
        print(name, [round(r['accuracy'], 3) for r in rows[-4:]], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(args.out_table, sep='\t', index=False)
    print(res.pivot(index='features', columns='task', values='accuracy').round(3).to_string())


if __name__ == '__main__':
    main()
