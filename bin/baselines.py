#!/usr/bin/env python
"""Non-CNN baselines on exactly the same cells, splits and scaling as train_cnn.py.

  logreg  : multinomial logistic regression (L2, lbfgs) on max-scaled features; fitted on a stratified subsample of
            the training set (--logreg_max_train cells) for tractability
  xgboost : gradient-boosted trees (hist, GPU if available; <= 400 rounds, depth 6), early stopping on the validation
            set; fitted on a stratified subsample of the training set (--xgb_max_train cells)
Writes <out_dir>/<model>_summary.json and predictions.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.dirname(__file__))
from train_cnn import add_data_args, prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--models', nargs='+', default=['logreg', 'xgboost'])
    ap.add_argument('--logreg_max_train', type=int, default=200000)
    ap.add_argument('--xgb_max_train', type=int, default=300000)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    feats = [l.strip() for l in open(args.features) if l.strip()]
    D = prepare(args, feats)
    X, y, tr, va, Xte, yte, scale, labels = (D[k] for k in ('X', 'y', 'tr', 'va', 'Xte', 'yte', 'scale', 'labels'))
    Xtr, Xva, Xt = scale(X[tr]), scale(X[va]), scale(Xte)

    for m in args.models:
        if m == 'logreg':
            sub = tr if len(tr) <= args.logreg_max_train else train_test_split(
                np.arange(len(tr)), train_size=args.logreg_max_train, stratify=y[tr], random_state=args.seed)[0]
            Xs = Xtr if len(tr) <= args.logreg_max_train else Xtr[sub]
            ys = y[tr] if len(tr) <= args.logreg_max_train else y[tr][sub]
            clf = LogisticRegression(max_iter=500, C=1.0, class_weight='balanced', n_jobs=16)
            clf.fit(Xs, ys)
            pred = clf.predict(Xt)
        else:
            dev = 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES', '0') != '' else 'cpu'
            clf = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.2, subsample=0.8, colsample_bytree=0.5,
                                    tree_method='hist', device=dev, early_stopping_rounds=20, eval_metric='mlogloss',
                                    random_state=args.seed)
            sub = np.arange(len(tr)) if len(tr) <= args.xgb_max_train else train_test_split(
                np.arange(len(tr)), train_size=args.xgb_max_train, stratify=y[tr], random_state=args.seed)[0]
            clf.fit(Xtr[sub], y[tr][sub], eval_set=[(Xva, y[va])], verbose=False)
            pred = clf.predict(Xt)
        summ = {'model': m, 'n_train': int(len(tr)), 'n_test': int(len(yte)), 'test_acc': accuracy_score(yte, pred),
                'test_macro_f1': f1_score(yte, pred, average='macro'), 'labels': labels, 'args': vars(args)}
        json.dump(summ, open(os.path.join(args.out_dir, f'{m}_summary.json'), 'w'), indent=1)
        out = D['test_meta'][['run_id', 'Well', 'Cell', 'label']].copy()
        out['pred'] = [labels[i] for i in pred]
        out.to_parquet(os.path.join(args.out_dir, f'{m}_test_predictions.parquet'), index=False)
        print(f"{m}: test_acc {summ['test_acc']:.4f} macro_f1 {summ['test_macro_f1']:.4f}", flush=True)


if __name__ == '__main__':
    main()
