#!/usr/bin/env python
"""Train the 1D-CNN cell classifier used for APSO (architecture and optimization as in the original analysis).

Faithful to the original training script (train_tsv_cnn_w_metrics.py): SimpleCNN (3 conv + AvgPool, dropout 0.3),
Adam lr 1e-4, batch size 64, class-balanced cross-entropy, NaN -> 0, per-feature max scaling, model selection on
validation accuracy. Note the original called clip_grad_norm_ before backward(), so clipping had no effect; it is
omitted here. Differences: batches are drawn from GPU-resident tensors (speed), the data are split into
train / validation (model selection) / test (reporting) sets, and splits can be made by run.

Split modes
  random : stratified random split of all selected cells (as in the original analysis, plus a separate test set)
  by_run : train/validation on --train_runs (random split), test on --test_runs (held-out run)
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch import nn


class SimpleCNN(nn.Module):
    def __init__(self, input_size, num_classes, dropout_p=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.AvgPool1d(2)
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc1 = nn.Linear((input_size // 8) * 64, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


def select(df, args, use=None):
    m = df['use'].isin(use or args.use) & df['treatment'].isin(args.treatments)
    if args.times is not None:
        m &= df['time_min'].isin(args.times)
    if args.cell_lines:
        m &= df['cell_line'].isin(args.cell_lines)
    if args.qc:
        m &= df['pass_qc']
    return df[m]


@torch.no_grad()
def predict(model, X, bs=8192):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(F.softmax(model(X[i:i + bs]), dim=1))
    return torch.cat(out).cpu().numpy()


def prepare(args, feats):
    """Select cells, split and scale exactly as for the CNN (shared with baselines.py)."""
    store = pd.read_parquet(args.store, columns=['run_id', 'Well', 'Cell', 'cell_line', 'treatment', 'time_min', 'use',
                                                 'pass_qc', 'label'] + feats)
    data = select(store[store.run_id.isin(args.runs)], args)
    labels = sorted(data['label'].unique())
    lab2idx = {l: i for i, l in enumerate(labels)}
    X = np.nan_to_num(data[feats].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y = data['label'].map(lab2idx).to_numpy(np.int64)
    idx = np.arange(len(y))
    if args.split == 'random':
        tr, te = train_test_split(idx, test_size=args.test_frac, stratify=y, random_state=args.seed)
        tr, va = train_test_split(tr, test_size=args.val_frac / (1 - args.test_frac), stratify=y[tr], random_state=args.seed)
        Xte, yte, test_meta = X[te], y[te], data.iloc[te]
    else:
        tr, va = train_test_split(idx, test_size=args.val_frac, stratify=y, random_state=args.seed)
        test = select(store[store.run_id.isin(args.test_runs)], args, use=args.test_use)
        test = test[test['label'].isin(labels)]
        Xte = np.nan_to_num(test[feats].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        yte, test_meta = test['label'].map(lab2idx).to_numpy(np.int64), test
    fmax = (X if args.scale_on == 'all' else X[tr]).max(axis=0)
    fmax[fmax == 0] = 1.0
    scale = (lambda a: np.clip(a / fmax, 0, None)) if args.scale_on == 'all' else (lambda a: a / fmax)
    return dict(labels=labels, X=X, y=y, tr=tr, va=va, Xte=Xte, yte=yte, test_meta=test_meta, fmax=fmax, scale=scale)


def add_data_args(ap):
    ap.add_argument('--store', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--runs', nargs='+', required=True, help='runs used for training (and testing in random mode)')
    ap.add_argument('--split', choices=['random', 'by_run'], default='random')
    ap.add_argument('--test_runs', nargs='*', default=[])
    ap.add_argument('--use', nargs='+', default=['main'])
    ap.add_argument('--test_use', nargs='+', help='metadata "use" categories allowed in --test_runs (default: --use)')
    ap.add_argument('--treatments', nargs='+', default=['none', 'H2O2'])
    ap.add_argument('--times', nargs='*', type=int)
    ap.add_argument('--cell_lines', nargs='*')
    ap.add_argument('--qc', action='store_true', help='restrict to QC-passing cells')
    ap.add_argument('--scale_on', choices=['all', 'train'], default='all',
                    help='compute per-feature max on all selected cells (original) or training cells only')
    ap.add_argument('--val_frac', type=float, default=0.1)
    ap.add_argument('--test_frac', type=float, default=0.1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_data_args(ap)
    ap.add_argument('--epochs', type=int, default=250)
    ap.add_argument('--patience', type=int, default=30, help='early stopping on validation accuracy (0 = off)')
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    feats = [l.strip() for l in open(args.features) if l.strip()]

    D = prepare(args, feats)
    labels, X, y, tr, va, Xte, yte, test_meta, fmax, scale = (D[k] for k in
        ('labels', 'X', 'y', 'tr', 'va', 'Xte', 'yte', 'test_meta', 'fmax', 'scale'))

    Xtr = torch.tensor(scale(X[tr]), device=dev)
    ytr = torch.tensor(y[tr], device=dev)
    Xva = torch.tensor(scale(X[va]), device=dev)
    Xte_t = torch.tensor(scale(Xte), device=dev)

    model = SimpleCNN(len(feats), len(labels)).to(dev)
    cw = compute_class_weight('balanced', classes=np.arange(len(labels)), y=y[tr])
    crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=dev))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    hist, best, best_ep, wait = [], -1, -1, 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(ytr), device=dev)
        tot = 0.0
        for i in range(0, len(perm), args.batch_size):
            b = perm[i:i + args.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = crit(model(Xtr[b]), ytr[b])
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        pva = predict(model, Xva)
        acc = accuracy_score(y[va], pva.argmax(1))
        f1 = f1_score(y[va], pva.argmax(1), average='macro')
        hist.append({'epoch': ep, 'train_loss': tot / len(ytr), 'val_acc': acc, 'val_macro_f1': f1, 'sec': time.time() - t0})
        print(f"epoch {ep:3d} loss {tot / len(ytr):.4f} val_acc {acc:.4f} val_f1 {f1:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best, best_ep, wait = acc, ep, 0
            torch.save({'epoch': ep, 'model_state_dict': model.state_dict(), 'val_accuracy': acc,
                        'label_map': dict(enumerate(labels)), 'feature_max': fmax.tolist(), 'features': feats,
                        'args': vars(args)}, os.path.join(args.out_dir, 'model.pth'))
        else:
            wait += 1
            if args.patience and wait >= args.patience:
                print(f'early stop at epoch {ep} (best {best_ep})')
                break

    ck = torch.load(os.path.join(args.out_dir, 'model.pth'), map_location=dev, weights_only=False)
    model.load_state_dict(ck['model_state_dict'])
    pte = predict(model, Xte_t)
    pred = pte.argmax(1)
    present = sorted(set(yte))
    rep = classification_report(yte, pred, labels=present, target_names=[labels[i] for i in present], output_dict=True, zero_division=0)
    try:
        auroc = roc_auc_score(yte, pte[:, present] / pte[:, present].sum(1, keepdims=True), multi_class='ovr', labels=present) if len(present) > 2 else float('nan')
    except ValueError:
        auroc = float('nan')
    summary = {'n_train': int(len(tr)), 'n_val': int(len(va)), 'n_test': int(len(yte)), 'best_epoch': best_ep,
               'val_acc': best, 'test_acc': accuracy_score(yte, pred), 'test_macro_f1': f1_score(yte, pred, average='macro'),
               'test_auroc_ovr': auroc, 'labels': labels, 'args': vars(args)}
    json.dump(summary, open(os.path.join(args.out_dir, 'summary.json'), 'w'), indent=1)
    pd.DataFrame(hist).to_csv(os.path.join(args.out_dir, 'history.tsv'), sep='\t', index=False)
    pd.DataFrame(rep).T.to_csv(os.path.join(args.out_dir, 'test_report.tsv'), sep='\t')
    cm = confusion_matrix(yte, pred, labels=range(len(labels)))
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(os.path.join(args.out_dir, 'test_confusion.tsv'), sep='\t')
    out = test_meta[['run_id', 'Well', 'Cell', 'label']].copy()
    out['pred'] = [labels[i] for i in pred]
    out['p_max'] = pte.max(1)
    out.to_parquet(os.path.join(args.out_dir, 'test_predictions.parquet'), index=False)
    print(json.dumps({k: v for k, v in summary.items() if k not in ('args', 'labels')}, indent=1))


if __name__ == '__main__':
    main()
