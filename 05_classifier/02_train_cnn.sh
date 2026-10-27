#!/bin/bash
# Train 1D-CNN classifiers (GPU recommended; ~20 s/epoch on an A100 for the 16-class model).
#   legacy_*  : all cells, per-feature max over all cells, random split (reproduces the original models)
#   qc_*      : QC-passing cells
#   loro_*    : leave-one-run-out; train/validate on one replicate run, test on the other (max scaling from training run)
# Output: data/models/<name>/{model.pth,summary.json,history.tsv,test_report.tsv,test_confusion.tsv,test_predictions.parquet}
set -euo pipefail
source "$(dirname "$0")/../config.sh"

M="$DATA/models"
mkdir -p "$M"
STORE="$DATA/ml/feature_store.parquet"
FEATS="$REPO/00_data/features_796.txt"
train() { python "$BIN/train_cnn.py" --store "$STORE" --features "$FEATS" "$@"; }

# Three lanes run in parallel (small-batch training does not saturate one GPU); each lane is sequential.
(
	# Cell line x time (16 classes), random split
	train --runs $H2O2_RUNS --epochs 250 --out_dir "$M/legacy_16class"
	# Cell line, untreated cells (4 classes), random split
	train --runs $H2O2_RUNS --times 0 --epochs 100 --out_dir "$M/legacy_4class"
	train --runs $H2O2_RUNS --times 0 --epochs 100 --qc --out_dir "$M/qc_4class"
) > "$M/lane1.log" 2>&1 &
(
	train --runs $H2O2_RUNS --epochs 250 --qc --out_dir "$M/qc_16class"
	# Held-out run: cell line (untreated); test on the other replicate run, the 2024 run and A549 wells of later runs
	train --runs R0418 --split by_run --test_runs R0421 R0927 R0716A R0819A --test_use main multistress \
		--times 0 --qc --scale_on train --epochs 100 --out_dir "$M/loro_4class_train0418"
	train --runs R0421 --split by_run --test_runs R0418 R0927 R0716A R0819A --test_use main multistress \
		--times 0 --qc --scale_on train --epochs 100 --out_dir "$M/loro_4class_train0421"
) > "$M/lane2.log" 2>&1 &
(
	# Held-out run: cell line x time (0/5/15 min; 12 classes)
	train --runs R0418 --split by_run --test_runs R0421 --times 0 5 15 --qc --scale_on train --epochs 250 --out_dir "$M/loro_12class_train0418"
	train --runs R0421 --split by_run --test_runs R0418 --times 0 5 15 --qc --scale_on train --epochs 250 --out_dir "$M/loro_12class_train0421"
) > "$M/lane3.log" 2>&1 &
wait
