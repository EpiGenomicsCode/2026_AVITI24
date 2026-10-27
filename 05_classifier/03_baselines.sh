#!/bin/bash
# Logistic-regression and XGBoost baselines on the same splits as the CNNs (02_train_cnn.sh).
# Output: data/models/<name>/{logreg,xgboost}_summary.json
set -euo pipefail
source "$(dirname "$0")/../config.sh"

M="$DATA/models"
base() { python "$BIN/baselines.py" --store "$DATA/ml/feature_store.parquet" --features "$REPO/00_data/features_796.txt" "$@"; }

base --runs $H2O2_RUNS --out_dir "$M/legacy_16class"
base --runs $H2O2_RUNS --qc --out_dir "$M/qc_16class"
base --runs $H2O2_RUNS --times 0 --out_dir "$M/legacy_4class"
base --runs $H2O2_RUNS --times 0 --qc --out_dir "$M/qc_4class"
base --runs R0418 --split by_run --test_runs R0421 --times 0 5 15 --qc --scale_on train --out_dir "$M/loro_12class_train0418"
base --runs R0421 --split by_run --test_runs R0418 --times 0 5 15 --qc --scale_on train --out_dir "$M/loro_12class_train0421"
base --runs R0418 --split by_run --test_runs R0421 R0927 R0716A R0819A --test_use main multistress \
	--times 0 --qc --scale_on train --out_dir "$M/loro_4class_train0418"
base --runs R0421 --split by_run --test_runs R0418 R0927 R0716A R0819A --test_use main multistress \
	--times 0 --qc --scale_on train --out_dir "$M/loro_4class_train0421"
