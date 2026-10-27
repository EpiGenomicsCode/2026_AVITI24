#!/bin/bash
# Cell-level feature store (raw values + metadata + QC flag) for all runs.
# Output: data/ml/feature_store.parquet
set -euo pipefail
source "$(dirname "$0")/../config.sh"

mkdir -p "$DATA/ml"
python "$BIN/build_feature_store.py" \
	--harmonized_dir "$HARM_DIR" \
	--qc_dir "$DATA/qc" \
	--features "$REPO/00_data/features_796.txt" \
	--runs $ALL_RUNS \
	--out "$DATA/ml/feature_store.parquet"
