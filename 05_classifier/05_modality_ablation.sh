#!/bin/bash
# Contribution of RNA, protein, cell paint and subcellular compartments to identity/treatment classification.
# Output: tables/Table6_modality_ablation.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/modality_ablation.py" \
	--store "$DATA/ml/feature_store.parquet" \
	--harmonized_dir "$HARM_DIR" \
	--features "$REPO/00_data/features_796.txt" \
	--out_table "$TABLES/Table6_modality_ablation.tsv"
