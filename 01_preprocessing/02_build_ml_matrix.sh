#!/bin/bash
# Build per-cell classifier matrices (label + 796 max-scaled features) for the H2O2 time course.
# Output: data/ml/AVITI24_Normal-Large.tsv            (16 classes: 4 cell lines x 0/5/15/30 min)
#         data/ml/AVITI24_Normal-Large_CellLine-0.tsv (4 classes: untreated cells only)
set -euo pipefail
source "$(dirname "$0")/../config.sh"

OUT="$DATA/ml"
mkdir -p "$OUT"

python "$BIN/build_ml_matrix.py" \
	--harmonized_dir "$HARM_DIR" \
	--features "$REPO/00_data/features_796.txt" \
	--runs $H2O2_RUNS \
	--out_tsv "$OUT/AVITI24_Normal-Large.tsv" \
	--out_max "$OUT/feature_max.tsv" \
	--out_index "$OUT/AVITI24_Normal-Large_index.tsv"

# Untreated (0 min) cells only, for the cell-line classifier
awk -F'\t' '$1 ~ /_0$/' "$OUT/AVITI24_Normal-Large.tsv" > "$OUT/AVITI24_Normal-Large_CellLine-0.tsv"
cut -f1 "$OUT/AVITI24_Normal-Large_CellLine-0.tsv" | sort | uniq -c
