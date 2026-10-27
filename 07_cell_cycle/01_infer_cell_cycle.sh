#!/bin/bash
# Per-cell cell-cycle phase, angle/position, DNA content and local density for the H2O2 time course.
# Output: data/cellcycle/cells.parquet, tables/Table4_cellcycle_pca_loadings.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

mkdir -p "$DATA/cellcycle"
python "$BIN/cell_cycle.py" \
	--store "$DATA/ml/feature_store.parquet" \
	--harmonized_dir "$HARM_DIR" \
	--features "$REPO/00_data/features_796.txt" \
	--runs $H2O2_RUNS \
	--out "$DATA/cellcycle/cells.parquet" \
	--out_loadings "$TABLES/Table4_cellcycle_pca_loadings.tsv"
