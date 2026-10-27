#!/bin/bash
# Supplementary Figure 4C: bound on stress-induced transfer of the immediate-early response to neighboring cells
# in the R0927 co-cultures (interaction of A549 exposure with treatment; permutation null; neighbor definitions).
# Output: data/coculture/cells_R0927_mix.parquet, tables/Table3_neighbor_*.tsv,
#         figures/Supplementary Figure 4/SuppFig4_C_neighbor_transfer_bound.svg
set -euo pipefail
source "$(dirname "$0")/../config.sh"
mkdir -p "$DATA/coculture"

python "$BIN/coculture_cells.py" \
	--store "$DATA/ml/feature_store.parquet" \
	--harmonized_dir "$HARM_DIR" \
	--features "$REPO/00_data/features_796.txt" \
	--out "$DATA/coculture/cells_R0927_mix.parquet"

python "$BIN/neighbor_bound.py" \
	--cells "$DATA/coculture/cells_R0927_mix.parquet" \
	--n_perm 1000 \
	--out_prefix "$TABLES/Table3_neighbor" \
	--panel_dir "$FIGS/Supplementary Figure 4"
