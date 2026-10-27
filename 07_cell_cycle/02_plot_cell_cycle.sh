#!/bin/bash
# Figure 5: cell-cycle projection, score and DNA-content profiles, periodic target clusters.
# Output: figures/Figure 5/Fig5_*.svg, tables/Table4_periodicity.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/plot_cell_cycle.py" \
	--cells "$DATA/cellcycle/cells.parquet" \
	--store "$DATA/ml/feature_store.parquet" \
	--features "$REPO/00_data/features_796.txt" \
	--panel_dir "$FIGS/Figure 5" \
	--out_table "$TABLES/Table4_periodicity.tsv"
