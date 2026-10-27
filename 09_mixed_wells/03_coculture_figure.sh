#!/bin/bash
# Figure 4: the immediate-early response is cell-intrinsic and does not spread to neighboring cells (co-cultures).
# Output: figures/Figure 4/Fig4_*.svg, tables/Table3_coculture_ieg.tsv (+ _neighbor_test.tsv)
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/coculture_figure.py" \
	--store "$DATA/ml/feature_store.parquet" \
	--harmonized_dir "$HARM_DIR" \
	--features "$REPO/00_data/features_796.txt" \
	--profiles "$TABLES/Table3_coculture_response_profiles.tsv" \
	--panel_dir "$FIGS/Figure 4" \
	--out_table "$TABLES/Table3_coculture_ieg.tsv"
