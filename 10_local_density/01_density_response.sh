#!/bin/bash
# Supplementary Figure 5: local cell crowding and the acute H2O2 response in pure wells of the time-course runs.
# Output: data/density/cells_density.parquet, tables/Table3_density_*.tsv,
#         figures/Supplementary Figure 5/SuppFig5_*.svg
set -euo pipefail
source "$(dirname "$0")/../config.sh"
mkdir -p "$DATA/density"

python "$BIN/density_features.py" \
	--data_dir "$DATA" \
	--features "$REPO/00_data/features_796.txt" \
	--runs R0418 R0421 R0927 \
	--de "$TABLES/Table2_pseudobulk_de_qc.tsv" \
	--out "$DATA/density/cells_density.parquet"

python "$BIN/density_response.py" \
	--cells "$DATA/density/cells_density.parquet" \
	--store "$DATA/ml/feature_store.parquet" \
	--out_prefix "$TABLES/Table3_density" \
	--panel_dir "$FIGS/Supplementary Figure 5" \
	--de "$TABLES/Table2_pseudobulk_de_qc.tsv"
