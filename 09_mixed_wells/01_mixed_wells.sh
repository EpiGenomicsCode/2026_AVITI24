#!/bin/bash
# Supplementary Figure 4 (co-culture QC): composition, homotypic clustering, neighbor signal spillover.
# Output: figures/Supplementary Figure 4/SuppFig4_*.svg, tables/Table3_mixed_wells.xlsx
set -euo pipefail
source "$(dirname "$0")/../config.sh"

# Sensitivity: composition using all cells (QC removes most HepG2 cells of this run; nuclear segmentation failure)
python "$BIN/mixed_wells.py" --all_cells \
	--store "$DATA/ml/feature_store.parquet" \
	--harmonized_dir "$HARM_DIR" \
	--features "$REPO/00_data/features_796.txt" \
	--out_table "$TABLES/Table3_mixed_wells.xlsx"

# Main analysis (QC-passing cells); composition panel uses the all-cell estimate above
python "$BIN/mixed_wells.py" \
	--store "$DATA/ml/feature_store.parquet" \
	--harmonized_dir "$HARM_DIR" \
	--features "$REPO/00_data/features_796.txt" \
	--panel_dir "$FIGS/Supplementary Figure 4" \
	--out_table "$TABLES/Table3_mixed_wells.xlsx"

