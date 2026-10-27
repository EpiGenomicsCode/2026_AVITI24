#!/bin/bash
# Supplementary Figure 6: APSO importance heatmaps for the cell-line and cell line x time models (QC track).
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/plot_apso_supp.py" \
	--importance "$TABLES/Table6_apso_qc_4class_importance.tsv" "$TABLES/Table6_apso_qc_16class_importance.tsv" \
	--titles "Cell line" "Cell line × time" \
	--names SuppFig6_A_cell_line SuppFig6_B_line_time \
	--panel_dir "$FIGS/Supplementary Figure 6"
