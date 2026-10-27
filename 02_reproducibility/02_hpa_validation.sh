#!/bin/bash
# Orthogonal validation against bulk RNA-seq of the same cell lines (Human Protein Atlas cell-line atlas, v23).
# Output: figures/Supplementary Figure 2/SuppFig2_*.svg, tables/Table1_hpa_validation.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

mkdir -p "$DATA/external"
if [[ ! -f "$DATA/external/rna_celline.tsv" ]]; then
	curl -sL -o "$DATA/external/rna_celline.tsv.zip" https://www.proteinatlas.org/download/tsv/rna_celline.tsv.zip
	unzip -o -q "$DATA/external/rna_celline.tsv.zip" -d "$DATA/external"
fi
python "$BIN/hpa_validation.py" \
	--sums "$DATA/pseudobulk/well_sums_qc.tsv" \
	--features "$REPO/00_data/features_796.txt" \
	--hpa "$DATA/external/rna_celline.tsv" \
	--panel_dir "$FIGS/Supplementary Figure 2" \
	--out_table "$TABLES/Table1_hpa_validation.tsv"
