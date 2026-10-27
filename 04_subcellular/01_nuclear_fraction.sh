#!/bin/bash
# Figure 7: nuclear enrichment of targets (validation against expected localization) and H2O2-induced redistribution.
# Output: figures/Figure 7/Fig7_*.svg, tables/Table5_nuclear_fraction.tsv (+ _baseline.tsv)
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/subcellular.py" \
	--sums "$DATA/pseudobulk/well_sums_qc.tsv" \
	--qc_dir "$DATA/qc" \
	--harmonized_dir "$HARM_DIR" \
	--features "$REPO/00_data/features_796.txt" \
	--de "$TABLES/Table2_pseudobulk_de_qc.tsv" \
	--de_extended "$TABLES/Table2_A549_extended_de_qc.tsv" \
	--panel_dir "$FIGS/Figure 7" \
	--out_table "$TABLES/Table5_nuclear_fraction.tsv"
