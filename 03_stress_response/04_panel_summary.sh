#!/bin/bash
# Supplemental Tables 1 and 2: per-well detection of every count feature, and the share of targets that changed
# significantly in each differential-abundance comparison.
# Output: tables/Table1_feature_detection.tsv, tables/Table2_fraction_significant.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/panel_summary.py" \
	--sums "$DATA/pseudobulk/well_sums_qc.tsv" \
	--features "$REPO/00_data/features_796.txt" \
	--de "$TABLES/Table2_pseudobulk_de_qc.tsv" \
	--de_extended "$TABLES/Table2_A549_extended_de_qc.tsv" \
	--out_detection "$TABLES/Table1_feature_detection.tsv" \
	--out_fraction "$TABLES/Table2_fraction_significant.tsv"
