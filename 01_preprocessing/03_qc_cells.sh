#!/bin/bash
# Per-cell QC flags (nucleus present; area and total RNA within 3 MADs of the well median; >= 10 RNA counts).
# Two analysis tracks follow: "legacy" (all cells; reproduces the original analyses) and "qc" (QC-passing cells).
# Output: data/qc/<run>_qc.parquet, tables/Table1_qc_summary.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/qc_cells.py" \
	--harmonized_dir "$HARM_DIR" \
	--features "$REPO/00_data/features_796.txt" \
	--runs $ALL_RUNS \
	--out_dir "$DATA/qc" \
	--out_summary "$TABLES/Table1_qc_summary.tsv"
