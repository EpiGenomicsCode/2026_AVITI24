#!/bin/bash
# Assemble the final Supplemental Tables 1-6 (one Excel workbook per Results topic, numbered in order of first citation).
# Output: tables/supplementary/Supplemental_Table_{1..6}.xlsx
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/compile_supp_tables.py" --tables_dir "$TABLES" --repo "$REPO" --models_dir "$DATA/models" \
	--out_dir "$TABLES/supplementary"
