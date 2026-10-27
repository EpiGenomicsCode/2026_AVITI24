#!/bin/bash
# Supplementary Figure 1 (QC panels).
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/plot_qc.py" --summary "$TABLES/Table1_qc_summary.tsv" --qc_dir "$DATA/qc" --panel_dir "$FIGS/Supplementary Figure 1"
