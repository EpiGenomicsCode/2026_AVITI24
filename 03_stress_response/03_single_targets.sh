#!/bin/bash
# Supplementary Figure 3: per-cell count distributions of exemplar targets across the treatment course.
# Output: figures/Supplementary Figure 3/SuppFig3_targets.svg, tables/Table2_single_target_distributions.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/plot_single_targets.py" --store "$DATA/ml/feature_store.parquet" \
	--panel_dir "$FIGS/Supplementary Figure 3" --out_table "$TABLES/Table2_single_target_distributions.tsv"
