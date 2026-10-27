#!/bin/bash
# Figure 1: workflow schematic (A), run layouts (B), replicate-run concordance, well-well correlation across runs and
# RNA-protein concordance (C-G).
# Output: figures/Figure 1/Fig1_*.svg, tables/Table1_reproducibility.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/reproducibility.py" \
	--means "$DATA/pseudobulk/well_means_qc.tsv" \
	--sums "$DATA/pseudobulk/well_sums_qc.tsv" \
	--features "$REPO/00_data/features_796.txt" \
	--panel_dir "$FIGS/Figure 1" \
	--out_table "$TABLES/Table1_reproducibility.tsv"

# Figure 1A: workflow schematic (hand-drawn artwork with microscopy images), copied next to the data panels
cp "$REPO/00_data/artwork/Fig1A_workflow.svg" "$FIGS/Figure 1/Fig1_A_workflow.svg"

# Figure 1B: well layouts of the five runs, drawn from the curated metadata
python "$BIN/plot_plate_layouts.py" --metadata "$REPO/00_data/metadata_curated.tsv" --panel_dir "$FIGS/Figure 1"
