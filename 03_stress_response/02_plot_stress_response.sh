#!/bin/bash
# Figure 2: replicate-aware H2O2 stress response (heatmap, exemplar trajectories, counts).
# Output: figures/Figure 2/Fig2_*.svg, tables/Table2_target_clusters.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/plot_stress.py" \
	--de "$TABLES/Table2_pseudobulk_de_qc.tsv" \
	--sums "$DATA/pseudobulk/well_sums_qc.tsv" \
	--size_factors "$DATA/pseudobulk/size_factors_qc.tsv" \
	--exemplars FOS.B04 JUN.B02 DDIT3.B07 DUSP1.B03 GADD45G.B03 MAP3K5.B05 phosY15-CDK2.B01 phosS317-Chk1.B01 ERK1_ERK2.B01 \
	--panel_dir "$FIGS/Figure 2" \
	--out_clusters "$TABLES/Table2_target_clusters.tsv"
