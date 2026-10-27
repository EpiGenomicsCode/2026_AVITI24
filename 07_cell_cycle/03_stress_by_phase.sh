#!/bin/bash
# Figure 6: segment occupancy and cell-cycle-segment-resolved H2O2 response (PyDESeq2 + Cochran's Q).
# Output: figures/Figure 6/Fig6_*.svg, tables/Table4_phase_dependence.tsv (+ _segment_de, _occupancy)
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/stress_by_phase.py" \
	--cells "$DATA/cellcycle/cells.parquet" \
	--store "$DATA/ml/feature_store.parquet" \
	--features "$REPO/00_data/features_796.txt" \
	--de "$TABLES/Table2_pseudobulk_de_qc.tsv" \
	--panel_dir "$FIGS/Figure 6" \
	--out_table "$TABLES/Table4_phase_dependence.tsv"
