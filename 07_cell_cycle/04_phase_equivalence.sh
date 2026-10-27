#!/bin/bash
# Supplemental Table 4: quantitative test of phase independence of the H2O2 response (within-well paired test, equivalence,
# variance decomposition into cell line and cell-cycle segment, IEG-score bootstrap, size scaling).
# Output: tables/Table4_phase_*.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/phase_equivalence.py" \
	--het "$TABLES/Table4_phase_dependence.tsv" \
	--de "$TABLES/Table2_pseudobulk_de_qc.tsv" \
	--cells "$DATA/cellcycle/cells.parquet" \
	--store "$DATA/ml/feature_store.parquet" \
	--harm_dir "$HARM_DIR" \
	--features "$REPO/00_data/features_796.txt" \
	--nboot 300 \
	--out_prefix "$TABLES/Table4_phase"
