#!/bin/bash
# Supplemental Table 4: the 93 reference genes used for the ordering versus the periodic targets (Fig. 5D) and the
# phase-resolved H2O2 response (Fig. 6).
# Output: tables/Table4_reference_genes_genes.tsv, tables/Table4_reference_genes_summary.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/cell_cycle_reference.py" \
	--loadings "$TABLES/Table4_cellcycle_pca_loadings.tsv" \
	--periodicity "$TABLES/Table4_periodicity.tsv" \
	--phase "$TABLES/Table4_phase_dependence.tsv" \
	--out_prefix "$TABLES/Table4_reference_genes"
