#!/bin/bash
# Figure 3: A549 stressor specificity (H2O2, TNF-a, CdCl2, DTT, LPS at 5 and 15 min; two runs).
# Output: figures/Figure 3/Fig3_*.svg, tables/Table2_multistress_de*.tsv, tables/Table2_multistress_pjnk_ratio.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/multistress.py" \
	--sums "$DATA/pseudobulk/well_sums_qc.tsv" \
	--features "$REPO/00_data/features_796.txt" \
	--de_timecourse "$TABLES/Table2_pseudobulk_de_qc.tsv" \
	--panel_dir "$FIGS/Figure 3" \
	--out_table "$TABLES/Table2_multistress_de.tsv"
