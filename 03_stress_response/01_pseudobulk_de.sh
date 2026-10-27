#!/bin/bash
# Replicate-aware differential abundance (PyDESeq2, ~ run + time) on per-well pseudobulk counts.
#   (1) H2O2 time course, 4 cell lines, runs R0927/R0418/R0421
#   (2) A549 extended: adds the H2O2 and mock wells of the multi-stressor runs (R0716A, R0819A)
# Output: tables/Table2_pseudobulk_de_{qc,legacy}.tsv, tables/Table2_A549_extended_de_qc.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

for track in qc legacy; do
	python "$BIN/de_pseudobulk.py" \
		--sums "$DATA/pseudobulk/well_sums_${track}.tsv" \
		--features "$REPO/00_data/features_796.txt" \
		--runs $H2O2_RUNS \
		--label H2O2_timecourse \
		--out_tsv "$TABLES/Table2_pseudobulk_de_${track}.tsv" \
		--out_size_factors "$DATA/pseudobulk/size_factors_${track}.tsv"
done

python "$BIN/de_pseudobulk.py" \
	--sums "$DATA/pseudobulk/well_sums_qc.tsv" \
	--features "$REPO/00_data/features_796.txt" \
	--runs $H2O2_RUNS R0716A R0819A \
	--use main multistress \
	--cell_lines A549 \
	--label A549_extended \
	--out_tsv "$TABLES/Table2_A549_extended_de_qc.tsv"
