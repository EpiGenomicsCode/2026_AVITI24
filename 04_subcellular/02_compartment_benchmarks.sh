#!/bin/bash
# Supplemental Table 5: nuclear-compartment benchmarks (cell-paint stains), replicate-run reproducibility of
# nuclear-fraction changes, responsive versus abundance-matched transcripts, decreased transcripts by compartment.
# Output: tables/Table5_compartment_*.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/compartment_benchmarks.py" \
	--harmonized_dir "$HARM_DIR" \
	--qc_dir "$DATA/qc" \
	--sums "$DATA/pseudobulk/well_sums_qc.tsv" \
	--features "$REPO/00_data/features_796.txt" \
	--de "$TABLES/Table2_pseudobulk_de_qc.tsv" \
	--de_extended "$TABLES/Table2_A549_extended_de_qc.tsv" \
	--nuclear_fraction "$TABLES/Table5_nuclear_fraction.tsv" \
	--compartment_lfc "$TABLES/Table5_nuclear_fraction_compartment_lfc_A549.tsv" \
	--out_prefix "$TABLES/Table5_compartment"
