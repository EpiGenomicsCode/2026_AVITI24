#!/bin/bash
# Per-well mean signal for every feature, for both analysis tracks.
# Output: data/pseudobulk/well_{means,sums}_{legacy,qc}.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

mkdir -p "$DATA/pseudobulk"
for track in legacy qc; do
	python "$BIN/pseudobulk.py" \
		--harmonized_dir "$HARM_DIR" \
		--qc_dir "$DATA/qc" \
		--features "$REPO/00_data/features_796.txt" \
		--runs $ALL_RUNS \
		--track $track \
		--out_tsv "$DATA/pseudobulk/well_means_${track}.tsv" \
		--out_sums "$DATA/pseudobulk/well_sums_${track}.tsv"
done
