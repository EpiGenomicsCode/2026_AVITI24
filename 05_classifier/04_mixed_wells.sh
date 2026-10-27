#!/bin/bash
# Apply the held-out-run cell-line models (trained on one 2025 run, panel v2) to the 2024 run (panel v1),
# including the mixed-cell-line wells, and to the untreated A549 wells of the stressor runs.
# Output: tables/Table6_well_composition_<model>.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

for m in loro_4class_train0418 loro_4class_train0421; do
	python "$BIN/predict_wells.py" --model "$DATA/models/$m/model.pth" --store "$DATA/ml/feature_store.parquet" \
		--runs R0927 R0418 R0421 R0716A R0819A --times 0 --qc --out "$TABLES/Table6_well_composition_$m.tsv"
done
