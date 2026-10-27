#!/bin/bash
# Aggregate APSO runs: per-class importance, top-10 features, convergence and split-half stability.
# Output: tables/Table6_apso_<model>_{importance,top10,quality}.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

for m in legacy_4class qc_4class legacy_16class qc_16class; do
	python "$BIN/apso_aggregate.py" --apso_dir "$DATA/apso/$m" --store "$DATA/ml/feature_store.parquet" \
		--model_summary "$DATA/models/$m/summary.json" --out_prefix "$TABLES/Table6_apso_$m"
done
