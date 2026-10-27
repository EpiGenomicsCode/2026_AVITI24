#!/bin/bash
# Pure vs mixed wells: does co-culture alter baseline profiles or the 30-min H2O2 response?
# Output: tables/Table3_coculture_response.tsv (+ _profiles, _calls)
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/coculture_response.py" \
	--store "$DATA/ml/feature_store.parquet" \
	--features "$REPO/00_data/features_796.txt" \
	--out_table "$TABLES/Table3_coculture_response.tsv"
