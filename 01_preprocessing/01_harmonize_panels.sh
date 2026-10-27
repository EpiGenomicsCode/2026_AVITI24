#!/bin/bash
# Harmonize all runs to Teton panel v2 feature names and attach curated well metadata.
# Output: data/harmonized/<run_id>.parquet
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/harmonize_runs.py" \
	--raw_dir "$RAW_DIR" \
	--metadata "$REPO/00_data/metadata_curated.tsv" \
	--panel_map "$REPO/00_data/panel_map_v1_to_v2.tsv" \
	--out_dir "$HARM_DIR"
