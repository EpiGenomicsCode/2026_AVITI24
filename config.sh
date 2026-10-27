#!/bin/bash
# Shared configuration sourced by every pipeline script.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO
export BIN="$REPO/bin"
export DATA="${AVITI24_DATA:-$REPO/data}"
export FIGS="$REPO/figures"
export TABLES="$REPO/tables"
# Raw RawCellStats parquet files (populated by 00_data/01_get_data.sh)
export RAW_DIR="${RAW_DIR:-$DATA/raw}"
export HARM_DIR="$DATA/harmonized"
# Main H2O2 time-course runs
export H2O2_RUNS="R0927 R0418 R0421"
export ALL_RUNS="R0927 R0418 R0421 R0716A R0819A"
# Optional: activate the analysis environment (conda env "aviti24" or a venv path)
if [[ -n "$AVITI24_ENV" && -f "$AVITI24_ENV/bin/activate" ]]; then
	source "$AVITI24_ENV/bin/activate"
fi
mkdir -p "$DATA" "$FIGS" "$TABLES"
