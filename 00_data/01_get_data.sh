#!/bin/bash
# Stage the AVITI24 RawCellStats parquet files into data/raw and verify checksums.
#   Option 1 (local copy): LOCAL_RAW=/path/to/AVITI24_RAW_PARQUET bash 01_get_data.sh
#   Option 2 (archive):    downloads from Zenodo (DOI to be assigned at submission)
set -euo pipefail
source "$(dirname "$0")/../config.sh"

ZENODO_URL="https://zenodo.org/records/XXXXXXX/files"   # TODO: assign at deposition
mkdir -p "$RAW_DIR"
cd "$RAW_DIR"

while read -r md5 file; do
	if [[ ! -e "$file" ]]; then
		if [[ -n "${LOCAL_RAW:-}" ]]; then
			ln -s "$LOCAL_RAW/$file" "$file"
		else
			wget -q "$ZENODO_URL/$file"
		fi
	fi
done < "$REPO/00_data/raw_md5.txt"

md5sum -c "$REPO/00_data/raw_md5.txt"
