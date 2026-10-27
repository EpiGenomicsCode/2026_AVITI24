#!/bin/bash
# Validation suite: legacy-matrix parity, APSO equivalence with the original implementation, manuscript key numbers.
set -euo pipefail
source "$(dirname "$0")/../config.sh"
python "$REPO/tests/test_01_legacy_matrix.py" "$DATA/ml/AVITI24_Normal-Large.tsv" "$REPO/tests/expected/AVITI24_Normal-Large_excerpt.tsv"
CUDA_VISIBLE_DEVICES="" python "$REPO/tests/test_06_apso_equivalence.py" "$REPO"
python "$REPO/tests/test_10_key_numbers.py" "$TABLES"
