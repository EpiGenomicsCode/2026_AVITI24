#!/bin/bash
# Adversarial particle swarm optimization (100 runs x 500 particles x 20 steps per class) + integrated gradients,
# for the cell-line (4-class) and cell-line x time (16-class) models, legacy and QC tracks.
# Models whose outputs are already complete are skipped (resumable). Pass model names to restrict.
# Output: data/apso/<model>/<class>_{particle_avg,grad_avg,runs}.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

MODELS=${*:-legacy_4class qc_4class legacy_16class qc_16class}
for m in $MODELS; do
	n_cls=$(python -c "import json;print(len(json.load(open('$DATA/models/$m/summary.json'))['labels']))")
	n_done=$( (ls "$DATA/apso/$m"/*_runs.tsv 2>/dev/null || true) | wc -l)
	if [[ "$n_done" -ge "$n_cls" ]]; then echo "$m: complete, skipping"; continue; fi
	python "$BIN/apso.py" --model "$DATA/models/$m/model.pth" --n_runs 100 --particles 500 --epochs 20 \
		--out_dir "$DATA/apso/$m"
done
