#!/bin/bash
# Figure 8: classifier accuracy (CNN vs baselines; random vs held-out run), held-out-run confusion,
# cross-run/cross-panel composition (incl. mixed wells), APSO top features and quality.
# Output: figures/Figure 8/Fig8_*.svg, tables/Table6_classifier_apso_accuracy.tsv and _mixed_deconvolution.tsv
set -euo pipefail
source "$(dirname "$0")/../config.sh"

python "$BIN/plot_classifier.py" \
	--models_dir "$DATA/models" \
	--composition "$TABLES/Table6_well_composition_loro_4class_train0418.tsv" \
	--apso_prefix "$TABLES/Table6_apso_qc_4class" \
	--panel_dir "$FIGS/Figure 8" \
	--out_tables_prefix "$TABLES/Table6_classifier_apso"
