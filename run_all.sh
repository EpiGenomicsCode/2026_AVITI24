#!/bin/bash
# Reproduce every analysis, figure and table in order. Requires the raw parquet files (00_data/01_get_data.sh)
# and a GPU for the classifier/APSO steps (CPU works but is slow).
#   LOCAL_RAW=/path/to/AVITI24_RAW_PARQUET AVITI24_ENV=/path/to/env bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
step() { echo "=== $1"; bash "$1"; }

step 00_data/01_get_data.sh
step 01_preprocessing/01_harmonize_panels.sh
step 01_preprocessing/02_build_ml_matrix.sh
step 01_preprocessing/03_qc_cells.sh
step 01_preprocessing/04_pseudobulk.sh
step 01_preprocessing/05_plot_qc.sh
step 02_reproducibility/01_reproducibility.sh
step 02_reproducibility/02_hpa_validation.sh
step 03_stress_response/01_pseudobulk_de.sh
step 03_stress_response/02_plot_stress_response.sh
step 03_stress_response/03_single_targets.sh
step 03_stress_response/04_panel_summary.sh
step 04_subcellular/01_nuclear_fraction.sh
step 04_subcellular/02_compartment_benchmarks.sh
step 05_classifier/01_build_feature_store.sh
step 05_classifier/02_train_cnn.sh
step 05_classifier/03_baselines.sh
step 05_classifier/04_mixed_wells.sh
step 05_classifier/05_modality_ablation.sh
step 06_xai_apso/01_run_apso.sh
step 06_xai_apso/02_aggregate_apso.sh
step 06_xai_apso/03_plot_classifier_apso.sh
step 06_xai_apso/04_plot_apso_supp.sh
step 07_cell_cycle/01_infer_cell_cycle.sh
step 07_cell_cycle/02_plot_cell_cycle.sh
step 07_cell_cycle/03_stress_by_phase.sh
step 07_cell_cycle/04_phase_equivalence.sh
step 07_cell_cycle/05_reference_genes.sh
step 08_multistress/01_multistress.sh
step 09_mixed_wells/01_mixed_wells.sh
step 09_mixed_wells/02_coculture_response.sh
step 09_mixed_wells/03_coculture_figure.sh
step 09_mixed_wells/04_neighbor_bound.sh
step 10_local_density/01_density_response.sh
step 11_supplementary/01_compile_tables.sh
step tests/run_tests.sh
