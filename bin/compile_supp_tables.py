#!/usr/bin/env python
"""Assemble the final Supplemental Tables (one Excel workbook per Results topic) from analysis outputs.

Supplemental Tables 1-6 are numbered in order of first citation in the manuscript. Each workbook's first sheet
('README') gives the table title in its first row and then lists every sheet with its section and description;
large per-cell objects are not included.
"""
import argparse
import glob
import json
import os

import pandas as pd

APSO_PARTS = [('top10', 'top-10 features per class with observed log2 ratio'),
              ('quality', 'swarm convergence and split-half stability'),
              ('importance', 'importance of every feature for every class')]

# table number -> (title, [(section, [(sheet, source, description), ...]), ...])
TABLES = {
    1: ('Experimental design, data quality and validation', [
        ('Design and quality control', [
            ('design', 'metadata', 'Curated per-well annotation of all runs (cell line, treatment, exposure time, intended use)'),
            ('panel_map', 'panel_map', 'Harmonization of Teton panel release 1 (run R0927) to release 2 feature names'),
            ('features', 'features', 'The 796 per-cell features used for classification (whole-cell and nuclear)'),
            ('feature_detection', 'Table1_feature_detection.tsv', 'Summed counts per well of every RNA and protein feature in the pure wells of the time-course runs (QC-passing cells): minimum, median, maximum and wells with zero counts'),
            ('qc_per_well', 'Table1_qc_summary.tsv', 'Cells per well before/after QC and reasons for exclusion; per-well medians')]),
        ('Technical reproducibility and RNA-protein concordance', [
            ('replicate_R2', 'Table1_reproducibility.tsv', 'Replicate-run R² (R0418 vs R0421) per cell line, time and modality'),
            ('R0927_identity', 'Table1_reproducibility_R0927_identity.tsv', 'Run-centered correlation of panel-v1 wells with v2 cell-line centroids'),
            ('rna_protein', 'Table1_reproducibility_rna_protein.tsv', 'RNA and protein z-scores across cell lines for the 18 paired targets'),
            ('well_correlation', 'Table1_reproducibility_well_correlation.tsv', 'Pearson correlation of RNA profiles (log2 CPM) between every pair of untreated wells of the five panel-v2 runs (Fig. 1D)'),
            ('well_correlation_summary', 'Table1_reproducibility_well_correlation_summary.tsv', 'Well-pair correlations summarized by run and cell line')]),
        ('Comparison with bulk RNA-seq (Human Protein Atlas)', [
            ('hpa_summary', 'Table1_hpa_validation.tsv', 'Absolute and relative concordance; rank of the true line among 1,206 HPA lines'),
            ('hpa_per_gene', 'Table1_hpa_validation_per_gene.tsv', 'Per-gene correlation across the five cell lines')])]),
    2: ('Response to H2O2 and to four additional stressors', [
        ('H2O2 time course', [
            ('H2O2_DE_qc', 'Table2_pseudobulk_de_qc.tsv', 'PyDESeq2 (~ run + time), QC-passing cells, per cell line and modality'),
            ('H2O2_DE_all_cells', 'Table2_pseudobulk_de_legacy.tsv', 'As H2O2_DE_qc, all cells (original track)'),
            ('H2O2_DE_A549_extended', 'Table2_A549_extended_de_qc.tsv', 'A549 model including the H2O2 and mock wells of the stressor runs (four runs)'),
            ('fraction_significant', 'Table2_fraction_significant.tsv', 'Number and fraction of targets significant (FDR < 0.05) in each comparison of the time-course and A549 extended models; median-of-ratios size factors assume that most targets do not change'),
            ('H2O2_target_clusters', 'Table2_target_clusters.tsv', 'Cluster assignment of responsive targets (Fig. 2A)'),
            ('H2O2_per_cell_distributions', 'Table2_single_target_distributions.tsv', 'Per-well count distributions and Fano factors of exemplar targets (Supplemental Fig. 3), with the Fano fold changes expected for a uniform shift of all cells and for responses confined to 50% or 20% of cells')]),
        ('Five stressors in A549 cells', [
            ('stressor_DE', 'Table2_multistress_de.tsv', 'PyDESeq2 (~ run + condition) versus mock, per stressor and time'),
            ('stressor_axis_loadings', 'Table2_multistress_de_shared_axis_loadings.tsv', 'Loadings of responsive targets on the shared response axis'),
            ('stressor_axis_magnitude', 'Table2_multistress_de_shared_axis_magnitude.tsv', 'Magnitude of each well along the shared axis'),
            ('stressor_axis_summary', 'Table2_multistress_de_shared_axis_summary.tsv', 'Number of responsive targets, share of variation captured by the first two components of the uncentered fold-change matrix, and pairwise correlation between conditions'),
            ('stressor_condition_corr', 'Table2_multistress_de_condition_correlation.tsv', 'Pearson correlation between the fold-change profiles of every pair of conditions across responsive targets'),
            ('stressor_pJNK_ratio', 'Table2_multistress_pjnk_ratio.tsv', 'Phospho-JNK, total JNK and phospho minus total log2 fold change versus mock, per well (Fig. 3D)')])]),
    3: ('Co-cultured wells and local cell density', [
        ('Co-culture', [
            ('ieg_classifier_accuracy', 'Table3_coculture_ieg_classifier_accuracy.tsv', 'Accuracy on held-out pure-well cells of the classifier used to assign co-culture cells in Fig. 4 (immediate-early probes excluded)'),
            ('ieg_by_context', 'Table3_coculture_ieg.tsv', 'IEG score per cell line in pure and mixed wells, untreated and 30 min'),
            ('neighbor_test', 'Table3_coculture_ieg_neighbor_test.tsv', 'MCF7 IEG score versus number of A549 neighbors'),
            ('mixed_vs_pure_summary', 'Table3_coculture_response.tsv', 'Fold-change and baseline differences, mixed versus pure wells, versus well-to-well variability'),
            ('mixed_vs_pure_calls', 'Table3_coculture_response_calls.tsv', 'Targets differing consistently in both co-cultures'),
            ('mixed_vs_pure_profiles', 'Table3_coculture_response_profiles.tsv', 'Per-target fold changes and baselines with bootstrap SE, by context'),
            ('composition_all_cells', 'Table3_mixed_wells_composition_allcells.tsv', 'Composition of mixed wells (all cells), corrected for misclassification'),
            ('xlsx:Table3_mixed_wells.xlsx', None, {
                'classifier_accuracy': 'Accuracy of the cell-line classifier on held-out cells of the pure wells of run R0927',
                'composition': 'Composition of mixed wells (QC-passing cells), corrected for misclassification',
                'homotypic': 'Homotypic clustering: same-type fraction among the 10 nearest neighbors versus random relabeling',
                'spillover': 'Signal spillover: held-out marker signal versus number of heterotypic neighbors',
                'ieg_response': 'Immediate-early fold changes (30 vs 0 min) of high-confidence cells by context',
                'held_out_markers': 'Marker probes held out from the classifier and used for spillover estimates'}),
            ('neighbor_transfer_bound', 'Table3_neighbor_transfer_bound.tsv', 'Stress-induced transfer to MCF7 cells: interaction of A549 neighbor number with treatment, 95% CI, permutation null and bounds as a fraction of the A549 minus MCF7 response (Supplemental Fig. 4C)'),
            ('neighbor_robustness', 'Table3_neighbor_robustness.tsv', 'Transfer estimates for alternative neighbor definitions, covariates and directions'),
            ('neighbor_permutation', 'Table3_neighbor_permutation.tsv', 'Permutation null of the interaction slope (cell-line labels shuffled within tiles; 1000 permutations)')]),
        ('Local cell density', [
            ('density_quintiles', 'Table3_density_quintiles.tsv', 'Response by within-well crowding quintile from pooled counts, with tile-bootstrap 95% CI (Supplemental Fig. 5A,B)'),
            ('density_adjusted', 'Table3_density_adjusted.tsv', 'Most crowded minus least crowded response adjusted for cell area, cell-cycle position and total RNA, and within cell-area tertiles (Supplemental Fig. 5C)'),
            ('density_confounds', 'Table3_density_confounds.tsv', 'Correlation of crowding with cell area, total RNA and G1 membership; median crowding by well')])]),
    4: ('Cell-cycle inference and response by cell-cycle state', [
        ('Cell-cycle inference', [
            ('cc_pca_loadings', 'Table4_cellcycle_pca_loadings.tsv', 'Loadings of S and G2/M genes on the cell-cycle PCs, per cell line'),
            ('cc_periodicity', 'Table4_periodicity.tsv', 'Variance explained by cell-cycle position, peak position and cluster (number and name, as in Figure 5D) for every target'),
            ('reference_genes', 'Table4_reference_genes_genes.tsv', 'Every target: membership of the 93 S and G2/M reference genes used for the ordering, periodicity, cluster, peak position and the cell lines in which it responded to H2O2 at each time'),
            ('reference_genes_summary', 'Table4_reference_genes_summary.tsv', 'Overlap of reference genes and periodic targets, strongest periodic protein per cell line, and correlation of G1 and G2/M fold changes of the reference genes')]),
        ('Response by cell-cycle state', [
            ('phase_dependence', 'Table4_phase_dependence.tsv', 'Phase-resolved fold changes and Cochran Q heterogeneity tests'),
            ('phase_segment_DE', 'Table4_phase_dependence_segment_de.tsv', 'PyDESeq2 within each cell-cycle phase'),
            ('phase_occupancy', 'Table4_phase_dependence_occupancy.tsv', 'Fraction of cells per cell-cycle phase per well'),
            ('phase_ieg_by_position', 'Table4_phase_dependence_ieg_by_position.tsv', 'IEG fold change in ten cell-cycle bins with bootstrap CI (Fig. 6E)'),
            ('phase_paired_tests', 'Table4_phase_paired_tests.tsv', 'Within-well paired test of G2/M minus G1 log2 fold change for responsive targets (moderated, BH-adjusted)'),
            ('phase_paired_summary', 'Table4_phase_paired_summary.tsv', 'Paired test: fraction of responsive targets equivalent within 0.25 and 0.5 log2, and minimum detectable difference'),
            ('phase_equivalence_summary', 'Table4_phase_equivalence_summary.tsv', 'Equivalence from the phase-wise PyDESeq2 estimates (conservative)'),
            ('phase_variance', 'Table4_phase_variance.tsv', 'Variance of phase-resolved responses explained by cell line, cell-cycle phase and residual'),
            ('phase_ieg_bootstrap', 'Table4_phase_ieg_bootstrap.tsv', 'IEG-score fold change by phase and G2/M minus G1 difference with bootstrap 95% CI'),
            ('phase_size_scaling', 'Table4_phase_size_scaling.tsv', 'Cell area, total RNA and IEG increase per cell and per unit area by phase, relative to G1')])]),
    5: ('Subcellular partitioning', [
        ('Subcellular partitioning', [
            ('nuclear_fraction_DE', 'Table5_nuclear_fraction.tsv', 'Change in logit nuclear fraction, centered on the well median of each modality (moderated linear model); uncentered effects in delta_logit_uncentered'),
            ('baseline_enrichment', 'Table5_nuclear_fraction_baseline.tsv', 'Nuclear enrichment of every target in untreated cells'),
            ('compartment_lfc_A549', 'Table5_nuclear_fraction_compartment_lfc_A549.tsv', 'Nuclear and cytoplasmic fold changes, A549, four runs'),
            ('stain_enrichment', 'Table5_compartment_stain_enrichment.tsv', 'Nuclear-compartment share of each cell-paint stain relative to the nuclear share of cell area (median per cell, QC-passing cells, panel-v2 runs)'),
            ('reproducibility', 'Table5_compartment_reproducibility.tsv', 'Replicate-run (R0418 vs R0421) correlation of logit nuclear fraction in untreated wells and of its change at 5 and 15 min, with whole-cell log2 CPM changes for comparison'),
            ('responsive_vs_matched', 'Table5_compartment_responsive_vs_matched.tsv', 'Median absolute change in nuclear fraction of responsive transcripts versus abundance-matched non-responsive transcripts (permutation test)'),
            ('decreased_by_compartment', 'Table5_compartment_decreased_nuclear_larger.tsv', 'A549, 15 min: decreased transcripts whose nuclear decrease exceeds the cytoplasmic decrease')])]),
    6: ('Classifier performance, modality contributions and APSO feature attribution', [
        ('Classifier performance', [
            ('classifier_performance', 'classifier', 'Test accuracy and macro-F1 of the CNN and baselines for every split'),
            ('composition_R0418_model', 'Table6_well_composition_loro_4class_train0418.tsv', 'Predicted composition of wells of other runs (model trained on R0418)'),
            ('composition_R0421_model', 'Table6_well_composition_loro_4class_train0421.tsv', 'As above, model trained on R0421'),
            ('heldout_time_by_direction', 'Table6_classifier_apso_heldout_time_by_direction.tsv', 'Held-out-run cell line x time model (CNN), per training run: line, time and line x time accuracy, and the time confusion among cells assigned to the correct cell line')]),
        ('Modality contributions', [
            ('modality_ablation', 'Table6_modality_ablation.tsv', 'Accuracy of gradient-boosted trees trained on subsets of features')]),
        ('APSO', [
            (f'apso_{m}_{k}', f'Table6_apso_{m}_{k}.tsv', f'{m}: {desc}')
            for m in ['qc_4class', 'qc_16class', 'legacy_4class', 'legacy_16class'] for k, desc in APSO_PARTS])]),
}


def classifier_table(models_dir):
    rows = []
    for d in sorted(glob.glob(os.path.join(models_dir, '*'))):
        name = os.path.basename(d)
        for kind, f in [('CNN', 'summary.json'), ('logistic regression', 'logreg_summary.json'), ('XGBoost', 'xgboost_summary.json')]:
            p = os.path.join(d, f)
            if os.path.exists(p):
                s = json.load(open(p))
                rows.append({'model': name, 'classifier': kind, 'n_train': s.get('n_train'), 'n_test': s.get('n_test'),
                             'test_accuracy': s.get('test_acc'), 'test_macro_F1': s.get('test_macro_f1')})
    return pd.DataFrame(rows)


def load_source(src, args, special):
    if src == 'classifier':
        return classifier_table(args.models_dir)
    if src in special:
        path = special[src]
        if src == 'panel_map':
            return pd.read_csv(path, sep='\t', comment='#', header=None, names=['type', 'v1_name', 'v2_name', 'note'])
        if src == 'features':
            return pd.read_csv(path, sep='\t', header=None, names=['feature'])
        return pd.read_csv(path, sep='\t')
    return pd.read_csv(os.path.join(args.tables_dir, src), sep='\t')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tables_dir', required=True)
    ap.add_argument('--repo', required=True)
    ap.add_argument('--models_dir', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--only', type=int, nargs='*', help='compile only these table numbers')
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    special = {'metadata': os.path.join(args.repo, '00_data', 'metadata_curated.tsv'),
               'panel_map': os.path.join(args.repo, '00_data', 'panel_map_v1_to_v2.tsv'),
               'features': os.path.join(args.repo, '00_data', 'features_796.txt')}
    for n, (title, sections) in TABLES.items():
        if args.only and n not in args.only:
            continue
        out = os.path.join(args.out_dir, f'Supplemental_Table_{n}.xlsx')
        readme = [{'sheet': 'README', 'section': '', 'description': f'Supplemental Table {n}. {title}'}]
        seen = set()
        with pd.ExcelWriter(out) as xw:
            pd.DataFrame().to_excel(xw, sheet_name='README', index=False)
            for section, sheets in sections:
                for sheet, src, desc in sheets:
                    if sheet.startswith('xlsx:'):
                        parts = pd.read_excel(os.path.join(args.tables_dir, sheet[5:]), sheet_name=None)
                        items = [(k, df, desc.get(k, '')) for k, df in parts.items()]
                    else:
                        items = [(sheet, load_source(src, args, special), desc)]
                    for name, df, d in items:
                        assert len(name) <= 31 and name not in seen, name
                        seen.add(name)
                        df.to_excel(xw, sheet_name=name, index=False)
                        readme.append({'sheet': name, 'section': section, 'description': d})
            pd.DataFrame(readme).to_excel(xw, sheet_name='README', index=False)
        print(f'Supplemental Table {n}: {len(readme) - 1} sheets -> {out}')


if __name__ == '__main__':
    main()
