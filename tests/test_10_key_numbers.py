#!/usr/bin/env python
"""Check that numbers quoted in the manuscript match the pipeline outputs (tests/expected/key_numbers.json)."""
import json
import os
import sys

import pandas as pd

T = sys.argv[1]  # tables directory
exp = json.load(open(os.path.join(os.path.dirname(__file__), 'expected', 'key_numbers.json')))
qc = pd.read_csv(os.path.join(T, 'Table1_qc_summary.tsv'), sep='\t')
de = pd.read_csv(os.path.join(T, 'Table2_pseudobulk_de_qc.tsv'), sep='\t')
rep = pd.read_csv(os.path.join(T, 'Table1_reproducibility.tsv'), sep='\t')
per = pd.read_csv(os.path.join(T, 'Table4_periodicity.tsv'), sep='\t')
sig = de[de.padj < 0.05]
obs = {
    'total_cells': int(qc.n_cells.sum()),
    'qc_pass_cells': int(qc.n_pass.sum()),
    'de_targets_fdr05': int(sig.feature.nunique()),
    'de_rna_targets': int(sig[sig.modality == 'RNA'].feature.nunique()),
    'de_protein_targets': int(sig[sig.modality == 'protein'].feature.nunique()),
    'replicate_r2_untreated_rna_min': round(float(rep[(rep.time_min == 0) & (rep.modality == 'RNA')].r2.min()), 3),
    'replicate_r2_untreated_protein_min': round(float(rep[(rep.time_min == 0) & (rep.modality == 'protein')].r2.min()), 3),
    'periodic_targets': int(per.dropna(subset=['cluster']).feature.nunique()),
}
M = os.path.join(os.environ.get('DATA', os.path.join(os.path.dirname(T), 'data')), 'models')
raw = lambda n: json.load(open(os.path.join(M, n, 'summary.json')))['test_acc']
acc = lambda n: round(raw(n), 3)
obs.update({
    'cnn_legacy_16class_acc': acc('legacy_16class'),
    'cnn_qc_16class_acc': acc('qc_16class'),
    'cnn_qc_4class_acc': acc('qc_4class'),
    'cnn_loro_4class_mean_acc': round((raw('loro_4class_train0418') + raw('loro_4class_train0421')) / 2, 3),
})
q = pd.read_csv(os.path.join(T, 'Table6_apso_qc_4class_quality.tsv'), sep='\t')
obs['apso_qc4_min_split_half_r'] = round(float(q.split_half_r.min()), 2)
h = pd.read_csv(os.path.join(T, 'Table1_hpa_validation.tsv'), sep='\t')
obs['hpa_true_line_ranks'] = h.set_index('cell_line').rank_of_true_line.to_dict()
obs['hpa_relative_r'] = round(float(h.pooled_relative_r.iloc[0]), 2)
mc = pd.read_csv(os.path.join(T, 'Table3_mixed_wells_composition_allcells.tsv'), sep='\t')
obs['mix3_A549_fraction_range'] = [round(float(v), 2) for v in sorted(mc[mc.mix == 'Mix-3'].est_A549)]
sd = pd.read_csv(os.path.join(T, 'Table2_single_target_distributions.tsv'), sep='\t')
rs = sd[(sd.time_min > 0) & (sd.mean_fold_vs_0 > 1.4)]
obs['single_cell_fano_fold_median'] = round(float(rs.fano_fold_vs_0.median()), 2)
obs['single_cell_fano_expected_uniform_median'] = round(float(rs.fano_fold_expected_uniform.median()), 2)
obs['single_cell_fano_expected_50pct_median'] = round(float(rs.fano_fold_expected_50pct_responders.median()), 2)
obs['single_cell_fano_expected_20pct_median'] = round(float(rs.fano_fold_expected_20pct_responders.median()), 2)
# follow-up analyses: pJNK relative to total JNK (Fig. 3D), neighbor-transfer bound (Supp Fig. 4C), phase
# independence (Supplemental Table 4), local crowding (Supp Fig. 5)
pj = pd.read_csv(os.path.join(T, 'Table2_multistress_pjnk_ratio.tsv'), sep='\t')
ax_sum = pd.read_csv(os.path.join(T, 'Table2_multistress_de_shared_axis_summary.tsv'), sep='\t').iloc[0]
obs['stressor_responsive_targets'] = int(ax_sum.n_responsive_targets)
obs['stressor_pairwise_r_min'] = round(float(ax_sum.pairwise_r_min), 2)
obs['stressor_pairwise_r_median'] = round(float(ax_sum.pairwise_r_median), 2)
obs['pjnk_ratio_wells_positive'] = [int((pj.pJNK_minus_total_log2FC > 0).sum()), int(len(pj))]
obs['pjnk_ratio_mean_log2'] = round(float(pj.pJNK_minus_total_log2FC.mean()), 3)
nb = pd.read_csv(os.path.join(T, 'Table3_neighbor_transfer_bound.tsv'), sep='\t').set_index('mix')
obs['neighbor_transfer_upper_frac_per_neighbor'] = {m: round(float(nb.loc[m, 'transfer_frac_per_nb_hi']), 3) for m in nb.index}
obs['neighbor_transfer_upper_frac_per_neighbor_perm'] = {
    m: round(float((nb.loc[m, 'beta_int'] + 1.96 * nb.loc[m, 'perm_sd']) / nb.loc[m, 'A549_minus_MCF7_response']), 3) for m in nb.index}
pv = pd.read_csv(os.path.join(T, 'Table4_phase_variance.tsv'), sep='\t').set_index('contrast')
obs['phase_variance_share_line'] = {c: round(float(pv.loc[c, 'pooled_share_line']), 2) for c in ['5_vs_0', '15_vs_0', '30_vs_0', '30_vs_0_IEG_score']}
obs['phase_variance_share_segment'] = {c: round(float(pv.loc[c, 'pooled_share_segment']), 2) for c in ['5_vs_0', '15_vs_0', '30_vs_0', '30_vs_0_IEG_score']}
pt = pd.read_csv(os.path.join(T, 'Table4_phase_paired_tests.tsv'), sep='\t')
hits = pt[pt.padj < 0.05].sort_values(['contrast', 'feature'])
obs['phase_paired_hits'] = [f'{r.cell_line} {r.feature} {r.contrast} {r.diff:.2f}' for r in hits.itertuples()]
dq = pd.read_csv(os.path.join(T, 'Table3_density_quintiles.tsv'), sep='\t')
h = dq[dq.cell_line == 'HCT116']
obs['density_HCT116_sparse_crowded_log2FC'] = {f'{r.run_id}_{r.time_min}_{r.score}': [round(float(r.Q1), 2), round(float(r.Q5), 2)]
                                               for r in h.itertuples()}
# panel detection and normalization assumption (Methods), compartment benchmarks (Fig. 7 text), reference genes
# (Figs. 5 and 6 text), held-out-run time classification (Fig. 8 text)
fd = pd.read_csv(os.path.join(T, 'Table1_feature_detection.tsv'), sep='\t')
obs['features_with_zero_well'] = int((fd.n_wells_zero > 0).sum())
obs['min_whole_cell_rna_well_counts'] = int(fd[(fd.modality == 'RNA') & (fd.compartment == 'whole cell')].min_well_counts.min())
fs = pd.read_csv(os.path.join(T, 'Table2_fraction_significant.tsv'), sep='\t')
obs['max_fraction_significant'] = {f'{m} {mod}': round(float(g.fraction_significant.max()), 2)
                                   for (m, mod), g in fs.groupby(['model', 'modality'])}
se = pd.read_csv(os.path.join(T, 'Table5_compartment_stain_enrichment.tsv'), sep='\t')
cyto = se[se.stain.isin(['Endoplasmic-Reticulum', 'Golgi-Apparatus', 'Mitochondria'])].median_enrichment
dna = se[se.stain == 'Nucleus'].median_enrichment
obs['stain_enrichment_dna_range'] = [round(float(dna.min()), 1), round(float(dna.max()), 1)]
obs['stain_enrichment_organelle_range'] = [round(float(cyto.min()), 1), round(float(cyto.max()), 1)]
cr = pd.read_csv(os.path.join(T, 'Table5_compartment_reproducibility.tsv'), sep='\t')
rng_ = lambda m: [round(float(cr[cr.measure == m].pearson_r.min()), 2), round(float(cr[cr.measure == m].pearson_r.max()), 2)]
obs['nuclear_fraction_replicate_r_untreated'] = rng_('nuclear fraction, untreated')
obs['nuclear_fraction_replicate_r_15min'] = rng_('change in nuclear fraction, 15 vs 0 min')
obs['whole_cell_replicate_r_15min'] = rng_('change in whole-cell log2 CPM, 15 vs 0 min')
rv = pd.read_csv(os.path.join(T, 'Table5_compartment_responsive_vs_matched.tsv'), sep='\t')
obs['responsive_vs_matched_max_p_15min'] = round(float(rv[rv.contrast == '15_vs_0'].permutation_p_one_sided.max()), 3)
dn = pd.read_csv(os.path.join(T, 'Table5_compartment_decreased_nuclear_larger.tsv'), sep='\t').iloc[0]
obs['a549_decreased_nuclear_larger'] = [int(dn.n_nuclear_decrease_larger), int(dn.n_decreased)]
rs_ = pd.read_csv(os.path.join(T, 'Table4_reference_genes_summary.tsv'), sep='\t').set_index('item').value
obs['reference_periodic_overlap'] = [int(rs_['periodic transcripts that are reference genes']),
                                     int(rs_['periodic transcripts that are not reference genes'])]
obs['reference_responsive_15min'] = int(rs_['reference genes responsive at 15 min in at least one line'])
r15 = [float(rs_[f'reference genes, r(G1, G2/M log2 FC), {c}, 15_vs_0']) for c in ['A549', 'HCT116', 'HepG2', 'MCF7']]
obs['reference_r_g1_g2m_15min'] = [round(min(r15), 2), round(max(r15), 2)]
ht = pd.read_csv(os.path.join(T, 'Table6_classifier_apso_heldout_time_by_direction.tsv'), sep='\t').drop_duplicates('model')
obs['heldout_line_accuracy'] = [round(float(ht.line_accuracy.min()), 2), round(float(ht.line_accuracy.max()), 2)]
obs['heldout_time_accuracy'] = [round(float(ht.time_accuracy.min()), 2), round(float(ht.time_accuracy.max()), 2)]
fail = 0
for k, v in exp.items():
    ok = obs.get(k) == v
    fail += not ok
    print(f"{'PASS' if ok else 'FAIL'} {k}: expected {v}, observed {obs.get(k)}")
sys.exit(1 if fail else 0)
