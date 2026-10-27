"""Target-level view of the panel features.

The panel measures GAPDH with one control probe set in each of the six RNA imaging batches (GAPDH_1.B02 to
GAPDH_1.B07). For analyses that test or count targets (differential abundance, stressor comparison, cell-cycle
segments, nuclear fraction, replicate concordance), GAPDH is one target: the summed counts of its six probe sets,
named GAPDH.B02-B07 (whole cell) and GAPDH_Nuclear.B02-B07 (nucleus). Every other feature is unchanged. The
classifiers keep the six probe sets as separate features (00_data/features_796.txt).
"""

GAPDH_PROBES = [f'GAPDH_1.B0{b}' for b in range(2, 8)]
GAPDH = 'GAPDH.B02-B07'


def nuclear(f):
    """Nuclear-compartment name of a whole-cell feature (TARGET.BATCH -> TARGET_Nuclear.BATCH)."""
    t, b = f.rsplit('.', 1)
    return f'{t}_Nuclear.{b}'


_GROUPS = [(GAPDH, GAPDH_PROBES), (nuclear(GAPDH), [nuclear(p) for p in GAPDH_PROBES])]


def target_level(feats):
    """Replace the six GAPDH probe sets (per compartment) by the single GAPDH target, keeping the order."""
    probe_to_target = {p: t for t, probes in _GROUPS for p in probes}
    out = []
    for f in feats:
        f = probe_to_target.get(f, f)
        if f not in out:
            out.append(f)
    return out


def probe_level(feats):
    """Columns to read from per-cell tables for a target-level feature list."""
    expand = dict(_GROUPS)
    return [p for f in feats for p in expand.get(f, [f])]


def collapse(df):
    """Add the summed GAPDH targets to a per-cell or per-well table and drop the probe-set columns."""
    for target, probes in _GROUPS:
        cols = [c for c in probes if c in df.columns]
        if cols:
            df = df.drop(columns=cols).assign(**{target: df[cols].sum(axis=1)})
    return df


def early_decrease(de_path, min_lines=3, contrast='15_vs_0', alpha=0.05):
    """Early-decrease transcripts: decreased (FDR < alpha) at 15 min in at least `min_lines` cell lines of the H2O2
    time course (Table2_pseudobulk_de_qc.tsv)."""
    import pandas as pd
    de = pd.read_csv(de_path, sep='\t')
    d = de[(de.modality == 'RNA') & (de.contrast == contrast) & (de.padj < alpha) & (de.log2FoldChange < 0)]
    n = d.groupby('feature').cell_line.nunique()
    return sorted(n[n >= min_lines].index)
