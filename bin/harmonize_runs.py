#!/usr/bin/env python
"""Harmonize AVITI24 RawCellStats parquet files to Teton panel v2 names and attach curated well metadata.

Writes one parquet per run containing cell metadata, per-cell target counts (whole-cell and nuclear),
cell-paint intensities and morphology features, all under v2 feature names.
"""
import argparse
import os
import re

import pandas as pd
import pyarrow.parquet as pq

META_COLS = ['Cell', 'Well', 'WellLabel', 'Tile', 'X', 'Y', 'Area', 'NuclearArea', 'Xum', 'Yum', 'AreaUm', 'NuclearAreaUm']


def load_panel_map(path):
    pm = pd.read_csv(path, sep='\t', comment='#', header=None, names=['type', 'v1', 'v2', 'note'])
    batch = dict(pm.loc[pm.type == 'batch', ['v1', 'v2']].values)
    rename = dict(pm.loc[pm.type.isin(['protein', 'stain']), ['v1', 'v2']].values)
    return batch, rename


def v1_to_v2(col, batch, rename):
    """Map a v1 column name to v2; returns None for features absent from v2."""
    # target counts and cell-paint totals: <name>[_Nuclear].<batch>
    m = re.match(r'^(.+?)(_Nuclear)?\.((?:P|B|CP)\d+)$', col)
    if m:
        name, nuc, b = m.group(1), m.group(2) or '', m.group(3)
        new = rename.get(name, name)
        if pd.isna(new):
            return None
        return f"{new}{nuc}.{batch.get(b, b)}"
    # CellProfiler-style cell-paint features: Intensity_X_<stain>.CP01[_suffix]
    m = re.match(r'^(\w+?)_(WGA|EBRedDot|Phalloidin|Calreticulin|GM130|16s)\.(CP\d+)(.*)$', col)
    if m:
        return f"{m.group(1)}_{rename[m.group(2)]}.{m.group(3)}{m.group(4)}"
    return col


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw_dir', required=True)
    ap.add_argument('--metadata', required=True)
    ap.add_argument('--panel_map', required=True)
    ap.add_argument('--out_dir', required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta = pd.read_csv(args.metadata, sep='\t', dtype={'time_min': int})
    batch, rename = load_panel_map(args.panel_map)

    for (run_id, fname), wells in meta.groupby(['run_id', 'parquet'], sort=False):
        path = os.path.join(args.raw_dir, fname)
        cols = pq.ParquetFile(path).schema_arrow.names
        is_v1 = any(c.endswith('.P01') for c in cols)
        mapping = {c: (c if c in META_COLS else (v1_to_v2(c, batch, rename) if is_v1 else c)) for c in cols}
        keep = [c for c, n in mapping.items() if n is not None]
        df = pd.read_parquet(path, columns=keep).rename(columns=mapping)

        w = wells[['well', 'run_id', 'experiment', 'cell_line', 'treatment', 'time_min', 'mix_composition', 'use']]
        df = df.merge(w.rename(columns={'well': 'Well'}), on='Well', how='left', validate='many_to_one')
        if df['cell_line'].isna().any():
            raise ValueError(f"{run_id}: wells missing from metadata: {sorted(df.loc[df.cell_line.isna(), 'Well'].unique())}")
        df['panel_version'] = 'v1' if is_v1 else 'v2'

        out = os.path.join(args.out_dir, f"{run_id}.parquet")
        df.to_parquet(out, index=False)
        print(f"{run_id}\t{fname}\tpanel={'v1' if is_v1 else 'v2'}\tcells={len(df)}\tcolumns={df.shape[1]}\t-> {out}")


if __name__ == '__main__':
    main()
