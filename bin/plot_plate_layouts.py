#!/usr/bin/env python
"""Figure 1B: well layouts of the five AVITI24 runs, drawn from the curated per-well metadata.

Each run is a 2 x 6 flow-cell layout (rows 1-2, columns A-F), and the five layouts are stacked in one column: the three
H2O2 time-course runs, then the two stressor runs. Wells of the H2O2 time-course runs are colored by cell line, with
lighter shades for later exposure times; wells of the stressor runs (A549 only) are labeled by stressor and shaded by
exposure time; co-culture wells (Mix-2, Mix-3) have their own colors. The style (well size, fonts, cell icons, colors)
follows the original hand-drawn panel.
"""
import argparse
import os
from xml.sax.saxutils import escape

import pandas as pd

BOX, PX, PY = 30.84, 34.68, 35.37            # well size and pitch (pt), as in the original panel
SHADES = {                                   # fill by cell line and exposure time (0, 5, 15, 30 min)
    'A549': {0: '#5bb8e2', 5: '#91d0eb', 15: '#c9e7f5', 30: '#eaf6ff'},
    'HCT116': {0: '#f1b290', 5: '#f5ccb6', 15: '#fae6db', 30: '#fff3ea'},
    'HepG2': {0: '#5ddb6c', 5: '#92e79e', 15: '#c9f3ce', 30: '#f2ffeb'},
    'MCF7': {0: '#db76d0', 5: '#e7a5df', 15: '#f2d3ef', 30: '#ffefff'},
    'Mix-2': {0: '#eecd3e', 30: '#fcf9f0'},
    'Mix-3': {0: '#7f7f7f', 30: '#f3f3f3'},
}
ICON = ('M{x},{y}c-.61,1.92-2.3,3.22-4.26,3.34-2.07.08-4.6-4.06-5.25-6.1.15.54,1.15,5.1.27,7.05-1.19,2.61-3.76,3.34-4.14,'
        '3.45,2.49-.54,4.91.77,5.67,2.88.58,1.61-3.8,4.87-5.1,6.21.38-.31,6.52-3.45,9.51-2.95,1.65.27,2.8,1.11,3.3,1.57'
        '-.15-.54-.58-2.34.35-4.29,1.19-2.61,5.87-4.06,6.25-4.18-.35-.08-4.72.19-6.06-1.96-1.46-2.34-.65-4.72-.54-5.06h0v.04Z')
ICON_LIGHT = {'A549': '#c9e7f5', 'HCT116': '#fae6db', 'HepG2': '#c9f3ce', 'MCF7': '#f2d3ef'}
STRESSOR = {'none': 'Mock', 'H2O2': 'H₂O₂', 'TNFa': 'TNF-α', 'CdCl2': 'CdCl₂', 'DTT': 'DTT', 'LPS': 'LPS'}
RUNS = [  # (run, block title), top to bottom
    ('R0927', 'H₂O₂ 0 and 30 min; co-culture; panel release 1'),
    ('R0418', 'H₂O₂ 0, 5 and 15 min'),
    ('R0421', 'H₂O₂ 0, 5 and 15 min; replicate of R0418'),
    ('R0716A', 'A549, five stressors, 5 and 15 min'),
    ('R0819A', 'A549, five stressors; replicate of R0716A'),
]
FONT = "font-family:Arial,'Liberation Sans',Helvetica,sans-serif"


def text(x, y, txt, size, bold=False, anchor='start'):
    weight = 'font-weight:700;' if bold else ''
    return (f'<text style="{FONT};{weight}font-size:{size}px;text-anchor:{anchor}" x="{x:.2f}" y="{y:.2f}">'
            f'{escape(txt)}</text>')


def well_label(r):
    if r.use == 'multistress':
        if r.treatment == 'none':
            return ['Mock']
        return [STRESSOR[r.treatment], f'{int(r.time_min)} min']
    return [r.cell_line, f'{int(r.time_min)} min']


def well_fill(r):
    line = r.cell_line
    return SHADES[line].get(int(r.time_min), SHADES[line][0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--metadata', required=True, help='00_data/metadata_curated.tsv')
    ap.add_argument('--panel_dir', required=True)
    args = ap.parse_args()
    md = pd.read_csv(args.metadata, sep='\t')
    md['time_min'] = md.time_min.fillna(0)

    left, top, block_h = 16.0, 48.0, 100.0
    el = []
    # header: one icon per cell line, colored as the untreated wells
    for k, line in enumerate(['A549', 'HCT116', 'HepG2', 'MCF7']):
        cx = left + 26 + k * 52
        el.append(f'<path d="{ICON.format(x=cx + 3.6, y=6.0)}" fill="{ICON_LIGHT[line]}" stroke="{SHADES[line][0]}" '
                  f'stroke-miterlimit="10"/>')
        el.append(f'<ellipse cx="{cx:.2f}" cy="15.8" rx="3.07" ry="1.84" fill="{SHADES[line][0]}" '
                  f'transform="rotate(-15 {cx:.2f} 15.8)"/>')
        el.append(text(cx, 32.0, line, 7.43, anchor='middle'))

    for b, (run, title) in enumerate(RUNS):
        x0, y0 = left, top + b * block_h
        el.append(text(x0 - 10, y0, run, 7, bold=True))
        el.append(text(x0 + 22, y0, title, 6.5))
        for j, letter in enumerate('ABCDEF'):
            el.append(text(x0 + j * PX + BOX / 2, y0 + 11, letter, 6.5, anchor='middle'))
        for i in (1, 2):
            el.append(text(x0 - 6, y0 + 15 + (i - 1) * PY + BOX / 2 + 2.5, str(i), 6.5, anchor='middle'))
        for w in md[md.run_id == run].itertuples():
            j, i = 'ABCDEF'.index(w.well[0]), int(w.well[1]) - 1
            bx, by = x0 + j * PX, y0 + 15 + i * PY
            el.append(f'<rect x="{bx:.2f}" y="{by:.2f}" width="{BOX}" height="{BOX}" fill="{well_fill(w)}" '
                      f'stroke="#000" stroke-miterlimit="10"/>')
            lab = well_label(w)
            yy = [by + BOX / 2 + 2] if len(lab) == 1 else [by + BOX / 2 - 1.4, by + BOX / 2 + 5.8]
            for t, ty in zip(lab, yy):
                el.append(text(bx + BOX / 2, ty, t, 6, bold=True, anchor='middle'))

    width = left + 5 * PX + BOX + 4
    height = top + (len(RUNS) - 1) * block_h + 15 + PY + BOX + 4
    svg = (f'<?xml version="1.0" encoding="UTF-8"?>\n'
           f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" viewBox="0 0 {width:.2f} {height:.2f}" '
           f'width="{width:.2f}pt" height="{height:.2f}pt">\n'
           f'<rect width="100%" height="100%" fill="#fff"/>\n' + '\n'.join(el) + '\n</svg>\n')
    os.makedirs(args.panel_dir, exist_ok=True)
    out = os.path.join(args.panel_dir, 'Fig1_B_plate_layouts.svg')
    open(out, 'w').write(svg)
    print('wrote', out)


if __name__ == '__main__':
    main()
