"""Shared figure style for all manuscript panels.

Cell-line palette validated for color-vision deficiency (all pairs; CVD dE >= 8, normal-vision dE >= 15)
with the dataviz palette validator. Every plot that uses it also carries a legend or direct labels.
"""
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

CELL_LINES = ['A549', 'HCT116', 'HepG2', 'MCF7']
CELL_COLORS = {'A549': '#2a78d6', 'HCT116': '#eda100', 'HepG2': '#008300', 'MCF7': '#b8327f'}
TIMES = [0, 5, 15, 30]
# single-hue sequential ramp (light -> dark) for exposure time
TIME_COLORS = {0: '#c9c8c3', 5: '#9a9993', 15: '#5f5e5a', 30: '#262624'}
# diverging: cool pole - neutral gray midpoint - warm pole
DIVERGING = LinearSegmentedColormap.from_list('aviti_div', ['#1c5cab', '#2a78d6', '#e9e8e4', '#e34948', '#a8201f'])
INK = '#0b0b0b'
INK_2 = '#52514e'
GRID = '#e3e2de'


def apply():
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
        'legend.fontsize': 6, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'axes.edgecolor': INK_2, 'axes.labelcolor': INK, 'xtick.color': INK_2, 'ytick.color': INK_2, 'text.color': INK,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    })


def save(fig, path_noext):
    for ext in ('pdf', 'png'):
        fig.savefig(f'{path_noext}.{ext}')


def new_panel(width_in, height_in):
    """One panel = one figure with a single axes, sized in inches for assembly into a 7.2-inch-wide figure."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(width_in, height_in))
    return fig, ax


def new_panel_grid(width_in, height_in, nrows, ncols, **kw):
    """One panel made of small multiples (several axes saved together)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(nrows, ncols, figsize=(width_in, height_in), squeeze=False, **kw)
    return fig, axes


def save_panel(fig, folder, name):
    """Save a panel as SVG only (text kept as text), then close it."""
    import os
    import matplotlib.pyplot as plt
    os.makedirs(folder, exist_ok=True)
    # fixed hash salt and no date stamp, so that re-running a step reproduces the SVG byte for byte
    with plt.rc_context({'svg.hashsalt': 'aviti24'}):
        fig.savefig(os.path.join(folder, f'{name}.svg'), bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)


_SPECIAL = {'phosT183-JNK1_phosT183-JNK2_phosT221-JNK3': 'pJNK1/2/3', 'phosS100-JunD_phosS73-cJun': 'pJunD/c-Jun',
            'phosT202-ERK1_phosY204-ERK2': 'pERK1/2', 'JNK1_JNK2_JNK3': 'JNK1/2/3', 'ERK1_ERK2': 'ERK1/2'}


def short_name(target):
    """Compact display name for a target (drops barcode batch; phospho epitopes as 'pAKT1 S473')."""
    import re
    t = target.rsplit('.', 1)[0] if re.search(r'\.(B|CP)\d+$', target) else target
    if t.startswith('GAPDH'):
        batch = target.rsplit('.', 1)[1]
        nuc = ' (nuc)' if '_Nuclear' in t else ''
        # GAPDH.B02-B07 is the summed target (bin/targets.py); single probe sets keep their batch to tell them apart
        return f'GAPDH{nuc}' if '-' in batch else f'GAPDH{nuc} {batch}'
    t = t.replace('_Nuclear', ' (nuc)')
    if t in _SPECIAL:
        return _SPECIAL[t]
    m = re.match(r'^phos([STY]\d+)-(.+)$', t)
    if m:
        return f'p{m.group(2)} {m.group(1)}'
    return t
