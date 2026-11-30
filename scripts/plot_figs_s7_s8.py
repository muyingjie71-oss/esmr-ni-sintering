"""Figs. S7 and S8 of the Supplementary material.

    python scripts/plot_figs_s7_s8.py s7 s8 path/to/figure_data.xlsx

Needs matplotlib and openpyxl. Fig. S8 takes the uniform and optimized runs of Fig. 4 from the figure-data spreadsheet
of the Supplementary material, whose path is the last argument; the other curves come from runs/supplementary.
The figures are written to runs/supplementary/figs.

S7: wall temperature along the tube at 3.52 kW under uniform heating, the optimized profile and equal power
    over Z1-Z7, for the fresh bed (a) and the aged bed of Fig. 1 (b).
S8: constant production with tails of 0.3 m (optimized profile, Fig. 4), 0.2 m (five sections, Fig. 5c) and
    0.1 m (fresh-bed optimum, Fig. S3a), with uniform heating for reference: outlet approach to equilibrium (a),
    electric power (b) and hottest wall point (c) against time on stream.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import openpyxl

ROOT = Path(__file__).resolve().parents[1]            # repository root
OUT = ROOT / 'runs' / 'supplementary'
FIG = OUT / 'figs'
WORKBOOK = next((Path(a) for a in sys.argv[1:] if a.endswith('.xlsx')), None)

RED, BLUE, GREY, GREEN, ORANGE = '#E51218', '#0012FD', '#8C8C8C', '#008518', '#E08600'
PT = 1 / 72
W = 518.74            # 183 mm
plt.rcParams.update({
    'font.family': 'Liberation Sans', 'font.size': 6,
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'axes.linewidth': 0.6, 'axes.labelsize': 6.5,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.5,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5,
    'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'xtick.direction': 'out', 'ytick.direction': 'out',
    'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8,
    'legend.fontsize': 5.5, 'legend.frameon': False, 'legend.handlelength': 2.2,
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans',
    'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold',
    'axes.spines.top': False, 'axes.spines.right': False,
})


def save(fig, name):
    base = FIG / name
    fig.savefig(str(base) + '.pdf'); fig.savefig(str(base) + '.svg'); fig.savefig(str(base) + '.png', dpi=300)
    svg = Path(str(base) + '.svg').read_text().replace("'Liberation Sans'", 'Arial').replace('Liberation Sans', 'Arial')
    Path(str(base) + '.svg').write_text(svg)
    print('saved', base)


def zone_axis(ax):
    sec = ax.secondary_xaxis('top')
    sec.set_xticks(np.arange(10) * .1 + .05); sec.set_xticklabels([f'Z{i}' for i in range(1, 11)], fontsize=5.5)
    sec.tick_params(length=0, pad=1.5); sec.spines['top'].set_visible(False)


def fig_s7():
    f = json.loads((OUT / 'fixed_fields.json').read_text())
    H = 166.
    fig = plt.figure(figsize=(W * PT, H * PT))
    axes = [fig.add_axes([48 / W, 1 - 146 / H, 196 / W, 112 / H]), fig.add_axes([310 / W, 1 - 146 / H, 196 / W, 112 / H])]
    styles = [('U', RED, '-'), ('S', BLUE, '-'), ('E', ORANGE, (0, (4, 2)))]
    titles = ('Fresh bed: equal power before the tail heats the wall most', 'Aged bed after 871 h: the same order')
    for ax, bed, letter, title in zip(axes, ('fresh', 'aged'), 'ab', titles):
        for key, col, ls in styles:
            prof = f[key][bed]['profiles']; w = np.asarray(prof['wall_C']); nx = len(w)
            z = (np.arange(nx) + .5) / nx
            ax.plot(z, w, color=col, lw=1.1, ls=ls)
            i = int(np.argmax(w)); ax.plot(z[i], w[i], marker='o', ms=3.2, color=col, mec=col)
        ax.set_xlim(0, 1); ax.set_ylim(540, 760)
        ax.set_xlabel('Axial position (m)', labelpad=2); ax.set_ylabel('Wall temperature (\u00b0C)', labelpad=2)
        zone_axis(ax)
        x0 = ax.get_position().x0 * W
        fig.text((x0 - 38) / W, 1 - 6 / H, letter, fontsize=8, fontweight='bold', va='top')
        fig.text((x0 - 26) / W, 1 - 7.5 / H, title, fontsize=6.5, va='top')
    a = axes[0]
    a.text(0.03, 703, 'Optimized heating', color=BLUE, ha='left', va='bottom', fontsize=6)
    a.text(0.40, 737, 'Equal power in Z1\u2013Z7', color=ORANGE, ha='left', va='bottom', fontsize=6)
    a.text(0.30, 566, 'Uniform heating', color=RED, ha='left', va='top', fontsize=6)
    save(fig, 'FigS7')


def fig4_data():
    if WORKBOOK is None:
        raise SystemExit('Fig. S8 needs the path of the figure-data spreadsheet as the last argument')
    wb = openpyxl.load_workbook(WORKBOOK, data_only=True)
    rows = [r for r in wb['Fig. 4b-d'].iter_rows(values_only=True) if isinstance(r[0], (int, float))]
    U = np.array([(r[0], r[1], r[2], r[3]) for r in rows if r[1] is not None], float)
    S = np.array([(r[0], r[5], r[6], r[7]) for r in rows], float)
    return U, S


def cp_series(name):
    r = json.loads((OUT / f'{name}.json').read_text())
    n = [x for x in r['nodes'] if x['status'] == 'OK']
    return np.array([(x['t_h'], x['P_W'] / 1000, x['approach_K'], x['wall_max_C']) for x in n], float)


def fig_s8():
    """Three tails at constant production: computed (filled) and tail-rule (open) outlet approach, power, wall."""
    U, S = fig4_data()
    tr = json.loads((OUT / 'tail_rule_check.json').read_text())
    series = [('S', S, None, '0.3 m tail (optimized heating)', BLUE, 's'),
              ('tail_0.2m', cp_series('tail_0.2m'), tr['tail_0.2m'], '0.2 m tail (five sections)', GREY, 'D'),
              ('tail_0.1m', cp_series('tail_0.1m'), tr['tail_0.1m'], '0.1 m tail (fresh-bed search)', GREEN, '^')]
    H = 170.
    fig = plt.figure(figsize=(W * PT, H * PT))
    xs = [(40, 175), (213, 348), (384, 519)]
    axes = [fig.add_axes([a / W, 1 - 146 / H, (b - a - 8) / W, 116 / H]) for a, b in xs]
    ylab = ['Outlet approach to equilibrium (K)', 'Electric power (kW)', 'Hottest tube-wall point (\u00b0C)']
    titles = ['A shorter tail leaves the outlet\nfurther from equilibrium', 'Power rises faster\nwith a shorter tail',
              'The wall also heats up faster\nwith a shorter tail']
    for k, ax in enumerate(axes):
        for name, d, pred, lab, col, mk in series:
            m = d[:, 0] > 0
            col_idx = (2, 1, 3)[k]
            ax.plot(d[m, 0], d[m, col_idx], color=col, lw=0.9, marker=mk, ms=2.6, mfc=col, mec=col)
            if k == 0 and pred is not None:
                tp = np.array([(r['t_h'], r['pred_K']) for r in pred if r['t_h'] > 0])
                ax.plot(tp[:, 0], tp[:, 1], ls='none', marker='o', ms=3.4, mfc='none', mec=col, mew=0.6)
        ax.set_xscale('log'); ax.set_xlim(0.6, 3e4)
        ax.set_xticks([1, 10, 100, 1000, 10000]); ax.set_xticklabels(['1', '10', '100', '1000', '10000'])
        ax.set_xlabel('Time on stream (h)', labelpad=2); ax.set_ylabel(ylab[k], labelpad=2)
        fig.text((xs[k][0] - 32) / W, 1 - 6 / H, 'abc'[k], fontsize=8, fontweight='bold', va='top')
        fig.text((xs[k][0] - 22) / W, 1 - 7 / H, titles[k], fontsize=6.5, va='top', linespacing=1.15)
    a0 = axes[0]
    a0.set_ylim(-1.6, 15)
    a0.text(1.0, 9.0, '0.1 m tail (fresh-bed search)', color=GREEN, fontsize=6, ha='left', va='bottom')
    a0.text(1.0, 1.6, '0.2 m tail (five sections)', color=GREY, fontsize=6, ha='left', va='bottom')
    a0.text(25, -0.75, '0.3 m tail (optimized heating)', color=BLUE, fontsize=6, ha='left', va='top')
    a0.text(1.0, 12.6, 'Open circles: tail rule', color='black', fontsize=6, ha='left', va='bottom')
    save(fig, 'FigS8')
    return axes


if __name__ == '__main__':
    FIG.mkdir(parents=True, exist_ok=True)
    if 's7' in sys.argv and (OUT / 'fixed_fields.json').exists():
        fig_s7()
    if 's8' in sys.argv:
        fig_s8()
