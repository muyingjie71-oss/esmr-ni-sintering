"""Table S3: the main comparisons at industrial pressure and outlet temperature, under uniform and optimized heating.

    python scripts/run_table_s3.py march B A D        power of conditions B, A (from B) and D (from A)
    python scripts/run_table_s3.py march C            power of condition C
    python scripts/run_table_s3.py frozen base B A D C   fresh, aged and evenly aged beds under both heatings
    python scripts/run_table_s3.py report             TABLE_S3.json and TABLE_S3.csv, compared with the published table

The conditions and the power search are those of scripts/run_industrial.py:
  base  6 bar, 1 m tube, baseline feed, 3.52 kW (the baseline of the paper)
  B     21 bar, 1 m tube, baseline feed, outlet of the fresh bed under uniform heating at 800 C
  A     21 bar, 1 m tube, outlet 900 C
  D     21 bar, 3 m tube, three times the baseline feed, outlet 900 C
  C     6 bar, 1 m tube, outlet 900 C
At the power of each condition, the fresh bed, the aged bed (Ni field of the baseline after 871 h of uniform heating
at fixed power) and the evenly aged bed (the same bed-averaged Ni area in every cell) are solved under uniform heating
and under the optimized profile of Fig. 3a scaled to that power. Only steady states are solved, so the sintering law
is not used above 682 C. For the aged bed under optimized heating the approach to equilibrium in the unheated tail
(the last 30 % of the tube) is fitted with an exponential (esmr.outlet.tail_fit), which gives the decay length.

The uniform fixed-power history to 871 h is taken from runs/supplementary/uniform_history when present
(run_supplementary.py history) and is otherwise solved in runs/table_s3/states/history_U. Every accepted state is written
under runs/table_s3, and a repeated call reuses the saved states.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # repository root
for p in (ROOT, ROOT / 'scripts'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np

import esmr
from esmr import histories as H
from esmr.model import is_complete, load_state
from esmr.outlet import tail_fit

import run_industrial as RI

OUT = ROOT / 'runs' / 'table_s3'
S = OUT / 'states'
U, QS, P0 = RI.U, RI.QS, RI.P0
ORDER = ('base', 'B', 'A', 'D', 'C')
SETTINGS = dict(base=dict(Pin=6., L=1., f=1.), B=dict(Pin=21., L=1., f=1.), A=dict(Pin=21., L=1., f=1.),
                D=dict(Pin=21., L=3., f=3.), C=dict(Pin=6., L=1., f=1.))

# Table S3 as published (columns base, B, A, D, C)
PUBLISHED = {
    'P_kW': (3.52, 5.61, 7.54, 22.91, 8.17),
    'U_outlet_fresh_C': (645, 800, 899, 900, 900),
    'U_X_fresh': (49.39, 65.66, 84.29, 85.83, 94.09), 'U_X_even': (48.57, 64.89, 83.11, 84.56, 92.36),
    'U_X_aged': (48.01, 64.30, 82.23, 83.64, 91.31), 'U_loss_aged_pp': (1.39, 1.36, 2.06, 2.18, 2.78),
    'U_ratio_aged_to_even': (1.67, 1.77, 1.74, 1.73, 1.60),
    'U_approach_fresh_K': (23.5, 22.7, 40.5, 45.2, 95.7), 'U_approach_aged_K': (40.6, 41.9, 72.8, 80.0, 147.2),
    'U_cat_max_aged_C': (664, 821, 930, 928, 940), 'U_wall_max_aged_C': (715, 890, 1013, 983, 1028),
    'S_X_fresh': (51.16, 67.15, 86.66, 88.49, 97.67), 'S_X_even': (51.07, 67.14, 86.63, 88.44, 97.30),
    'S_X_aged': (51.03, 67.14, 86.62, 88.40, 97.14), 'S_loss_aged_pp': (0.13, 0.01, 0.04, 0.09, 0.53),
    'S_approach_fresh_K': (-0.2, -0.3, -0.5, 0.5, 4.0), 'S_approach_aged_K': (0.4, -0.5, -0.1, 1.8, 20.1),
    'S_tail_decay_length_aged_m': (0.08, 0.06, 0.07, 0.22, 0.17),
    'S_cat_max_aged_C': (654, 809, 913, 915, 921), 'S_wall_max_aged_C': (706, 873, 984, 959, 986),
}


def aged_fields():
    """Fresh bed at the baseline, aged Ni field after 871 h of uniform heating and the evenly aged field.

    The history is the same as runs/supplementary/uniform_history, which is reused when present."""
    folder = S / 'history_U'
    if not folder.exists() and (ROOT / 'runs' / 'supplementary' / 'uniform_history' / 'node11').exists():
        folder = ROOT / 'runs' / 'supplementary' / 'uniform_history'
    nodes = H.history_fixed_power(H.make_model(P0, U), esmr.TIMES_H, folder=folder)
    fresh, nat = nodes[0], nodes[-1]
    if abs(fresh.summary['X'] - RI.FRESH_X) > 1e-6:
        raise SystemExit('the baseline fresh bed is not reproduced on this computer')
    hom = np.full(nat.health.shape, float((nat.health @ nat.environment['annular_weights']).mean()))
    return fresh, nat, hom


def accepted(folder, P_W):
    """Folder of the accepted state of a power march (the solve at the returned power)."""
    hits = [p for p in sorted(Path(folder).glob('it*')) if is_complete(p)
            and abs(json.loads((p / 'state.json').read_text())['summary']['P_W'] - P_W) < 1e-6]
    return hits[-1]


def save_march(c, r, folder):
    d = OUT / 'march'; d.mkdir(parents=True, exist_ok=True)
    rec = dict(condition=c, P_W=r['P_W'], **SETTINGS[c], state=str(accepted(folder, r['P_W']).relative_to(OUT)))
    (d / f'{c}.json').write_text(json.dumps(rec, indent=1) + '\n')
    RI.log(f'{c}: power {r["P_W"]:.1f} W, state {rec["state"]}')
    return rec


def load_march(c):
    rec = json.loads((OUT / 'march' / f'{c}.json').read_text())
    return rec, load_state(OUT / rec['state'])


def march(c):
    fresh, _, _ = aged_fields()
    if c == 'B':                                  # continuation in pressure at the baseline power, then power to 800 C
        st = fresh
        for Pin in (12., 21.):
            st, _ = RI.solve(U, P0, 1., None, st, S / f'L21_P{Pin:g}bar', Pin=Pin)
        r = RI.march_T(U, 1., 800., P0, st, S / 'B_to800', 'B', 21., 1.)
        return save_march('B', r, S / 'B_to800')
    if c == 'A':
        rb, sb = load_march('B')
        r = RI.march_T(U, 1., 900., rb['P_W'], sb, S / 'A_to900', 'A', 21., 1.)
        return save_march('A', r, S / 'A_to900')
    if c == 'C':
        r = RI.march_T(U, 1., 900., P0, fresh, S / 'C_to900', 'C', 6., 1., slope0=0.04)
        return save_march('C', r, S / 'C_to900')
    if c == 'D':                                  # continuation in length with power and feed per metre fixed
        ra, st = load_march('A')
        PA = ra['P_W']
        for L in (1.5, 2.0, 2.5, 3.0):
            st, _ = RI.solve(U, PA * L, L, None, st, S / f'D_L{L:g}m', Pin=21., L=L)
        r = RI.march_T(U, 3., 900., PA * 3., st, S / 'D_to900', 'D', 21., 3., slope0=0.015)
        return save_march('D', r, S / 'D_to900')
    raise SystemExit(f'unknown condition {c}')


def frozen(c):
    fresh, nat, hom = aged_fields()
    if c == 'base':
        P, U_fresh = P0, fresh
    else:
        rec, U_fresh = load_march(c)
        P = rec['P_W']
    Pin, L, f = SETTINGS[c]['Pin'], SETTINGS[c]['L'], SETTINGS[c]['f']
    d = S / f'{c}_both'
    res = dict(condition=c, P_W=P, Pin_bar=Pin, length_m=L, feed_factor=f,
               U_fresh=RI.approach(U_fresh) | {k: U_fresh.summary[k] for k in ('X', 'P_W', 'particle_Tmax_C', 'wall_max_C')})
    st = {}
    for name, h in (('U_aged', nat.health), ('U_even', hom)):
        st[name], res[name] = RI.solve(U, P, f, h, U_fresh, d / name, Pin, L)
        RI.log(f'{c} {name}: X {res[name]["X"]:.4f} %, approach {res[name]["approach_K"]:.2f} K')
    try:
        st['S_fresh'], res['S_fresh'] = RI.solve(QS, P, f, None, U_fresh, d / 'S_fresh', Pin, L)
    except Exception as exc:  # continue through a 50/50 blend of the two profiles, as run_industrial.py
        RI.log(f'{c}: optimized fresh bed failed directly ({exc!r}); continuing through a 50/50 blend')
        blend = np.maximum(.5 * np.asarray(U) + .5 * np.asarray(QS), 0.); blend = (blend / blend.sum()).tolist()
        sb, _ = RI.solve(blend, P, f, None, U_fresh, d / 'S_blend50', Pin, L)
        st['S_fresh'], res['S_fresh'] = RI.solve(QS, P, f, None, sb, d / 'S_fresh_b', Pin, L)
    for name, h in (('S_aged', nat.health), ('S_even', hom)):
        seed = st['S_fresh'] if name == 'S_aged' else st['S_aged']
        st[name], res[name] = RI.solve(QS, P, f, h, seed, d / name, Pin, L)
        RI.log(f'{c} {name}: X {res[name]["X"]:.4f} %, approach {res[name]["approach_K"]:.2f} K')
    for name in ('S_fresh', 'S_aged', 'S_even'):
        try:
            res[name]['tail'] = tail_fit(st[name], 0.7 * L)
        except Exception as exc:
            res[name]['tail'] = dict(error=repr(exc))
    d2 = OUT / 'conditions'; d2.mkdir(parents=True, exist_ok=True)
    (d2 / f'{c}.json').write_text(json.dumps(res, indent=1, default=float) + '\n')
    RI.log(f'{c}: wrote {d2 / (c + ".json")}')
    return res


def table_row(r):
    Uf, Ua, Ue, Sf, Sa, Se = (r[k] for k in ('U_fresh', 'U_aged', 'U_even', 'S_fresh', 'S_aged', 'S_even'))
    lU, lE = Uf['X'] - Ua['X'], Uf['X'] - Ue['X']
    return {
        'P_kW': r['P_W'] / 1e3, 'U_outlet_fresh_C': Uf['outlet_gas_C'],
        'U_X_fresh': Uf['X'], 'U_X_even': Ue['X'], 'U_X_aged': Ua['X'], 'U_loss_aged_pp': lU,
        'U_ratio_aged_to_even': lU / lE, 'U_approach_fresh_K': Uf['approach_K'], 'U_approach_aged_K': Ua['approach_K'],
        'U_cat_max_aged_C': Ua['particle_Tmax_C'], 'U_wall_max_aged_C': Ua['wall_max_C'],
        'S_X_fresh': Sf['X'], 'S_X_even': Se['X'], 'S_X_aged': Sa['X'], 'S_loss_aged_pp': Sf['X'] - Sa['X'],
        'S_approach_fresh_K': Sf['approach_K'], 'S_approach_aged_K': Sa['approach_K'],
        'S_tail_decay_length_aged_m': Sa['tail'].get('lambda_m', float('nan')),
        'S_cat_max_aged_C': Sa['particle_Tmax_C'], 'S_wall_max_aged_C': Sa['wall_max_C'],
    }


def report():
    cols = [c for c in ORDER if (OUT / 'conditions' / f'{c}.json').exists()]
    rows = {c: table_row(json.loads((OUT / 'conditions' / f'{c}.json').read_text())) for c in cols}
    table = dict(columns=cols, recomputed=rows,
                 published={c: {k: v[ORDER.index(c)] for k, v in PUBLISHED.items()} for c in cols})
    (OUT / 'TABLE_S3.json').write_text(json.dumps(table, indent=1, default=float) + '\n')
    lines = ['quantity,' + ','.join(f'{c} recomputed,{c} published' for c in cols)]
    for k in PUBLISHED:
        lines.append(k + ',' + ','.join(f'{rows[c][k]:.4f},{PUBLISHED[k][ORDER.index(c)]}' for c in cols))
    (OUT / 'TABLE_S3.csv').write_text('\n'.join(lines) + '\n')
    print(f'{"quantity":28s}' + ''.join(f'{c:>22s}' for c in cols))
    for k in PUBLISHED:
        print(f'{k:28s}' + ''.join(f'{rows[c][k]:12.3f} ({PUBLISHED[k][ORDER.index(c)]:>7})' for c in cols))
    print('wrote', OUT / 'TABLE_S3.json', 'and', OUT / 'TABLE_S3.csv')


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] not in ('march', 'frozen', 'report'):
        raise SystemExit(__doc__)
    step, conds = sys.argv[1], sys.argv[2:]
    for c in conds:
        (march if step == 'march' else frozen)(c)
    if step != 'march':
        report()
