"""Runs behind Figs. S7 and S8 and the grid check of Note S4, and the uniform history they start from.

    python scripts/run_supplementary.py history       uniform heating at 3.52 kW, fixed power, 12 nodes to 871 h: the
                                                      fresh bed and the aged Ni field used by the other commands
    python scripts/run_supplementary.py tail-alone    fresh, aged and evenly aged beds at 3.52 kW with their Ni fields
                                                      held fixed, under uniform heating (U), optimized heating (S) and
                                                      equal power over Z1-Z7 with the same unheated tail (E) (Fig. S7)
    python scripts/run_supplementary.py grid ax2      the same beds under uniform and optimized heating on a refined
                                                      grid, ax2 (80 axial cells), rad2 (12 radial rings) or sh2 (24
                                                      pellet shells), with the Ni fields of the main grid (Note S4)
    python scripts/run_supplementary.py tail-0.2m     constant production to 20,628 h with the five-section heater of
                                                      Fig. 5c, which leaves the last 0.2 m unheated (Fig. S8)
    python scripts/run_supplementary.py tail-0.1m     constant production with the profile of the fresh-bed search
                                                      (Fig. S3a), which leaves the last 0.1 m unheated (Fig. S8). Its
                                                      inlet catalyst starts just below 483 C, so this run goes on while
                                                      the coldest shell is at most 1 K below that limit.

The states are written under runs/supplementary, and a repeated call reuses the saved states.
"""
import sys
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]            # repository root
sys.path.insert(0, str(ROOT))

import numpy as np

import esmr
from esmr import histories as H
from esmr import shares
from esmr.model import DATA, INITIAL_STATE, load_state, is_complete
from esmr.outlet import approach_profile, metrics, tail_fit
from esmr.report import read_json

OUT = ROOT / 'runs' / 'supplementary'
P0 = esmr.BASE_POWER_W
U = esmr.UNIFORM
QS = read_json(DATA / 'optimized_heating.json')['q']
QE = [1 / 7] * 7 + [0.] * 3                                   # equal power over Z1-Z7, last 0.3 m unheated
Q5 = list(shares.sectioned(QS, shares.SECTIONS[5]))          # five sections, best candidate of Fig. 5c
QF = list(shares.normalize([.06, .04, .14, .16, .18, .14, .12, .11, .05, 0.]))   # end of the fresh-bed search (Fig. S3a)
TARGET_X = 49.394791933262994


def describe(state, z0=None):
    """Metrics of a state, its axial profiles and, if z0 is given, the fit of the approach in the tail."""
    m = metrics(state)
    s = state.summary
    nx, nr, _ = state.conditions['grid']
    z, Tg, ate = approach_profile(state)
    env = state.environment
    sw = np.asarray(env['shell_weights']); rw = np.asarray(env['annular_weights'])
    Tcat = (np.sum(np.asarray(env['T_K']) * sw[None, None, :], axis=2) * rw[None, :]).sum(1) - 273.15
    wall = np.asarray(state.steady.state)[nx * nr:] - 273.15
    m.update(particle_Tmin_C=s['particle_Tmin_C'], in_range=s['in_range'], zone_Ni_pct=s['zone_Ni_pct'],
             zone_T_C=s['zone_T_C'], mean_Ni_pct=s['mean_Ni_pct'], grid=[nx, nr, state.conditions['grid'][2]],
             profiles=dict(z_edges_m=z.tolist(), approach_K=[None if not np.isfinite(v) else float(v) for v in ate],
                           Tgas_C=(Tg - 273.15).tolist(), wall_C=wall.tolist(), catalyst_C=Tcat.tolist()))
    if z0 is not None:
        try:
            m['tail'] = tail_fit(state, z0)
        except Exception as exc:
            m['tail'] = dict(error=repr(exc))
    return m


def save(name, obj):
    path = OUT / f'{name}.json'; path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float) + '\n')
    print('wrote', path, flush=True)


def uniform_history():
    t0 = time.time()
    nodes = H.history_fixed_power(H.make_model(P0, U), esmr.TIMES_H, folder=OUT / 'uniform_history')
    save('uniform_history', dict(minutes=(time.time() - t0) / 60, nodes=[dict(t_h=s.model_time_h, **describe(s)) for s in nodes]))


def tail_alone():
    t0 = time.time()
    fresh_U = load_state(OUT / 'uniform_history' / 'node00'); aged_U = load_state(OUT / 'uniform_history' / 'node11')
    sU = aged_U.health; even = np.full_like(sU, .5)
    res = dict(U=dict(fresh=describe(fresh_U), aged=describe(aged_U)))
    res['U']['even'] = describe(H.solve_frozen(H.make_model(P0, U), even, aged_U, OUT / 'fixed_fields' / 'U_even'))
    for name, q, z0 in (('S', QS, .7), ('E', QE, .7)):
        f = H.solve_frozen(H.make_model(P0, q), np.ones_like(sU), fresh_U, OUT / 'fixed_fields' / f'{name}_fresh')
        a = H.solve_frozen(H.make_model(P0, q), sU, f, OUT / 'fixed_fields' / f'{name}_aged')
        e = H.solve_frozen(H.make_model(P0, q), even, a, OUT / 'fixed_fields' / f'{name}_even')
        res[name] = dict(q=list(map(float, q)), fresh=describe(f, z0), aged=describe(a, z0), even=describe(e, z0))
        print(name, 'done', round((time.time() - t0) / 60, 1), 'min', flush=True)
    res['minutes'] = (time.time() - t0) / 60
    save('fixed_fields', res)


def inject(s, grid):
    nx, nr, _ = esmr.GRIDS[grid]
    a = np.repeat(s, nx // s.shape[0], axis=0)
    return np.repeat(a, nr // s.shape[1], axis=1)


def refined_grid(grid):
    t0 = time.time()
    fresh_U = load_state(OUT / 'uniform_history' / 'node00'); sU = load_state(OUT / 'uniform_history' / 'node11').health
    fields = dict(fresh=np.ones_like(sU), aged=sU, even=np.full_like(sU, .5))
    res = dict(grid=grid, cells=esmr.GRIDS[grid])
    seed = fresh_U
    for name, q in (('U', U), ('S', QS)):
        res[name] = {}
        for k in ('fresh', 'aged', 'even'):
            t1 = time.time()
            st = H.solve_frozen(H.make_model(P0, q, grid=grid), inject(fields[k], grid), seed, OUT / 'grid' / grid / f'{name}_{k}')
            d = describe(st, .7 if name == 'S' else None); d.pop('profiles'); d['minutes'] = (time.time() - t1) / 60
            res[name][k] = d; seed = st
            print(grid, name, k, round(d['X'], 4), round(d['minutes'], 1), 'min', flush=True)
            save(f'grid_{grid}', res)
    res['minutes'] = (time.time() - t0) / 60
    save(f'grid_{grid}', res)


def summarize_cp(res, z0):
    rows = []
    for r in res:
        if r['status'] != 'OK':
            rows.append(dict(t_h=r['t_h'], status=r['status'], root_mode=r.get('root_mode'))); continue
        d = describe(r['state'], z0); d.update(t_h=r['t_h'], status='OK', root_mode=r['root_mode'])
        rows.append(d)
    return rows


def tail_02():
    """Constant production with the five-section heater (0.2 m tail)."""
    t0 = time.time()
    res = H.history_constant_production(Q5, TARGET_X, H.LONG_TIMES_H, P_start=.965 * P0, folder=OUT / 'tail_0.2m')
    save('tail_0.2m', dict(q=list(map(float, Q5)), minutes=(time.time() - t0) / 60, nodes=summarize_cp(res, .8)))


def history_cp_relaxed(q, target, times, P_start, folder, cold_margin_K=1.0, **model_kw):
    """As esmr.histories.history_constant_production, but a run continues while the coldest shell is at most
    cold_margin_K below 483 C (the law is then used just below its data range, where sintering is slowest)."""
    nx, nr, _ = esmr.GRIDS[model_kw.get('grid', 'main')]
    h = np.ones((nx, nr)); P_prev = float(P_start); out = []; seed = load_state(INITIAL_STATE)
    for k, t in enumerate(times):
        sub = Path(folder) / f'node{k:02d}'
        r = H.power_with_fallback(q, h, target, P_prev, seed, sub, **model_kw)
        if r['status'] != 'OK':
            out.append(dict(node=k, t_h=t, status=r['status'], error=r.get('error'), root_mode=r.get('root_mode')))
            break
        state = r['state']; s = state.summary
        out.append(dict(node=k, t_h=t, status='OK', P_W=r['P_W'], root_mode=r.get('root_mode', 'primary'), state=state))
        if s['temperature_min_C'] < 483. - cold_margin_K or s['temperature_max_C'] > 682. or k == len(times) - 1:
            break
        h = H.make_model(r['P_W'], q, **model_kw).advance(state, times[k + 1] - t)
        P_prev = r['P_W']; seed = state
    return out


def tail_01():
    """Constant production with the end profile of the fresh-bed search (0.1 m tail), with a 1 K cold margin."""
    t0 = time.time()
    res = history_cp_relaxed(QF, TARGET_X, H.LONG_TIMES_H, .965 * P0, OUT / 'tail_0.1m')
    save('tail_0.1m', dict(q=list(map(float, QF)), minutes=(time.time() - t0) / 60, cold_margin_K=1.0,
                           nodes=summarize_cp(res, .9)))


if __name__ == '__main__':
    commands = {'history': uniform_history, 'tail-alone': tail_alone, 'tail-0.2m': tail_02, 'tail-0.1m': tail_01}
    if len(sys.argv) == 3 and sys.argv[1] == 'grid' and sys.argv[2] in ('ax2', 'rad2', 'sh2'):
        refined_grid(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] in commands:
        commands[sys.argv[1]]()
    else:
        raise SystemExit(__doc__)
