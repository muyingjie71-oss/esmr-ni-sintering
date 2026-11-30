"""Sensitivity variant S10 (one activation energy for sintering at all temperatures): the aged and evenly aged Ni fields
of its uniform history solved under optimized heating (Section 3.3 and Note S7).

    python scripts/run_s10_optimized.py      (after python scripts/run_sensitivity.py --out runs/sensitivity --only S10)

This is the test of Fig. 3c for the variant. At the baseline the aged bed loses 0.13 percentage points under optimized
heating, against 1.39 under uniform heating.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]            # repository root
sys.path.insert(0, str(REPO))

import numpy as np

import esmr
from esmr import histories as H
from esmr.model import load_state
from esmr.report import profile

variant = {'sintering': {'fit': 'published_slopes', 'T_switch_C': 2000.0},
           'label': 'single activation energy 142 kJ/mol at all temperatures'}
d = REPO / 'runs/sensitivity/S10'
mS = H.make_model(esmr.BASE_POWER_W, profile('optimized'), variant=variant)
nat = load_state(d / 'hist_U/node11')
fresh_U, fresh_S = load_state(d / 'hist_U/node00'), load_state(d / 'hist_S/node00')
mean = float((nat.health @ nat.environment['annular_weights']).mean())
seed = d / 'hist_S/node11'
aged = H.solve_frozen(mS, nat.health, seed, d / 'opt_aged')
even = H.solve_frozen(mS, np.full(nat.health.shape, mean), seed, d / 'opt_evenly_aged')
uniform_aged, uniform_even = load_state(d / 'hist_U/node11'), load_state(d / 'evenly_aged')

out = dict(
    bed_mean_Ni_pct=100 * mean,
    uniform=dict(X_fresh=fresh_U.summary['X'], dX_aged_pp=uniform_aged.summary['X'] - fresh_U.summary['X'],
                 dX_even_pp=uniform_even.summary['X'] - fresh_U.summary['X']),
    optimized=dict(X_fresh=fresh_S.summary['X'], dX_aged_pp=aged.summary['X'] - fresh_S.summary['X'],
                   dX_even_pp=even.summary['X'] - fresh_S.summary['X'],
                   particle_Tmax_aged_C=aged.summary['particle_Tmax_C'], in_range=bool(aged.summary['in_range'] and even.summary['in_range'])),
)
out['uniform']['ratio'] = out['uniform']['dX_aged_pp'] / out['uniform']['dX_even_pp']
out['optimized']['ratio'] = out['optimized']['dX_aged_pp'] / out['optimized']['dX_even_pp']
out['cost_reduction_aged'] = out['uniform']['dX_aged_pp'] / out['optimized']['dX_aged_pp']
json.dump(out, open(d / 'opt_test.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
