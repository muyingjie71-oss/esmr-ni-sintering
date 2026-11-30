"""Tail rule tested on the two runs of Fig. S8, whose profiles were not used to fit it: outlet approach predicted from
the approach at the tail entry and the decay length given by the tail activity, against the computed one, at every node.

    python scripts/check_tail_rule.py        (after run_supplementary.py tail-0.2m and tail-0.1m)
"""
import subprocess, re, math, sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'runs' / 'supplementary'
T = [0, 0.9, 2.6, 8.7, 21.8, 43.6, 87.1, 174.2, 304.9, 435.6, 653.4, 871.2, 1161.6, 1548.8, 2065.1, 2753.5,
     3671.3, 4895.1, 6526.8, 8702.4, 11603.2, 15471.0, 20628.0]
res = {}
for name, z0 in (('tail_0.2m', 0.8), ('tail_0.1m', 0.9)):
    out = subprocess.run([sys.executable, str(HERE / 'tail_nodes.py'), name, str(z0)], capture_output=True, text=True).stdout
    rows = [l for l in out.splitlines() if l.startswith('t ')]
    L = 1 - z0
    g = lambda l, key: float(re.search(r'\b' + key + r'\s+([-\d.]+)', l).group(1))
    rr = []
    for k, l in enumerate(rows):
        appr, entry, lp, lm = g(l, 'appr'), g(l, 'entry'), g(l, 'lam_pred'), g(l, 'lam')
        P = float(re.search(r'P\s+([\d.]+)', l).group(1)); dP = float(re.search(r'\(\+\s*([\d.]+)%', l).group(1))
        pred = entry * math.exp(-L / lp)
        rr.append(dict(t_h=T[k], P_W=P, dP_pct=dP, out_K=appr, entry_K=entry, pred_K=pred, lam=lm, lam_pred=lp,
                       wall=g(l, 'wall'), Ni=g(l, 'Ni')))
    res[name] = rr
    e = [r['pred_K'] - r['out_K'] for r in rr]
    print(f"== {name} tail {L:.1f} m nodes {len(rr)}  max|pred-out| {max(map(abs, e)):.2f} K  "
          f"lam_pred/lam {min(r['lam_pred']/r['lam'] for r in rr):.3f}-{max(r['lam_pred']/r['lam'] for r in rr):.3f}")
    for r in rr:
        if r['t_h'] in (0, 871.2, 2753.5, 11603.2, 20628.0) or r is rr[-1]:
            print(f"  t {r['t_h']:8.1f}  +{r['dP_pct']:.2f}%  out {r['out_K']:5.2f}  pred {r['pred_K']:5.2f}  wall {r['wall']:.1f}  Ni {r['Ni']:.1f}")
json.dump(res, open(OUT / 'tail_rule_check.json', 'w'), indent=1)
