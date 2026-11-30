"""Print the accepted state of every node of a constant-production run of run_supplementary.py, with the decay length
of the approach in the tail as fitted and as given by the tail activity.

    python scripts/tail_nodes.py tail_0.2m 0.8        (or tail_0.1m 0.9; the number is where the tail starts, in m)
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from esmr.model import load_state, is_complete
from esmr.outlet import metrics, tail_fit
from tail_activity import tail_activity, lam_from_activity
name, z0 = sys.argv[1], float(sys.argv[2])
target = 49.394791933262994
rows = []
for nd in sorted((ROOT / 'runs' / 'supplementary' / name).glob('node*')):
    its = sorted([p for p in nd.glob('iter*') if is_complete(p)])
    ok = [p for p in its if abs(json.loads((p / 'state.json').read_text())['summary']['X'] - target) <= .002]
    if not ok:
        continue
    st = load_state(ok[-1]); m = metrics(st)
    try:
        tf = tail_fit(st, z0)
    except Exception:
        tf = {}
    a = tail_activity(st, z0)
    rows.append((st.model_time_h, m['P_W'], m['approach_K'], m['wall_max_C'], m['particle_Tmax_C'], st.summary['particle_Tmin_C'],
                 st.summary['mean_Ni_pct'], st.summary['zone_Ni_pct'][-1], tf.get('lambda_m', float('nan')), tf.get('A_K', float('nan')),
                 tf.get('approach_entry_K', float('nan')), a, lam_from_activity(a)))
P0 = rows[0][1] if rows else 1
for r in rows:
    print('t %9.1f P %7.1f (+%5.2f%%) appr %6.2f wall %6.1f cat %5.1f/%5.1f Ni %5.1f out %5.1f lam %.4f A %6.2f entry %6.2f a_tail %.3f lam_pred %.4f'
          % (r[0], r[1], 100 * (r[1] / P0 - 1), *r[2:]))
