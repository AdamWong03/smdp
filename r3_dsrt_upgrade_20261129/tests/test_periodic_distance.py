"""Independent minimum-image check for the rollout safety distance."""
import json
from pathlib import Path
import h5py, numpy as np
from periodic import PeriodicGraphBuilder
from momentum_common import WATER_RAW, load_state

def wrap_positions(q, cell):
    frac = q @ np.linalg.inv(cell)
    return (frac - np.floor(frac)) @ cell

def independent_min(q, cell):
    delta = q[:, None, :] - q[None, :, :]
    frac = delta @ np.linalg.inv(cell)
    frac -= np.rint(frac)
    dist = np.linalg.norm(frac @ cell, axis=-1)
    np.fill_diagonal(dist, np.inf)
    return float(dist.min())

out = {}
with h5py.File(WATER_RAW) as handle:
    cell = np.asarray(handle['cell_A'][0])
    for label, frame in [('start', 0), ('late', 1000)]:
        q, _ = load_state(handle, frame)
        qw = wrap_positions(q, cell)
        edges, shifts = PeriodicGraphBuilder(6.0).one(qw, cell)
        candidate = float(np.linalg.norm(
            qw[edges[0]] + shifts - qw[edges[1]], axis=1).min())
        reference = independent_min(qw, cell)
        out[label] = dict(candidate=candidate, independent=reference,
                          abs_difference=abs(candidate-reference))
out['status'] = 'pass' if all(v['abs_difference'] < 1e-8 for k,v in out.items() if k != 'status') else 'fail'
Path(__file__).with_name('periodic_distance.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps(out, indent=2))
