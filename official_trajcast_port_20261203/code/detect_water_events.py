"""Detect O-H identity exchange / bond events in Water trajectories."""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analysis_v2 import minimum_image  # noqa: E402
from physics.units import KB_EV_PER_K, KINETIC_TO_EV  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=20)
    p.add_argument("--dt-fs", type=float, default=5.0)
    p.add_argument("--limit-ps", type=float, default=0.0)
    args = p.parse_args()

    q, v = [], []
    z = None
    cell = None
    for file_index, path in enumerate(args.trajectory):
        for i, atoms in enumerate(ase.io.iread(str(path), index=f"::{args.stride}",
                                               format="extxyz")):
            if file_index > 0 and i == 0:
                continue
            if z is None:
                z = atoms.get_atomic_numbers()
                cell = np.asarray(atoms.cell)
            q.append(atoms.positions.copy())
            v.append(atoms.arrays["velocities"].copy())
            if args.limit_ps and (len(q) - 1) * args.stride * args.dt_fs / 1000.0 >= args.limit_ps:
                break
        if args.limit_ps and (len(q) - 1) * args.stride * args.dt_fs / 1000.0 >= args.limit_ps:
            break
    q = np.asarray(q, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    t = np.arange(len(q)) * args.stride * args.dt_fs / 1000.0
    masses = np.where(z == 1, 1.008, 15.999)
    o = np.where(z == 8)[0]
    h = np.where(z == 1)[0]
    assigned_o = 3 * (h // 3)

    ke = 0.5 * KINETIC_TO_EV * np.sum(masses[None, :, None] * v ** 2, axis=(1, 2))
    T = 2 * ke / ((3 * len(z) - 6) * KB_EV_PER_K)

    assigned = np.empty((len(q), len(h)))
    nearest = np.empty((len(q), len(h)))
    for i in range(len(q)):
        d = minimum_image((q[i, h] - q[i, assigned_o]).reshape(-1, 3), cell)
        assigned[i] = np.linalg.norm(d, axis=1)
        dist = np.linalg.norm(
            minimum_image((q[i, o][None, :, :] - q[i, h][:, None, :]).reshape(-1, 3),
                          cell).reshape(len(h), len(o), 3), axis=-1)
        nearest[i] = dist.min(axis=1)

    exchange = (assigned > 1.3) & (nearest < 1.3)
    counts = exchange.sum(axis=1)
    # Sustained event: two consecutive samples with a new exchange.
    first = None
    for i in range(1, len(t)):
        if counts[i] > 0 and counts[i - 1] > 0:
            first = float(t[i - 1])
            break
    result = {
        "trajectory": [str(x) for x in args.trajectory],
        "stride": args.stride,
        "dt_ps": args.stride * args.dt_fs / 1000.0,
        "frames": int(len(q)),
        "duration_ps": float(t[-1] if len(t) else 0.0),
        "first_sustained_exchange_ps": first,
        "max_assigned_OH_A": float(assigned.max()),
        "max_exchange_count": int(counts.max()),
        "temperature_K": {"mean": float(T.mean()), "std": float(T.std())},
        "final_exchange_count": int(counts[-1]),
        "exchange_count_series": counts.tolist(),
        "time_ps": t.tolist(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in
                      ["duration_ps", "first_sustained_exchange_ps",
                       "max_assigned_OH_A", "max_exchange_count",
                       "temperature_K"]}, indent=2))


if __name__ == "__main__":
    main()
