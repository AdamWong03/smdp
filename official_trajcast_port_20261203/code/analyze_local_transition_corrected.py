"""Corrected local transition audit using actual consecutive rollout frames.

Rollout extxyz ``displacements``/``update_velocities`` are the initial frame
labels and are NOT updated during propagation. This script therefore compares
model outputs at frame t with the observed frame t+1, and separates the CSVR
velocity rescaling from the position update.
"""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load
torch.load = lambda *a, **k: _ORIGINAL_LOAD(*a, **{**k, "weights_only": False})

from relational_transition import RelationalTransition  # noqa: E402
from relative_motion import local_edge_index  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402
from physics.units import KINETIC_TO_EV  # noqa: E402

MASS = {1: 1.008, 8: 15.999}


def mic(vec, cell):
    frac = vec @ np.linalg.inv(cell)
    frac -= np.rint(frac)
    return frac @ cell


def dh(q, z, h, o, cell):
    return float(np.linalg.norm(mic(q[h] - q[o], cell)))


def nearest_o(q, z, h, cell):
    o = np.where(z == 8)[0]
    d = np.linalg.norm(mic(q[o] - q[h], cell), axis=1)
    j = int(np.argmin(d))
    return int(o[j]), float(d[j])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scan-start", type=int, default=360000)
    p.add_argument("--scan-stop", type=int, default=361500)
    p.add_argument("--normal-start", type=int, default=80000)
    p.add_argument("--normal-trajectory", type=Path, default=None)
    args = p.parse_args()

    frames = {}
    for i, atoms in enumerate(ase.io.iread(str(args.trajectory), index="::1",
                                           format="extxyz")):
        if i < args.scan_start:
            continue
        if i > args.scan_stop:
            break
        frames[i] = atoms
    indices = sorted(frames)
    z = frames[indices[0]].get_atomic_numbers()
    cell = np.asarray(frames[indices[0]].cell)
    h = np.where(z == 1)[0]
    assigned_o = 3 * (h // 3)

    events = []
    for idx in indices:
        q = frames[idx].positions
        d = np.linalg.norm(mic((q[h] - q[assigned_o]).reshape(-1, 3), cell), axis=1)
        nearest = np.array([
            nearest_o(q, z, int(hi), cell)[1] for hi in h])
        swapped = (d > 1.3) & (nearest < 1.3)
        events.append({"frame": int(idx), "time_ps": idx * 5 / 1000.0,
                       "max_assigned_OH": float(d.max()),
                       "exchange_count": int(swapped.sum()),
                       "max_nearest": float(nearest.max())})
    first = None
    for k in range(1, len(events)):
        if events[k]["exchange_count"] > 0 and events[k - 1]["exchange_count"] > 0:
            first = events[k - 1]
            break
    if first is None:
        for event in events:
            if event["exchange_count"] > 0:
                first = event
                break
    if first is None:
        raise RuntimeError("no exchange found in scan range")
    t0 = int(first["frame"])

    # Build a small graph dataset around the event step.
    idxs = [t0 - 2, t0 - 1, t0]
    tmp = Path("/tmp/dsrt_local_corrected")
    tmp.mkdir(parents=True, exist_ok=True)
    frame_file = tmp / "frames.extxyz"
    for n, idx in enumerate(idxs):
        ase.io.write(str(frame_file), frames[idx], format="extxyz", append=n > 0)
    ds = AtomicGraphDataset(root=str(tmp), name="frames", cutoff_radius=6.0,
                            files="frames.extxyz", atom_type_mapper={1: 0, 8: 1})

    payload = _ORIGINAL_LOAD(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=cfg["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    model = model.float().eval()

    records = []
    for j, idx in enumerate(idxs):
        g = ds[j].clone()
        g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
        with torch.no_grad():
            out = model(g)
        q0 = frames[idx].positions.astype(np.float64)
        q1 = frames[idx + 1].positions.astype(np.float64)
        v0 = frames[idx].arrays["velocities"].astype(np.float64)
        v1 = frames[idx + 1].arrays["velocities"].astype(np.float64)
        dq_model = out["displacements"].numpy().astype(np.float64)
        vn_model = out["velocities"].numpy().astype(np.float64)
        dq_actual = mic((q1 - q0).reshape(-1, 3), cell)
        # CSVR rescaling is a single scalar on all velocities.  Momentum
        # removal at step multiples of 100 is noted separately.
        ke_vn = 0.5 * KINETIC_TO_EV * np.sum(
            np.array([MASS[int(x)] for x in z])[:, None] * vn_model ** 2)
        ke_v1 = 0.5 * KINETIC_TO_EV * np.sum(
            np.array([MASS[int(x)] for x in z])[:, None] * v1 ** 2)
        alpha = float(np.sqrt(ke_v1 / max(ke_vn, 1e-30)))
        vn_thermo = alpha * vn_model

        # Local O-H edges at the input geometry.
        b = torch.zeros(g.num_nodes, dtype=torch.long)
        edges = local_edge_index(g.pos, g.atomic_numbers.reshape(-1), g.cell,
                                 b, 8, 1, 1.35).numpy()
        i, jj = edges
        pred_rel_q = dq_model[i] - dq_model[jj]
        true_rel_q = dq_actual[i] - dq_actual[jj]
        pred_rel_v = vn_thermo[i] - vn_thermo[jj]
        true_rel_v = v1[i] - v1[jj]
        err_q = np.linalg.norm(pred_rel_q - true_rel_q, axis=1)
        err_v = np.linalg.norm(pred_rel_v - true_rel_v, axis=1)

        entry = {
            "input_frame": int(idx),
            "input_time_ps": idx * 5 / 1000.0,
            "actual_next_time_ps": (idx + 1) * 5 / 1000.0,
            "proposal_norm": float(np.linalg.norm(out["proposal_displacements"].numpy())),
            "final_norm": float(np.linalg.norm(dq_model)),
            "global_position_RMSE_A": float(np.sqrt(np.mean(
                np.sum((dq_model - dq_actual) ** 2, axis=1)))),
            "global_velocity_RMSE_A_per_fs": float(np.sqrt(np.mean(
                np.sum((vn_thermo - v1) ** 2, axis=1)))),
            "csvr_alpha": alpha,
            "local_edges": int(len(i)),
            "local_dq_error_A": {"mean": float(err_q.mean()),
                                 "p95": float(np.percentile(err_q, 95)),
                                 "p99": float(np.percentile(err_q, 99))},
            "local_dv_error_A_per_fs": {"mean": float(err_v.mean()),
                                        "p95": float(np.percentile(err_v, 95)),
                                        "p99": float(np.percentile(err_v, 99))},
            "target_H": [],
        }
        for hi in [64, 181]:
            oi = 3 * (hi // 3)
            near, near_d = nearest_o(q0, z, hi, cell)
            entry["target_H"].append({
                "H": hi, "original_O": int(oi), "input_OH_A": dh(q0, z, hi, oi, cell),
                "input_nearest_O": near, "input_nearest_OH_A": near_d,
                "actual_next_OH_A": dh(q1, z, hi, oi, cell),
                "model_next_OH_A": dh(q0 + dq_model, z, hi, oi, cell),
                "actual_next_nearest_OH_A": nearest_o(q1, z, hi, cell)[1],
                "model_relative_dq_error_A": float(np.linalg.norm(
                    (dq_model[hi] - dq_model[oi]) -
                    (dq_actual[hi] - dq_actual[oi]))),
            })
        records.append(entry)

    # Normal VAL0 consecutive pair for the same metric.
    normal = None
    if args.normal_trajectory is not None:
        na = ase.io.read(str(args.normal_trajectory), index=args.normal_start,
                         format="extxyz")
        nb = ase.io.read(str(args.normal_trajectory), index=args.normal_start + 1,
                         format="extxyz")
        ntmp = tmp / "normal.extxyz"
        ase.io.write(str(ntmp), na, format="extxyz")
        nds = AtomicGraphDataset(root=str(tmp), name="normal", cutoff_radius=6.0,
                                 files="normal.extxyz", atom_type_mapper={1: 0, 8: 1})
        ng = nds[0].clone(); ng.batch = torch.zeros(ng.num_nodes, dtype=torch.long)
        with torch.no_grad():
            no = model(ng)
        nq0 = na.positions.astype(np.float64); nq1 = nb.positions.astype(np.float64)
        nv1 = nb.arrays["velocities"].astype(np.float64)
        ndq = no["displacements"].numpy().astype(np.float64)
        nvn = no["velocities"].numpy().astype(np.float64)
        nalpha = float(np.sqrt(
            (0.5 * KINETIC_TO_EV * np.sum(
                np.array([MASS[int(x)] for x in na.get_atomic_numbers()])[:, None] * nv1 ** 2)) /
            max(0.5 * KINETIC_TO_EV * np.sum(
                np.array([MASS[int(x)] for x in na.get_atomic_numbers()])[:, None] * nvn ** 2), 1e-30)))
        nact = mic((nq1 - nq0).reshape(-1, 3), cell)
        ne = local_edge_index(ng.pos, ng.atomic_numbers.reshape(-1), ng.cell,
                              ng.batch, 8, 1, 1.35).numpy()
        ni, nj = ne
        nerr_q = np.linalg.norm((ndq[ni] - ndq[nj]) - (nact[ni] - nact[nj]), axis=1)
        nerr_v = np.linalg.norm((nalpha * nvn[ni] - nalpha * nvn[nj]) -
                                (nv1[ni] - nv1[nj]), axis=1)
        normal = {"frame": args.normal_start, "alpha": nalpha,
                  "local_dq_error_A": {"mean": float(nerr_q.mean()),
                                       "p95": float(np.percentile(nerr_q, 95)),
                                       "p99": float(np.percentile(nerr_q, 99))},
                  "local_dv_error_A_per_fs": {"mean": float(nerr_v.mean()),
                                              "p95": float(np.percentile(nerr_v, 95)),
                                              "p99": float(np.percentile(nerr_v, 99))}}

    result = {
        "trajectory": str(args.trajectory),
        "first_sustained_exchange_frame": t0,
        "first_sustained_exchange_ps": t0 * 5 / 1000.0,
        "first_event": first,
        "events_around": events,
        "records": records,
        "normal": normal,
        "label_audit": {
            "rollout_displacements": "constant initial-frame labels, not next-step labels",
            "rollout_update_velocities": "constant initial-frame labels, not next-step labels",
            "true_next_state": "computed from consecutive extxyz frames; CSVR scalar alpha removed from velocity comparison",
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in
                      ["first_sustained_exchange_frame", "first_sustained_exchange_ps",
                       "first_event", "normal"]}, indent=2))


if __name__ == "__main__":
    main()
