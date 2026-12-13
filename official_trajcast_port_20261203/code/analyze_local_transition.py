"""DEPRECATED local diagnostics using rollout displacements/update_velocities.

Those extxyz arrays are constant initial-frame labels, not next-step labels.
Use analyze_local_transition_corrected.py for quantitative claims.
"""

import argparse
import json
import sys
import tempfile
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
from train_relational import read_graphs  # noqa: E402
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402


def mic(vec, cell):
    frac = vec @ np.linalg.inv(cell)
    frac -= np.rint(frac)
    return frac @ cell


def nearest_o(q, z, h_index):
    o = np.where(z == 8)[0]
    d = np.linalg.norm(mic(q[o] - q[h_index], np.asarray(q_cell)), axis=1)
    j = int(np.argmin(d))
    return int(o[j]), float(d[j])


def summarize(vec):
    vec = np.asarray(vec, dtype=np.float64)
    return {"norm": float(np.linalg.norm(vec)),
            "vector": [float(x) for x in vec]}


def bond_len(qh, qo, cell):
    return float(np.linalg.norm(mic(qh - qo, cell)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--normal-frame", type=Path, required=True)
    p.add_argument("--normal-index", type=int, default=80000)
    args = p.parse_args()

    payload = _ORIGINAL_LOAD(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=cfg["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    model = model.float().eval()

    captured = []
    def relation_hook(_module, inputs, output):
        captured.append({"inputs": [x.detach() for x in inputs],
                         "output": tuple(x.detach() for x in output)})
    handle = model.relations.register_forward_hook(relation_hook)

    ds = AtomicGraphDataset(root=str(args.frames.parent), name="frames",
                            cutoff_radius=6.0, files=args.frames.name,
                            atom_type_mapper={1: 0, 8: 1})
    frames = []
    for i, atoms in enumerate(ase.io.iread(str(args.frames), index=":", format="extxyz")):
        frames.append(atoms)
    times = [1500, 1600, 1700, 1750, 1800, 1803, 1806, 1820, 1900, 2000]
    selected = [4, 5, 6, 7]  # 1800, 1803, 1806, 1820

    records = []
    global q_cell
    for idx in selected:
        atoms = frames[idx]
        q_cell = np.asarray(atoms.cell)
        g = ds[idx].clone()
        g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
        captured.clear()
        with torch.no_grad():
            out = model(g)
        numbers = atoms.get_atomic_numbers()
        q = atoms.positions.copy()
        target_h = [h for h in np.where(numbers == 1)[0]
                    if h in (64, 181)]
        row = {"time_ps": times[idx], "atoms": []}
        for h in target_h:
            orig_o = 3 * (int(h) // 3)
            near_o, near_d = nearest_o(q, numbers, h)
            entry = {"H": int(h), "original_O": orig_o,
                     "nearest_O": near_o, "nearest_O_distance_A": near_d}
            for tag, oi in [("original", orig_o), ("nearest", near_o)]:
                entry[f"bond_{tag}"] = {
                    "initial_A": bond_len(q[h], q[oi], q_cell),
                    "proposal_A": bond_len(
                        q[h] + out["proposal_displacements"][h].numpy(),
                        q[oi] + out["proposal_displacements"][oi].numpy(), q_cell),
                    "final_A": bond_len(
                        q[h] + out["displacements"][h].numpy(),
                        q[oi] + out["displacements"][oi].numpy(), q_cell),
                    "true_A": bond_len(
                        q[h] + g.displacements[h].numpy(),
                        q[oi] + g.displacements[oi].numpy(), q_cell),
                }
            for label, dq, v in [
                ("proposal", out["proposal_displacements"], out["proposal_velocities"]),
                ("final", out["displacements"], out["velocities"]),
            ]:
                rel_q = dq[h] - dq[orig_o]
                rel_v = v[h] - v[orig_o]
                true_q = g.displacements[h] - g.displacements[orig_o]
                true_v = g.update_velocities[h] - g.update_velocities[orig_o]
                entry[label] = {
                    "relative_dq_original_O": summarize(rel_q.numpy()),
                    "relative_dv_original_O": summarize(rel_v.numpy()),
                    "relative_dq_error_original_O": summarize((rel_q - true_q).numpy()),
                    "relative_dv_error_original_O": summarize((rel_v - true_v).numpy()),
                    "correction_dq_H": summarize(
                        out["correction_displacements"][h].numpy()),
                    "correction_dv_H": summarize(
                        out["correction_velocities"][h].numpy()),
                }
            # relation diagnostics for the original O-H edge and the new edge
            src, dst = g.edge_index.flip(0)
            for tag, (a, b) in [("orig", (orig_o, int(h))), ("new", (near_o, int(h)))]:
                if len(captured) < 2:
                    continue
                mask = (((src == a) & (dst == b)) | ((src == b) & (dst == a)))
                pos = torch.where(mask)[0]
                if pos.numel() == 0:
                    entry[f"relation_{tag}"] = None
                    continue
                j = int(pos[0])
                cur = captured[0]["output"][0][j]
                fut = captured[1]["output"][0][j]
                entry[f"relation_{tag}"] = {
                    "initial_norm": float(cur.norm()),
                    "future_norm": float(fut.norm()),
                    "delta_norm": float((fut - cur).norm()),
                    "cosine": float(torch.nn.functional.cosine_similarity(
                        cur[None], fut[None]).item()),
                    "initial_r": float(captured[0]["inputs"][0][j].norm()),
                    "future_r": float(captured[1]["inputs"][2][j].norm()),
                }
            row["atoms"].append(entry)
        records.append(row)

    handle.remove()

    # Normal VAL0 trajectory frame; same local relative-motion errors.
    normal_atoms = ase.io.read(str(args.normal_frame), index=args.normal_index,
                               format="extxyz")
    normal_dir = Path(tempfile.mkdtemp(prefix="dsrt_normal_"))
    normal_file = normal_dir / "normal.extxyz"
    ase.io.write(str(normal_file), normal_atoms, format="extxyz")
    nds = AtomicGraphDataset(root=str(normal_dir), name="normal",
                             cutoff_radius=6.0, files="normal.extxyz",
                             atom_type_mapper={1: 0, 8: 1})
    ng = nds[0].clone()
    ng.batch = torch.zeros(ng.num_nodes, dtype=torch.long)
    with torch.no_grad():
        nout = model(ng)
    ncell = np.asarray(normal_atoms.cell)
    nedges = local_edge_index(ng.pos, ng.atomic_numbers.reshape(-1),
                              ng.cell, ng.batch, 8, 1, 1.35)
    ni, nj = nedges
    n_pred_q = (nout["displacements"][ni] - nout["displacements"][nj]).numpy()
    n_true_q = (ng.displacements[ni] - ng.displacements[nj]).numpy()
    n_pred_v = (nout["velocities"][ni] - nout["velocities"][nj]).numpy()
    n_true_v = (ng.update_velocities[ni] - ng.update_velocities[nj]).numpy()
    n_err_q = np.linalg.norm(n_pred_q - n_true_q, axis=1)
    n_err_v = np.linalg.norm(n_pred_v - n_true_v, axis=1)
    normal_record = {
        "source": str(args.normal_frame),
        "index": args.normal_index,
        "time_ps": args.normal_index * 5 / 1000.0,
        "local_edges": int(nedges.shape[1]),
        "relative_dq_error_A": {"mean": float(n_err_q.mean()),
                                "p95": float(np.percentile(n_err_q, 95)),
                                "p99": float(np.percentile(n_err_q, 99)),
                                "max": float(n_err_q.max())},
        "relative_dv_error_A_per_fs": {"mean": float(n_err_v.mean()),
                                       "p95": float(np.percentile(n_err_v, 95)),
                                       "p99": float(np.percentile(n_err_v, 99)),
                                       "max": float(n_err_v.max())},
    }
    # TRAIN local relative-motion label distribution.
    train_cfg = dict(cfg)
    train = read_graphs(ROOT.parent / "cache_6p0", "train", train_cfg)
    rq, rv = [], []
    for graph in train[:200]:
        b = torch.zeros(len(graph.pos), dtype=torch.long)
        e = local_edge_index(graph.pos, graph.atomic_numbers.reshape(-1),
                             graph.cell, b, 8, 1, 1.35)
        i, j = e
        rq.append((graph.displacements[i] - graph.displacements[j]).norm(dim=-1))
        rv.append((graph.update_velocities[i] - graph.update_velocities[j]).norm(dim=-1))
    rq = torch.cat(rq).numpy()
    rv = torch.cat(rv).numpy()
    train_record = {
        "n_graphs": 200,
        "relative_dq_norm_A": {"mean": float(rq.mean()),
                               "p95": float(np.percentile(rq, 95)),
                               "p99": float(np.percentile(rq, 99)),
                               "max": float(rq.max())},
        "relative_dv_norm_A_per_fs": {"mean": float(rv.mean()),
                                      "p95": float(np.percentile(rv, 95)),
                                      "p99": float(np.percentile(rv, 99)),
                                      "max": float(rv.max())},
    }
    result = {"transition_frames": records,
              "train_local_distribution": train_record,
              "normal_frame": normal_record}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
