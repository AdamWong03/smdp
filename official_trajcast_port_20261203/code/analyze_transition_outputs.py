"""Compare proposal, collective and refinement outputs across the VAL600 transition."""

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
from trajcast.data.dataset import AtomicGraphDataset  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--times-ps", default="1500,1600,1700,1750,1800,1803,1806,1820,1900,2000")
    args = p.parse_args()

    times = [float(x) for x in args.times_ps.split(",")]
    wanted = {int(round(t / 0.005)) for t in times}
    selected = {}
    for i, atoms in enumerate(ase.io.iread(str(args.trajectory), index="::1",
                                           format="extxyz")):
        if i in wanted:
            selected[i] = atoms
        if i > max(wanted):
            break

    tmp = Path(tempfile.mkdtemp(prefix="dsrt_transition_"))
    frames = tmp / "frames.extxyz"
    for i in sorted(selected):
        ase.io.write(str(frames), selected[i], format="extxyz", append=frames.exists())

    ds = AtomicGraphDataset(
        root=str(tmp), name="frames", cutoff_radius=6.0, files="frames.extxyz",
        atom_type_mapper={1: 0, 8: 1})
    payload = _ORIGINAL_LOAD(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=cfg["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    model = model.float().eval()

    collective_norms = []

    def hook(_module, _inputs, output):
        ds_, dv_ = output
        collective_norms.append((float(ds_.norm()), float(dv_.norm())))

    model.collective.register_forward_hook(hook)
    records = []
    for j, time_ps in enumerate(times):
        g = ds[j].clone()
        g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
        with torch.no_grad():
            out = model(g)
        row = {
            "time_ps": time_ps,
            "proposal_disp_norm": float(out["proposal_displacements"].norm()),
            "proposal_vel_norm": float(out["proposal_velocities"].norm()),
            "correction_disp_norm": float(out["correction_displacements"].norm()),
            "correction_vel_norm": float(out["correction_velocities"].norm()),
            "final_disp_norm": float(out["displacements"].norm()),
            "final_vel_norm": float(out["velocities"].norm()),
            "collective_ds_norm": collective_norms[-1][0],
            "collective_dv_norm": collective_norms[-1][1],
        }
        records.append(row)
    args.output.write_text(json.dumps(records, indent=2) + "\n")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
