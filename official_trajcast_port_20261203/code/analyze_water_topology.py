"""Fixed-rule O-H topology audit for long Water rollouts.

Screens every ``--stride`` frames, then refines the first sustained exchange
window at native 5 fs resolution.  Fixed rule:

* an H is *exchanged* at a frame when its distance to the oxygen it was
  originally grouped with exceeds 1.3 A, a different oxygen lies within
  1.3 A, and that different oxygen is the nearest one;
* an exchange is *sustained* when the condition holds for at least
  ``--sustain-samples`` consecutive screened samples (default 2, i.e. 0.2 ps
  at the default 0.1 ps stride);
* the first sustained exchange time is refined around the screened onset at
  native 5 fs with the same rule and a 0.1 ps sustain window.

Also records per-molecule abnormal fractions (any original O-H > 1.3 A) and
consolidated H-transfer events (partner changes persisting >= 1 ps).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import ase.io
import numpy as np

BOND_CUT = 1.3


def mic(vec, cell):
    frac = vec @ np.linalg.inv(cell)
    frac -= np.rint(frac)
    return frac @ cell


class FrameAudit:
    def __init__(self, z, cell):
        self.z = z
        self.cell = np.asarray(cell, dtype=np.float64)
        self.h = np.where(z == 1)[0]
        self.o = np.where(z == 8)[0]
        self.assigned_o = 3 * (self.h // 3)
        self.n_mol = len(self.assigned_o)
        # map global O index -> position in self.o
        self.o_pos = {int(v): i for i, v in enumerate(self.o)}

    def __call__(self, q):
        q = np.asarray(q, dtype=np.float64)
        d_assigned = np.linalg.norm(
            mic((q[self.h] - q[self.assigned_o]).reshape(-1, 3), self.cell), axis=1)
        dist = np.linalg.norm(
            mic((q[self.o][None, :, :] - q[self.h][:, None, :]).reshape(-1, 3),
                self.cell).reshape(len(self.h), len(self.o), 3), axis=-1)
        nearest_pos = dist.argmin(axis=1)
        nearest_dist = dist[np.arange(len(self.h)), nearest_pos]
        nearest_o = self.o[nearest_pos]
        exchanged = ((d_assigned > BOND_CUT) &
                     (nearest_dist < BOND_CUT) &
                     (nearest_o != self.assigned_o))
        abnormal_mol = np.zeros(self.n_mol, dtype=bool)
        abnormal_mol[self.h // 3] = d_assigned > BOND_CUT
        partner = np.where(nearest_dist < BOND_CUT, nearest_o, self.assigned_o)
        return {
            "exchanged": exchanged,
            "partner": partner,
            "abnormal_fraction": float(abnormal_mol.mean()),
            "broken_bonds": int((d_assigned > BOND_CUT).sum()),
            "max_assigned_OH": float(d_assigned.max()),
        }


def scan(path, stride, limit_frames=0):
    z = None
    cell = None
    audit = None
    records = []
    index = 0
    for atoms in ase.io.iread(str(path), index=f"::{stride}", format="extxyz"):
        if audit is None:
            z = atoms.get_atomic_numbers()
            cell = np.asarray(atoms.cell)
            audit = FrameAudit(z, cell)
        records.append(audit(atoms.positions))
        index += 1
        if limit_frames and index >= limit_frames:
            break
    return z, cell, records


def refine(path, start_frame, stop_frame):
    z = None
    audit = None
    rows = []
    idxs = []
    for i, atoms in enumerate(ase.io.iread(str(path),
                                           index=f"{start_frame}:{stop_frame}",
                                           format="extxyz")):
        if audit is None:
            z = atoms.get_atomic_numbers()
            audit = FrameAudit(z, np.asarray(atoms.cell))
        rows.append(audit(atoms.positions))
        idxs.append(start_frame + i)
    return idxs, rows


def sustained_onset(idxs, rows, sustain):
    run = 0
    for k, row in enumerate(rows):
        if row["exchanged"].any():
            run += 1
            if run >= sustain:
                return idxs[k - sustain + 1], k - sustain + 1
        else:
            run = 0
    return None, None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=20, help="screen stride in 5 fs frames")
    p.add_argument("--dt-fs", type=float, default=5.0)
    p.add_argument("--sustain-samples", type=int, default=2)
    p.add_argument("--refine-window-ps", type=float, default=3.0)
    p.add_argument("--native-sustain-frames", type=int, default=20)
    args = p.parse_args()

    z, cell, rows = scan(args.trajectory, args.stride)
    audit = FrameAudit(z, cell)
    n = len(rows)
    t_screen = np.arange(n) * args.stride * args.dt_fs / 1000.0

    onset = None
    for k in range(args.sustain_samples - 1, n):
        if all(rows[j]["exchanged"].any()
               for j in range(k - args.sustain_samples + 1, k + 1)):
            onset = k - args.sustain_samples + 1
            break
    first_screen_ps = float(t_screen[onset]) if onset is not None else None

    # Consolidated transfer events: partner changes persisting >= 1 ps.
    frame_dt_ps = args.stride * args.dt_fs / 1000.0
    persist = max(1, int(round(1.0 / frame_dt_ps)))
    events = []
    last_partner = rows[0]["partner"].copy()
    pending = {}
    for k in range(1, n):
        partner = rows[k]["partner"]
        changed = partner != last_partner
        for hi_pos in np.where(changed)[0]:
            pending[int(hi_pos)] = (k, int(last_partner[hi_pos]), int(partner[hi_pos]))
        for hi_pos in list(pending):
            start_k, old_o, new_o = pending[hi_pos]
            if partner[hi_pos] == new_o and k - start_k >= persist:
                events.append({
                    "time_ps": float(t_screen[start_k]),
                    "H": int(audit.h[hi_pos]),
                    "from_O": old_o,
                    "to_O": new_o,
                })
                pending.pop(hi_pos)
            elif partner[hi_pos] != new_o:
                pending.pop(hi_pos)
        last_partner = partner.copy()

    refined = None
    if first_screen_ps is not None:
        half = args.refine_window_ps
        start_frame = max(0, int((first_screen_ps - half) * 1000.0 / args.dt_fs))
        stop_frame = int((first_screen_ps + half) * 1000.0 / args.dt_fs) + 1
        idxs, rrows = refine(args.trajectory, start_frame, stop_frame)
        rf, rk = sustained_onset(idxs, rrows, args.native_sustain_frames)
        if rf is not None:
            row = rrows[rk]
            exchanged_h = np.where(row["exchanged"])[0]
            refined = {
                "frame": int(rf),
                "time_ps": float(rf * args.dt_fs / 1000.0),
                "H": [int(audit.h[j]) for j in exchanged_h],
                "max_assigned_OH_A": row["max_assigned_OH"],
                "abnormal_fraction": row["abnormal_fraction"],
            }

    max_abnormal = max(r["abnormal_fraction"] for r in rows)
    result = {
        "trajectory": str(args.trajectory),
        "stride_frames": args.stride,
        "screen_dt_ps": frame_dt_ps,
        "duration_ps": float(t_screen[-1]) if n else 0.0,
        "n_samples": int(n),
        "first_sustained_exchange_ps_screen": first_screen_ps,
        "refined_first_exchange": refined,
        "max_abnormal_molecule_fraction": float(max_abnormal),
        "max_broken_bonds": int(max(r["broken_bonds"] for r in rows)),
        "max_assigned_OH_A": float(max(r["max_assigned_OH"] for r in rows)),
        "n_transfer_events": int(len(events)),
        "transfer_events": events,
        "abnormal_fraction_series": [r["abnormal_fraction"] for r in rows],
        "time_ps_series": [float(x) for x in t_screen],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps({k: result[k] for k in
                      ["duration_ps", "first_sustained_exchange_ps_screen",
                       "refined_first_exchange", "max_abnormal_molecule_fraction",
                       "max_broken_bonds", "n_transfer_events"]}, indent=2))


if __name__ == "__main__":
    main()
