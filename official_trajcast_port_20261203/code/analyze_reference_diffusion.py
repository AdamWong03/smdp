"""Compute Water reference diffusion from a streaming LAMMPS dump."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analyze_reference_md import read_dump_stream  # noqa: E402
from analysis_v2 import fit_diffusion, block_diffusion, msd_3d, minimum_image, unwrap_trajectory  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--integration-fs", type=float, default=0.5)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    frames = read_dump_stream(args.dump)
    first = next(frames)
    z = np.where(first["type"] == 1, 8, 1)
    masses = np.where(z == 8, 15.9994, 1.008)
    mol = np.repeat(np.arange(len(z) // 3), 3)
    o = z == 8
    n_mol = len(z) // 3
    o_list, com_list = [], []
    dt_fs = None
    n = 0
    prev_step = None
    cell = first["cell"]
    for frame in frames:
        step = frame["step"]
        if prev_step is not None:
            ds = step - prev_step
            if dt_fs is None:
                dt_fs = ds * args.integration_fs
        prev_step = step
        pos = frame["pos_unwrapped"]
        if pos is None:
            pos = frame["pos"]
        o_list.append(pos[o].astype(np.float32))
        # Make each molecule whole relative to its O with periodic MIC, then
        # compute its mass-weighted COM.
        q = pos.reshape(n_mol, 3, 3)
        oo = q[:, 0, :]
        hh = q[:, 1:3, :] - oo[:, None, :]
        hh = minimum_image(hh.reshape(-1, 3), cell).reshape(hh.shape)
        q_whole = np.concatenate([oo[:, None, :], oo[:, None, :] + hh], axis=1)
        mr = masses.reshape(n_mol, 3)
        com = np.einsum("mi,mij->mj", mr, q_whole) / mr.sum(axis=1, keepdims=True)
        com_list.append(com.astype(np.float32))
        n += 1
    o_arr = np.asarray(o_list, dtype=np.float64)
    com_arr = np.asarray(com_list, dtype=np.float64)
    result = {
        "frames": n,
        "frame_dt_fs": float(dt_fs),
        "duration_ps": float((n - 1) * dt_fs / 1000.0),
    }
    intervals = [(50, 400), (100, 400), (200, 1000), (500, 2000)]
    for name, series in [("oxygen", o_arr), ("com", com_arr)]:
        if first.get("pos_unwrapped") is None:
            series = unwrap_trajectory(series, cell)
        msd = msd_3d(series)
        fits = fit_diffusion(msd, dt_fs, intervals)
        blocks = block_diffusion(series, None, dt_fs, 100.0, 10, 90)
        result[name] = {
            "msd_end_A2": float(msd[-1]),
            "fits": fits,
            "blocks": blocks,
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "frames": n, "duration_ps": result["duration_ps"],
        "oxygen": result["oxygen"]["fits"],
        "blocks": result["oxygen"]["blocks"],
    }, indent=2))


if __name__ == "__main__":
    main()
