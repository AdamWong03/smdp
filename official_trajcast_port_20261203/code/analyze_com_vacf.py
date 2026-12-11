"""Molecular COM VACF and Green-Kubo diffusion from a long Water trajectory."""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np

sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--dt-fs", type=float, default=5.0)
    p.add_argument("--thermalization-frames", type=int, default=50000)
    args = p.parse_args()
    masses = None
    mol = None
    vcom = []
    frame = -1
    for file_index, path in enumerate(args.trajectory):
        for i, atoms in enumerate(ase.io.iread(str(path), index=":", format="extxyz")):
            if file_index > 0 and i == 0:
                continue
            frame += 1
            if frame < args.thermalization_frames:
                continue
            if frame % args.stride:
                continue
            if masses is None:
                masses = atoms.get_masses()
                mol = np.repeat(np.arange(len(masses) // 3), 3)
            vel = np.asarray(atoms.arrays["velocities"], dtype=np.float64)
            v = np.zeros((len(masses) // 3, 3))
            for m in range(len(v)):
                mask = mol == m
                v[m] = (masses[mask, None] * vel[mask]).sum(0) / masses[mask].sum()
            vcom.append(v)
    vcom = np.asarray(vcom)
    # remove per-frame COM drift
    vcom = vcom - vcom.mean(1, keepdims=True)
    n = len(vcom)
    nfft = 1 << (2 * n - 2).bit_length()
    spec = np.fft.rfft(vcom, n=nfft, axis=0)
    acf = np.fft.irfft(spec * spec.conj(), n=nfft, axis=0)[:n]
    acf = acf.mean(axis=1)  # [T,3]
    acf = acf.mean(axis=1)  # scalar, 3D average
    acf = acf / acf[0]
    dt_ps = args.dt_fs * args.stride / 1000.0
    lag_ps = np.arange(n) * dt_ps
    # Green-Kubo: D = (1/3) integral <v(0).v(t)> dt
    msd_d = None
    var = float(np.mean(np.sum(vcom ** 2, axis=-1)))
    # integral to 1 ps and 2 ps
    out = {"n_frames": int(n), "stride_fs": args.dt_fs * args.stride,
           "velocity_variance_A2_per_fs2": var,
           "velocity_variance_A2_per_ps2": var * 1e6,
           "vacf": {"lag_ps": lag_ps[:int(2.0 / dt_ps) + 1].tolist(),
                    "value": acf[:int(2.0 / dt_ps) + 1].tolist()}}
    for cutoff in [0.5, 1.0, 2.0]:
        mask = lag_ps <= cutoff
        integral = np.trapezoid(acf[mask], lag_ps[mask])
        out[f"green_kubo_D_{cutoff}ps"] = float(integral * var * 1e6 / 3.0)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "vacf"}, indent=2))


if __name__ == "__main__":
    main()
