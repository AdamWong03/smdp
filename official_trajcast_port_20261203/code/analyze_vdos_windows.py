"""Multiple contiguous VDOS/VACF windows across a long Water trajectory."""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from physics.metrics import reference_vdos, velocity_autocorrelation_fft  # noqa: E402

SRC = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/source_data")
CM_PER_THZ = 33.356


def normalize(x, freq):
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    area = np.trapezoid(x, freq)
    return x / area if area > 0 else x


def overlap(freq, ref, cand):
    return float(np.trapezoid(np.minimum(normalize(ref, freq),
                                         normalize(cand, freq)), freq))


def source_vdos(method):
    d = pd.read_csv(SRC / "fig4b_vdos.csv")
    d = d[d.method == method]
    out = {}
    for name, z in [("H", 1), ("O", 8)]:
        x = d[d["atomic number"] == z].sort_values("freq")
        out[name] = (x.freq.values, x.intensity.values)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trajectory", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dt-fs", type=float, default=5.0)
    p.add_argument("--thermalization-frames", type=int, default=50000)
    p.add_argument("--window-frames", type=int, default=20000)
    p.add_argument("--stride-frames", type=int, default=20000)
    args = p.parse_args()

    src_md = source_vdos("md")
    src_tc = source_vdos("tc")
    windows = []
    buf = []
    frame = -1
    for file_index, path in enumerate(args.trajectory):
        for i, atoms in enumerate(ase.io.iread(str(path), index=":", format="extxyz")):
            if file_index > 0 and i == 0:
                continue
            frame += 1
            if frame < args.thermalization_frames:
                continue
            buf.append(np.asarray(atoms.arrays["velocities"], dtype=np.float64))
            if len(buf) == args.window_frames:
                v = np.asarray(buf)
                z = np.asarray(atoms.get_atomic_numbers())
                start = frame - len(buf) + 1
                entry = {"start_ps": float(start * args.dt_fs / 1000.0),
                         "stop_ps": float((frame + 1) * args.dt_fs / 1000.0)}
                vacf = velocity_autocorrelation_fft(v)
                lag_ps = np.arange(len(vacf)) * args.dt_fs / 1000.0
                mask = lag_ps <= 1.0
                entry["vacf_integral_fs"] = float(np.trapezoid(vacf[mask], lag_ps[mask]) * 1000.0)
                for name, mask_z in [("H", z == 1), ("O", z == 8)]:
                    freq, intensity = reference_vdos(v[:, mask_z], args.dt_fs)
                    entry[f"vdos_{name}_vs_md"] = overlap(
                        freq * CM_PER_THZ, src_md[name][1],
                        np.interp(freq * CM_PER_THZ, src_md[name][0], intensity))
                    entry[f"vdos_{name}_vs_tc"] = overlap(
                        freq * CM_PER_THZ, src_tc[name][1],
                        np.interp(freq * CM_PER_THZ, src_tc[name][0], intensity))
                windows.append(entry)
                buf = []
    result = {"trajectory": str(args.trajectory),
              "thermalization_frames": args.thermalization_frames,
              "window_frames": args.window_frames,
              "stride_frames": args.stride_frames,
              "n_windows": len(windows),
              "windows": windows}
    for key in ["vacf_integral_fs", "vdos_H_vs_md", "vdos_O_vs_md",
                "vdos_H_vs_tc", "vdos_O_vs_tc"]:
        vals = [w[key] for w in windows]
        result[f"{key}_summary"] = {
            "mean": float(np.mean(vals)), "std": float(np.std(vals)),
            "min": float(np.min(vals)), "max": float(np.max(vals))}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result[f"n_windows"]), flush=True)


if __name__ == "__main__":
    main()
