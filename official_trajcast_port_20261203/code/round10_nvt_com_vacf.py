"""Molecular-COM and oxygen VACF for 50 ps Round-10 NVT stage runs."""
import json
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
from analyze_collective_dynamics_v2 import sample_extxyz

def acf(x, dt):
    x = x - x.mean(axis=0, keepdims=True)
    T = x.shape[0]
    nfft = 1 << (2 * T - 1).bit_length()
    fx = np.fft.rfft(x, n=nfft, axis=0)
    ac = np.fft.irfft(fx * np.conj(fx), n=nfft, axis=0)[:T]
    ac = ac / np.arange(T, 0, -1)[:, None, None]
    m = ac.mean(axis=(1, 2))
    return m / m[0], np.arange(T) * dt

def main():
    out = {}
    masses = np.tile(np.array([15.999, 1.008, 1.008]), 64)
    for seed in ("original", "independent"):
        for stage in ("epoch20", "epoch40", "epoch60", "best"):
            p = ROOT / f"results/round10_training_seed_nvt/{seed}_{stage}_val0_50ps/trajectory.extxyz"
            if not p.exists():
                continue
            q, v, cell, mask, dt = sample_extxyz(p, stride=20, dt_ps=0.005,
                                                 species_Z=8)
            T, N, _ = v.shape
            vv = v.astype(np.float64).reshape(T, N // 3, 3, 3)
            m = masses.reshape(N // 3, 3)
            vcom = (vv * m[None, :, :, None]).sum(axis=2) / m.sum(1)[None, :, None]
            ac_c, lag = acf(vcom, dt)
            ac_o, _ = acf(v[:, mask, :].astype(np.float64), dt)
            def stats(ac):
                mask1 = lag <= 1.0
                integ = float(np.trapezoid(ac[mask1], lag[mask1]))
                neg = np.where(ac[1:] < 0)[0]
                zero = float(lag[neg[0] + 1]) if len(neg) else None
                vals = {str(l): float(ac[min(int(round(l / dt)), len(ac) - 1)])
                        for l in (0.0, 0.1, 0.2, 0.5, 1.0, 2.0)}
                return {"integral_0_1ps_ps": integ, "first_zero_ps": zero,
                        "values": vals}
            key = f"{seed}_{stage}"
            out[key] = {"com_vacf": stats(ac_c), "oxygen_vacf": stats(ac_o),
                        "dt_ps": dt, "frames": int(T)}
            print(key, out[key], flush=True)
    (ROOT / "ROUND10_NVT_VACF.json").write_text(json.dumps(out, indent=2) + "\n")

if __name__ == "__main__":
    main()
