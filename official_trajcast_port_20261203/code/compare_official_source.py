"""Compare corrected rollout observables with the official TrajCast source data.

Source data: reference/trajcast_published_water/source_data/fig4{b,c,d}.csv.
RDF is an equilibrium structural reference. The official MSD is the 3D oxygen
MSD with time in fs and D fitted over 1–10 ps. MSD/VDOS comparisons are
model-to-model under the stated 50 fs CSVR protocol; the paper's water protocol
(3N−3, no angular removal, Gaussian 300 K initial velocities, 50 fs CSVR) is
matched where stated.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path("/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/source_data")
CM_PER_THZ = 33.356


def normalize(x, freq):
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    area = np.trapezoid(x, freq)
    return x / area if area > 0 else x


def spectral_overlap(freq, ref, cand):
    ref = normalize(ref, freq)
    cand = normalize(cand, freq)
    return float(np.trapezoid(np.minimum(ref, cand), freq))


def rdf_compare(candidate, method):
    source = pd.read_csv(SRC / "fig4d_rdf.csv")
    source = source[source.method == method]
    out = {}
    for pair in ["O-O", "O-H", "H-H"]:
        src_pair = "H-O" if pair == "O-H" else pair
        d = source[source.pair == src_pair].sort_values("distance")
        rr = d.distance.values
        rg = d.g.values
        r = np.asarray(candidate[pair]["r_A"])
        g = np.asarray(candidate[pair]["g"])
        mask = (rr >= 1.2) & (rr <= rr.max())
        gi = np.interp(rr, r, g)
        out[pair] = {
            "rmse": float(np.sqrt(np.mean((gi[mask] - rg[mask]) ** 2))),
            "max_abs": float(np.max(np.abs(gi[mask] - rg[mask]))),
            "n": int(mask.sum()),
        }
    return out


def vdos_compare(candidate, method):
    source = pd.read_csv(SRC / "fig4b_vdos.csv")
    source = source[source.method == method]
    out = {}
    for name, z in [("H", 1), ("O", 8)]:
        d = source[source["atomic number"] == z].sort_values("freq")
        f_cm = d.freq.values
        intensity = d.intensity.values
        f_thz = np.asarray(candidate[name]["frequency_thz"])
        cand = np.asarray(candidate[name]["intensity"])
        out[name] = {
            "spectral_overlap": spectral_overlap(f_cm, intensity, np.interp(f_cm, f_thz * CM_PER_THZ, cand)),
            "source_peak_cm1": float(f_cm[np.argmax(intensity)]),
            "candidate_peak_cm1": float((f_thz * CM_PER_THZ)[np.argmax(cand)]),
            "n_source": int(len(f_cm)),
        }
    return out


def msd_compare(candidate, method):
    source = pd.read_csv(SRC / "fig4c_msd.csv")
    source = source[source.method == method].sort_values("time")
    t = source.time.values / 1000.0  # fs -> ps
    y = source.msd.values
    out = {}
    for key in ["oxygen_msd", "com_msd"]:
        ct = np.asarray(candidate[key]["time_ps"])
        cy = np.asarray(candidate[key]["msd_A2"])
        mask = (ct >= 0) & (ct <= t.max())
        ci = np.interp(t, ct, cy)
        fit_mask = (t >= 1) & (t <= 10)
        src_d = np.polyfit(t[fit_mask], y[fit_mask], 1)[0] / 6
        cand_d = np.polyfit(t[fit_mask], ci[fit_mask], 1)[0] / 6
        out[key] = {
            "source_D_1_10ps_A2_per_ps": float(src_d),
            "candidate_D_1_10ps_A2_per_ps": float(cand_d),
            "ratio_candidate_over_source": float(cand_d / src_d),
            "msd_rmse_A2_0_10ps": float(np.sqrt(np.mean((ci - y) ** 2))),
            "msd_at_5ps": {"source": float(y[np.argmin(abs(t - 5))]),
                           "candidate": float(ci[np.argmin(abs(t - 5))])},
            "msd_at_10ps": {"source": float(y[np.argmin(abs(t - 10))]),
                            "candidate": float(ci[np.argmin(abs(t - 10))])},
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.analysis.read_text())
    result = {
        "label": args.label,
        "analysis": str(args.analysis),
        "source_data": {
            "rdf": "fig4d_rdf.csv",
            "vdos": "fig4b_vdos.csv",
            "msd": "fig4c_msd.csv",
            "note": "official source data; 3D oxygen MSD, time in fs, D fit 1-10 ps",
        },
        "rdf_vs_md": rdf_compare(data["rdf"]["production"], "md"),
        "rdf_vs_tc": rdf_compare(data["rdf"]["production"], "tc"),
        "vdos_vs_md": vdos_compare(data["vdos"], "md"),
        "vdos_vs_tc": vdos_compare(data["vdos"], "tc"),
        "msd_vs_md": msd_compare(data, "md"),
        "msd_vs_tc": msd_compare(data, "tc"),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
