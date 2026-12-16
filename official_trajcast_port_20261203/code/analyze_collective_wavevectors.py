"""Fixed-physical-wavevector density/velocity correlations across cell sizes.

Shared physical wavevectors are selected from the training-cell reciprocal
modes (therefore present in both primitive and 2x2x2 reciprocal lattices).
The same species-density definition is used for original-size Reference MD,
supercell Reference MD, and model rollouts.
"""

import itertools
import json
import math
import sys
from pathlib import Path

import ase.io
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SG = ROOT / "size_generalization"
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
from analyze_reference_md import read_dump_stream  # noqa: E402
from spectral_fixed_physical_utils import load_spectral_spec  # noqa: E402

KB = 8.617333262e-5


def wrap(pos, cell):
    frac = pos @ np.linalg.inv(cell)
    return (frac - np.floor(frac)) @ cell


def shared_wavevectors(system, n_k=3):
    spec = load_spectral_spec(system)
    cell = np.asarray(spec["training_cell_A"], dtype=float)
    recip = 2 * math.pi * np.linalg.inv(cell).T
    # integer vectors with |k| <= cutoff, canonicalised modulo ±
    cut = spec["physical_cutoff_Ainv"]
    lattice = cell
    bounds = [int(math.ceil(cut * np.linalg.norm(lattice[i]) /
                             (2 * math.pi) + 1e-9)) for i in range(3)]
    candidates = []
    for n in itertools.product(*[range(-b, b + 1) for b in bounds]):
        if n == (0, 0, 0):
            continue
        nz = next(x for x in n if x != 0)
        if nz < 0:
            continue
        k = np.asarray(n, float) @ recip
        mag = float(np.linalg.norm(k))
        if mag <= cut + 1e-6:
            candidates.append((mag, n, k))
    candidates.sort(key=lambda x: (round(x[0], 8), x[1]))
    # Pick one representative from each distinct |k| shell.
    out, used_shells = [], []
    for mag, n, k in candidates:
        key = round(mag, 6)
        if any(abs(key - u) < 1e-5 for u in used_shells):
            continue
        used_shells.append(key)
        out.append(k)
        if len(out) >= n_k:
            break
    return out


def corr_from_positions(q, cell, kvecs, species_mask, v=None):
    q = np.asarray(q, dtype=float)
    q_sel = q[:, species_mask, :]
    n_t = len(q_sel)
    results = []
    for k in kvecs:
        phase = np.exp(1j * (q_sel @ k))  # [T,N]
        rho = phase.sum(axis=1)
        if v is not None:
            v_sel = np.asarray(v, dtype=float)[:, species_mask, :]
            J = (v_sel * phase[:, :, None]).sum(axis=1)  # [T,3]
        else:
            J = None
        max_lag = min(20, n_t - 2)
        F = []
        C = []
        for lag in range(max_lag + 1):
            prod = np.conj(rho[:n_t - lag]) * rho[lag:]
            F.append(float(np.real(prod.mean()) /
                           max(np.mean(np.abs(rho) ** 2), 1e-30)))
            if J is not None:
                jp = np.conj(J[:n_t - lag]) * J[lag:]
                C.append(float(np.real(jp.sum(axis=1).mean()) /
                               max(np.mean(np.sum(np.abs(J) ** 2, axis=1)),
                                   1e-30)))
        results.append({"k_Ainv": k.tolist(),
                        "k_norm_Ainv": float(np.linalg.norm(k)),
                        "F_k_t": F,
                        "J_k_t": C if J is not None else None})
    return results


def read_dump_sample(path, stride, max_frames, system):
    """Read wrapped positions and velocities in Å/Å/fs up to max_frames."""
    q, v = [], []
    for i, fr in enumerate(read_dump_stream(path)):
        if i % stride != 0:
            continue
        pos = fr["pos_unwrapped"]
        if pos is None:
            pos = fr["pos"]
        q.append(wrap(pos, fr["cell"]))
        if fr["vel"] is not None:
            v.append(fr["vel"] * (1.0 if system == "water" else 1.0e-3))
        if max_frames and len(q) >= max_frames:
            break
    z = np.where(fr["type"] == (1 if system == "water" else 1), 1, 0)
    # species: Water O (type1), Quartz Si (type1)
    mask = fr["type"] == 1
    return np.asarray(q), np.asarray(v) if v else None, fr["cell"], mask


def read_extxyz_sample(path, stride, max_frames, species_Z):
    q, v = [], []
    z = None
    cell = None
    for i, a in enumerate(ase.io.iread(str(path), index=':', format='extxyz')):
        if i % stride != 0:
            continue
        if z is None:
            z = a.get_atomic_numbers()
            cell = np.asarray(a.cell, dtype=float)
        q.append(wrap(a.positions, cell))
        v.append(np.asarray(a.arrays["velocities"], dtype=float))
        if max_frames and len(q) >= max_frames:
            break
    return np.asarray(q), np.asarray(v), cell, z == species_Z


def main():
    out = {"wavevectors": {}, "reference": {}, "models": {}}
    for system, species_Z, dt_ms in (("water", 8, 5.0),
                                     ("quartz", 14, 30.0)):
        kvecs = shared_wavevectors(system, 3)
        out["wavevectors"][system] = [k.tolist() for k in kvecs]
        print(system, "shared k", [np.linalg.norm(k) for k in kvecs], flush=True)
        # Reference primitive and supercell, sampled at 0.1 ps, 50 ps Water /
        # 20 ps Quartz.
        if system == "water":
            # primitive long NVT: dump stride 10 steps = 5 fs; sample every 20
            # frames = 0.1 ps; 50 ps = 501 samples.
            q, v, cell, mask = read_dump_sample(
                ROOT / "reference_md/traj.water.nvt_2p5ns", 20, 501, system)
            dt_ps = 0.1
            prim = corr_from_positions(q, cell, kvecs, mask, v)
            # supercell: dump stride 200*0.5fs = 0.1 ps -> every frame, 501
            q, v, cell, mask = read_dump_sample(
                SG / "traj.super.water.long.dump", 1, 501, system)
            sup = corr_from_positions(q, cell, kvecs, mask, v)
            # short rollouts / medium rollouts
        else:
            q, v, cell, mask = read_dump_sample(
                ROOT / "reference_md/traj.quartz.short", 1, 201, system)
            prim = corr_from_positions(q, cell, kvecs, mask, v)
            q, v, cell, mask = read_dump_sample(
                SG / "traj.super.quartz.long.dump", 1, 201, system)
            sup = corr_from_positions(q, cell, kvecs, mask, v)
            dt_ps = 0.1
        out["reference"][system] = {
            "dt_ps": dt_ps, "kvecs_Ainv": [k.tolist() for k in kvecs],
            "primitive": prim, "supercell": sup}
        print(system, "reference done", flush=True)
        # Reference summary at lag grid points (interpolate)
        ref_lags = [0.2, 0.5, 1.0, 2.0]
        sref = {}
        for label, data in (("primitive", prim), ("supercell", sup)):
            sref[label] = []
            for item in data:
                F = np.asarray(item["F_k_t"])
                C = np.asarray(item["J_k_t"]) if item["J_k_t"] else None
                lags = np.arange(len(F)) * dt_ps
                sref[label].append({
                    "k_norm_Ainv": item["k_norm_Ainv"],
                    "F": {str(l): float(np.interp(l, lags, F))
                          for l in ref_lags if l <= lags[-1]},
                    "J": ({str(l): float(np.interp(l, lags, C))
                           for l in ref_lags if l <= lags[-1]}
                          if C is not None else None),
                })
        out["reference"][system]["summary"] = sref
        for label, data in (("primitive", prim), ("supercell", sup)):
            tlags = np.arange(len(data[0]["F_k_t"])) * dt_ps
            meanF = np.mean([np.asarray(x["F_k_t"]) for x in data], axis=0)
            meanJ = np.mean([np.asarray(x["J_k_t"]) for x in data], axis=0)
            sref[label + "_mean"] = {
                "F": {str(l): float(np.interp(l, tlags, meanF))
                      for l in ref_lags if l <= tlags[-1]},
                "J": {str(l): float(np.interp(l, tlags, meanJ))
                      for l in ref_lags if l <= tlags[-1]},
            }
        out["reference"][system]["summary"] = sref

        # Model trajectories: short rollouts and medium rollouts if present.
        models = {}
        for variant in ("A", "orig_B", "fixed_B", "orig_C", "fixed_C"):
            folder = {"A": "A", "orig_B": "B", "orig_C": "C",
                      "fixed_B": "fixed_B", "fixed_C": "fixed_C"}[variant]
            paths = [
                ("short", SG / f"rollout_{system}_{folder}/trajectory.extxyz"),
                ("medium", Path(f"/dev/shm/medium_{system}_{variant}/trajectory.extxyz")),
            ]
            for kind, path in paths:
                if not path.exists():
                    continue
                if kind == "medium":
                    log = ROOT / f"logs/medium_{system}_{variant}.log"
                    if not log.exists() or "completed" not in log.read_text(
                            errors="ignore")[-500:]:
                        continue
                stride = max(1, int(round((0.1 / (dt_ms / 1000.0)))))
                q, v, cell, mask = read_extxyz_sample(
                    path, stride, 0, species_Z)
                if len(q) < 10:
                    continue
                res = corr_from_positions(q, cell, kvecs, mask, v)
                # cap lags to trajectory overlap and linear interp summary
                lags = np.arange(len(res[0]["F_k_t"])) * stride * dt_ms / 1000.0
                summary = []
                for item in res:
                    F = np.asarray(item["F_k_t"])
                    C = np.asarray(item["J_k_t"]) if item["J_k_t"] else None
                    summary.append({
                        "k_norm_Ainv": item["k_norm_Ainv"],
                        "F": {str(l): float(np.interp(l, lags, F))
                              for l in ref_lags if l <= lags[-1]},
                        "J": ({str(l): float(np.interp(l, lags, C))
                               for l in ref_lags if l <= lags[-1]}
                              if C is not None else None),
                    })
                meanF = np.mean([np.asarray(x["F_k_t"]) for x in res], axis=0)
                meanJ = np.mean([np.asarray(x["J_k_t"]) for x in res], axis=0)
                models.setdefault(variant, {})[kind] = {
                    "frames_sampled": int(len(q)),
                    "dt_ps": stride * dt_ms / 1000.0,
                    "summary": summary,
                    "mean_F": {str(l): float(np.interp(l, lags, meanF))
                               for l in ref_lags if l <= lags[-1]},
                    "mean_J": {str(l): float(np.interp(l, lags, meanJ))
                               for l in ref_lags if l <= lags[-1]},
                }
        out["models"][system] = models
    (SG / "collective_wavevectors.json").write_text(
        json.dumps(out, indent=2) + "\n")
    # Markdown summary
    lines = ["# COLLECTIVE_WAVEVECTOR_RESULTS", "",
             "Density/velocity correlations at shared physical wavevectors "
             "(training-cell reciprocal modes present in both primitive and "
             "2x2x2 cells). Species density: Water O, Quartz Si. Reference "
             "windowing: Water 50 ps at 0.1 ps sampling (primitive NVT vs "
             "supercell NVT); Quartz 20 ps at 0.1 ps (primitive candidate "
             "NVT vs supercell candidate NVT).", ""]
    for system in ("water", "quartz"):
        ks = [round(float(np.linalg.norm(np.array(k))), 4)
              for k in out["wavevectors"][system]]
        lines += [f"## {system.capitalize()} shared |k| (Å⁻¹): {ks}", ""]
        for label in ("primitive", "supercell"):
            sg = out["reference"][system]["summary"][label]
            vals = []
            for item in sg:
                f = item["F"]
                j = item["J"]
                vals.append(
                    f"k={item['k_norm_Ainv']:.3f}: "
                    + ", ".join(f"F({l}ps)={f[str(l)]:.3f}" for l in
                                (0.2, 0.5, 1.0, 2.0) if str(l) in f)
                    + ("; " + ", ".join(f"J({l}ps)={j[str(l)]:.3f}" for l in
                                        (0.2, 0.5, 1.0, 2.0) if str(l) in j)
                       if j else ""))
            lines.append(f"- Reference {label}: " + " | ".join(vals))
        for label in ("primitive_mean", "supercell_mean"):
            m = out["reference"][system]["summary"].get(label)
            if m:
                lines.append(
                    f"- Reference {label}: " + ", ".join(
                        f"F({l}ps)={m['F'][str(l)]:.3f}"
                        for l in (0.2, 0.5, 1.0, 2.0) if str(l) in m["F"])
                    + "; " + ", ".join(
                        f"J({l}ps)={m['J'][str(l)]:.3f}"
                        for l in (0.2, 0.5, 1.0, 2.0) if str(l) in m["J"]))
        for variant, kinds in out["models"][system].items():
            for kind, data in kinds.items():
                sm = data["summary"]
                vals = []
                for item in sm:
                    f = item["F"]
                    vals.append(f"k={item['k_norm_Ainv']:.3f}: " +
                                ", ".join(f"F({l}ps)={f[str(l)]:.3f}"
                                          for l in (0.2, 0.5, 1.0, 2.0)
                                          if str(l) in f))
                mf = data.get("mean_F", {})
                mj = data.get("mean_J", {})
                lines.append(
                    f"- {variant} {kind} ({data['frames_sampled']} frames, "
                    f"dt {data['dt_ps']:.3f} ps), k-mean: " + ", ".join(
                        f"F({l}ps)={mf[str(l)]:.3f}"
                        for l in (0.2, 0.5, 1.0, 2.0) if str(l) in mf)
                    + "; " + ", ".join(
                        f"J({l}ps)={mj[str(l)]:.3f}"
                        for l in (0.2, 0.5, 1.0, 2.0) if str(l) in mj)
                    + " || per-k: " + " | ".join(vals))
        lines.append("")
    (ROOT / "COLLECTIVE_WAVEVECTOR_RESULTS.md").write_text(
        "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
