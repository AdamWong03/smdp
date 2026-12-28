"""Short frozen-weight NVE vs NVT(CSVR) control from the official VAL initial state.

Motivation (post-Round-15 diagnostic 3): check whether differences among frozen
checkpoints are already present in deterministic NVE propagation or only appear
after coupling to the CSVR thermostat / momentum-removal interface.

Protocols (same initial VAL frame 0, same weights, 5 fs step, 5 fs = one DSRT map):
  nve    : no thermostat, no momentum removal (pure deterministic model map + wrap/rebuild)
  nve_pm : no thermostat, official linear (every step) + angular (every 100) removal
  nvt    : CSVR target 300 K Tdamp=50 fs extra_dof=6 + official momentum removal
CPU runs use a single torch RNG stream; the target temperature is constant, so the
CSVR damping/equations are identical to the official GPU protocol (only RNG stream
allocation differs). Per-model RNG is reset to 42 for paired thermostat noise.

No optimizer update, no training, no TEST split.
"""
from __future__ import annotations
import argparse, copy, csv, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import phase_space_diagnostics as PSD
from phase_space_diagnostics import OUT, CONFIG

KB_EV_PER_K = 8.617333262e-5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--protocols", default="nve,nve_pm,nvt")
    ap.add_argument("--only", default=None)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_default_dtype(torch.float32)
    cfg = json.loads(CONFIG.read_text())
    # Imports are deferred until dtype/threads are set; these are the exact
    # production helpers used by the Round-15 rollout runner.
    import round15_rollout as RR
    from trajcast.model.forecast_tools import Temperature, CSVRThermostat, ZeroMomentum
    from trajcast.utils.atomic_computes import wrap_positions_back_to_box_torch
    from physics.water_motion import motion_partition

    device = torch.device("cpu")
    init_graph, atoms = RR.make_initial_graph(args.frame, device, cutoff=6.0)
    init_graph.velocities = init_graph.velocities.float()
    init_graph.pos = init_graph.pos.float()
    n_atoms = init_graph.pos.shape[0]
    z = np.where(np.arange(n_atoms) % 3 == 0, 8, 1)
    masses = np.where(z == 1, 1.008, 15.999).astype(np.float64)
    mol = np.repeat(np.arange(n_atoms // 3), 3)
    cell64 = init_graph.cell.detach().cpu().numpy().astype(np.float64).reshape(3, 3)
    q0 = init_graph.pos.detach().cpu().numpy().astype(np.float64).copy()
    v0 = init_graph.velocities.detach().cpu().numpy().astype(np.float64).copy()
    com0 = (q0 * masses[:, None]).sum(0) / masses.sum()
    q0_rel = q0 - com0
    cutoff = float(init_graph.cutoff_radius) if hasattr(init_graph, "cutoff_radius") else 6.0

    items = PSD.checkpoint_table(cfg)
    items = [it for it in items if it["arm"] in ("B", "T0", "T1", "T2")]
    if args.only:
        wanted = set(args.only.split(","))
        items = [it for it in items if it["id"] in wanted]
    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    rows = []
    series = {}
    t0 = time.time()
    for item in items:
        payload = torch.load(item["path"], map_location="cpu", weights_only=False)
        for protocol in protocols:
            if protocol not in {"nve", "nve_pm", "nvt"}:
                raise ValueError(protocol)
            it0 = time.time()
            model, _ = PSD.load_model_from_payload(payload)
            g = copy.deepcopy(init_graph).to(device)
            torch.manual_seed(args.seed)
            temp = Temperature(units="real", n_atoms=n_atoms, n_extra_dofs=6).to(device)
            thermo = CSVRThermostat(target_temp=300.0, timestep=5.0, damping=50.0,
                                    temperature_handler=temp, n_steps=args.steps).to(device)
            linear = ZeroMomentum({"every": 1, "linear": True, "angular": False}).to(device)
            angular = ZeroMomentum({"every": 1, "linear": False, "angular": True}).to(device)
            state = SimpleNamespace(cpu_state=torch.get_rng_state().clone())
            use_thermo = protocol == "nvt"
            use_pm = protocol in {"nvt", "nve_pm"}
            q_unwrapped = q0.copy()
            v_np = v0.copy()
            field_names = ["translation_eV", "rotation_eV", "internal_eV", "total_KE_eV"]
            arr = {k: np.zeros(args.steps + 1, dtype=np.float64) for k in
                   ["msd_internal_A2", "com_msd_A2", "alpha"] + field_names}
            arr["alpha"][0] = 1.0
            def record(idx):
                mp = motion_partition(q_unwrapped, v_np, cell64, z, masses, mol)
                for k in field_names:
                    arr[k][idx] = float(np.asarray(mp[k]).reshape(-1)[0])
                com = (q_unwrapped * masses[:, None]).sum(0) / masses.sum()
                q_rel = q_unwrapped - com
                arr["msd_internal_A2"][idx] = float(np.mean(np.sum((q_rel - q0_rel) ** 2, axis=1)))
                arr["com_msd_A2"][idx] = float(np.sum((com - com0) ** 2))
            record(0)
            finite = True
            start = time.time()
            with torch.no_grad():
                for step in range(1, args.steps + 1):
                    b = Batch.from_data_list([g])
                    out = model(b)
                    dq = out["displacements"].detach()
                    vn = out["velocities"].detach()
                    if not (bool(torch.isfinite(dq).all()) and bool(torch.isfinite(vn).all())):
                        finite = False
                        break
                    g.pos = wrap_positions_back_to_box_torch(
                        g.pos + dq, g.cell.reshape(3, 3))
                    g.velocities = vn.to(dtype=g.velocities.dtype).clone()
                    if use_thermo:
                        alpha = RR.csr_alpha_for_graph(
                            g, temp, thermo, step, state, device)
                        g.velocities = g.velocities * alpha.to(g.velocities.dtype)
                        arr["alpha"][step] = float(alpha.detach().cpu())
                    if use_pm:
                        g = linear(g)
                        if step % 100 == 0:
                            g = angular(g)
                    g.edge_index, g.shifts = RR.fast_periodic_edges(
                        g.pos, g.cell, cutoff)
                    q_unwrapped += dq.detach().cpu().numpy().astype(np.float64)
                    v_np = g.velocities.detach().cpu().numpy().astype(np.float64)
                    record(step)
            n = args.steps if finite else step
            tot = arr["total_KE_eV"][:n + 1]
            temparr = tot * (2.0 / ((3 * n_atoms - 6) * KB_EV_PER_K))
            summary = {
                "id": item["id"], "arm": item["arm"], "seed": item["seed"],
                "protocol": protocol, "checkpoint": item["relpath"],
                "checkpoint_sha256": item["sha256"],
                "frame": args.frame, "steps": args.steps, "n_completed": int(n),
                "finite": finite, "thermostat": use_thermo, "momentum_removal": use_pm,
                "initial_T_K": float(temparr[0]), "final_T_K": float(temparr[n]),
                "mean_T_K": float(np.mean(temparr[:n + 1])),
                "std_T_K": float(np.std(temparr[:n + 1])),
                "initial_total_KE_eV": float(tot[0]),
                "final_total_KE_eV": float(tot[n]),
                "delta_total_KE_eV": float(tot[n] - tot[0]),
                "relative_delta_total_KE": float((tot[n] - tot[0]) / max(abs(tot[0]), 1e-30)),
                "mean_abs_dev_total_KE_eV": float(np.mean(np.abs(tot[:n + 1] - tot[0]))),
                "max_abs_dev_total_KE_eV": float(np.max(np.abs(tot[:n + 1] - tot[0]))),
                "initial_internal_KE_eV": float(arr["internal_eV"][0]),
                "final_internal_KE_eV": float(arr["internal_eV"][n]),
                "mean_internal_KE_eV": float(np.mean(arr["internal_eV"][:n + 1])),
                "delta_internal_KE_eV": float(arr["internal_eV"][n] - arr["internal_eV"][0]),
                "initial_translation_KE_eV": float(arr["translation_eV"][0]),
                "final_translation_KE_eV": float(arr["translation_eV"][n]),
                "delta_translation_KE_eV": float(arr["translation_eV"][n] - arr["translation_eV"][0]),
                "initial_rotation_KE_eV": float(arr["rotation_eV"][0]),
                "final_rotation_KE_eV": float(arr["rotation_eV"][n]),
                "delta_rotation_KE_eV": float(arr["rotation_eV"][n] - arr["rotation_eV"][0]),
                "final_msd_internal_A2": float(arr["msd_internal_A2"][n]),
                "final_com_msd_A2": float(arr["com_msd_A2"][n]),
                "mean_alpha": float(np.mean(arr["alpha"][1:n + 1])) if use_thermo and n > 0 else None,
                "std_alpha": float(np.std(arr["alpha"][1:n + 1])) if use_thermo and n > 0 else None,
                "elapsed_s": time.time() - it0,
                "wall_s_per_step": (time.time() - start) / max(n, 1),
            }
            rows.append(summary)
            for k, v in arr.items():
                series[f"{item['id']}|{protocol}|{k}"] = np.asarray(v[:n + 1], dtype=np.float64)
            print(json.dumps({"event": "protocol_done", **{k: summary[k] for k in
                              ["id", "protocol", "finite", "final_T_K", "delta_total_KE_eV",
                               "delta_internal_KE_eV", "final_msd_internal_A2", "elapsed_s"]}}), flush=True)
    suf = ("_" + args.suffix) if args.suffix else ""
    result = {
        "config_sha256": R.sha256_file(CONFIG),
        "protocols": protocols, "steps": args.steps, "frame": args.frame,
        "seed": args.seed, "threads": args.threads,
        "device": "cpu",
        "rng_note": "CPU single RNG stream reset to seed 42 per model/protocol; constant target T, so CSVR equations match official GPU protocol up to RNG stream allocation",
        "rows": rows, "elapsed_s": time.time() - t0,
        "no_training_updates": 0, "test_split_used": False,
    }
    (OUT / f"thermostat_control{suf}.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    np.savez_compressed(OUT / f"thermostat_series{suf}.npz", **series)
    if rows:
        keys = list(rows[0].keys())
        with open(OUT / f"thermostat_control{suf}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(json.dumps({"event": "thermostat_done", "elapsed_s": time.time() - t0,
                      "n_rows": len(rows), "json": str(OUT / f"thermostat_control{suf}.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
