"""Round-15 P2 preflight unit/equivalence tests (CPU-safe, read-only)."""
from __future__ import annotations
import json, sys, time, tempfile
from pathlib import Path
import numpy as np
import torch
from torch_geometric.data import Batch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
import round15_rollout as RR
import round15_stats as S
import round12_trajectory_consistency as T12
import round15_p2_analyze as A
from trajcast.data.atomic_graph import AtomicGraph
from trajcast.model.forecast_tools import Temperature, CSVRThermostat
from relational_transition import RelationalTransition

OUT = R.OUT / "p2_rollouts"
OUT.mkdir(parents=True, exist_ok=True)

def load_graph(d):
    g = AtomicGraph()
    for k, v in d.items(): setattr(g, k, v)
    return g

def main():
    tests = {}; t0 = time.time()
    torch.set_default_dtype(torch.float32)
    # 1. fast edge set equals official cached graph exactly, shifts equal; model diff tiny
    raw = torch.load(R.OUT / "p1_training" / "test_graphs8.pt", weights_only=False)
    g = load_graph(raw[0])
    ei, sh = S.fast_periodic_edges_graph(g.pos, g.cell, float(g.cutoff_radius))
    ds_set = set(zip(g.edge_index[0].tolist(), g.edge_index[1].tolist()))
    fs_set = set(zip(ei[0].tolist(), ei[1].tolist()))
    assert ds_set == fs_set and len(fs_set) == g.edge_index.shape[1]
    # shift equality by lookup
    lookup = {(int(a), int(b)): sh[k].double() for k, (a, b) in enumerate(zip(ei[0].tolist(), ei[1].tolist()))}
    max_shift_err = max(float((lookup[(int(a), int(b))] - g.shifts[k].double()).abs().max())
                        for k, (a, b) in enumerate(zip(g.edge_index[0].tolist(), g.edge_index[1].tolist())))
    assert max_shift_err < 1e-6
    ckpt = R.ROOT / "runs/dsrt_c_v2_water_B_50k/best.pt"
    payload = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    model = RelationalTransition(payload["config"]["model"],
                                 rms_targets=tuple(payload["config"]["normalization"]["rms_targets"]))
    model.load_state_dict(payload["model"]); model.eval()
    with torch.no_grad():
        o1 = model(Batch.from_data_list([g]))
        g2 = load_graph(raw[0]); g2.edge_index = ei; g2.shifts = sh
        o2 = model(Batch.from_data_list([g2]))
    ddisp = float((o1["displacements"] - o2["displacements"]).abs().max())
    dvel = float((o1["velocities"] - o2["velocities"]).abs().max())
    assert ddisp < 2e-5 and dvel < 2e-5, (ddisp, dvel)
    tests["fast_edges_exact_set_shifts"] = {"n_edges": len(fs_set), "max_shift_err": max_shift_err,
                                            "model_disp_max_diff": ddisp, "model_vel_max_diff": dvel, "pass": True}
    # 2. fixed-width writer round trip
    z = g.atomic_numbers.detach().cpu().numpy().reshape(-1)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "t.extxyz"
        w = RR.FastTrajWriter(p, z, g.cell.detach().cpu().numpy().reshape(3, 3))
        w.write(g.pos, g.velocities, 0); w.write(g.pos + 0.01, g.velocities * 1.01, 1); w.close()
        q, v, cell, nr = T12.read_sampled_extxyz(p, stride=1, max_frames=2)
        errq = float(np.abs(q[1] - (g.pos + 0.01).numpy()).max())
        errv = float(np.abs(v[1] - (g.velocities * 1.01).numpy()).max())
        assert nr == 2 and errq < 1e-6 and errv < 1e-6
    tests["fast_writer_roundtrip"] = {"frames_read": nr, "pos_max_err": errq, "vel_max_err": errv, "pass": True}
    # 3. thermostat alpha formula exact on CPU vs official CSVRThermostat for 3 steps
    torch.manual_seed(42)
    temp = Temperature(units="real", n_atoms=192, n_extra_dofs=6)
    thermo = CSVRThermostat(target_temp=300.0, timestep=5.0, damping=50.0,
                            temperature_handler=temp, n_steps=100)
    torch.manual_seed(42)
    class St: pass
    st = St(); st.cpu_state = torch.get_rng_state().clone(); st.cuda_states = None
    alphas_our = []
    # Use fresh graph with velocities and masses; ensure enough e_kin
    gg = load_graph(raw[0])
    for step in (1, 2, 3):
        a = RR.csr_alpha_for_graph(gg, temp, thermo, step, st, torch.device("cpu"))
        alphas_our.append(float(a.detach()))
    # official sequence interleaved CPU default seeded42
    torch.manual_seed(42)
    thermo2 = CSVRThermostat(target_temp=300.0, timestep=5.0, damping=50.0,
                             temperature_handler=temp, n_steps=100)
    e_raw = 0.5 * (gg.atomic_masses.reshape(-1)[:, None] * gg.velocities.square()).sum()
    e_cur = e_raw * temp.conv_fac
    alphas_ref = [float(thermo2._get_rescale_factor(e_cur, s)) for s in (1, 2, 3)]
    max_alpha_err = max(abs(a - b) for a, b in zip(alphas_our, alphas_ref))
    assert max_alpha_err < 1e-7, (alphas_our, alphas_ref)
    tests["thermostat_alpha_cpu_exact"] = {"our": alphas_our, "official": alphas_ref,
                                           "max_abs_err": max_alpha_err, "pass": True}
    # 4. safety detector matches chunked full detector on first 100 ps of frozen baseline
    qp = OUT / "baseline_arrays" / "seed1_B_val0_positions.f32.npy"
    if qp.exists():
        q = np.load(qp, mmap_mode="r")
        q100 = np.asarray(q[:20001:20], dtype=np.float64)  # 0..100 ps inclusive, 0.1 ps
        cell = np.eye(3) * 12.417200088500977
        ev1 = RR.exchange_detector_from_stack(q100, cell)
        ev2 = A.exchange_events_chunked(np.asarray(q[:20001], dtype=np.float64), cell, stride=20)
        assert ev1["first_sustained_exchange_ps"] == ev2["first_sustained_exchange_ps"]
        for k in ("max_assigned_OH_A", "max_exchange_count", "final_exchange_count"):
            assert abs(ev1[k] - ev2[k]) < 1e-6, (k, ev1[k], ev2[k])
        tests["safety_detector_matches_chunked"] = {"first_sustained": ev1["first_sustained_exchange_ps"],
                                                    "max_assigned_OH_A": ev1["max_assigned_OH_A"], "pass": True}
    # 5. full analyzer reference consistency check: orientation of seed1_B baseline matches P0
    m = R.read_json(OUT / "analysis" / "seed1_B_val0" / "metrics.json") if (OUT / "analysis" / "seed1_B_val0" / "metrics.json").exists() else None
    if m:
        p0csv = R.OUT / "p0_offline/trajectory_consistency_corrected/trajectory_consistency_summary.csv"
        p0 = list(__import__("csv").DictReader(open(p0csv)))
        r = next(x for x in p0 if x["name"] == "seed1_B")
        # P0 and P2 orientation integral should agree (same trajectory/function)
        diff = abs(float(m["orientation_correlation"]["integral_0_20ps_ps"]) - float(r["rot_corr_integral_0_20ps_ps"]))
        assert diff < 1e-6, diff
        tests["baseline_analyzer_orientation_matches_P0"] = {"abs_diff": diff, "pass": True}
    out = {"round": 15, "all_pass": bool(all(v["pass"] for v in tests.values())),
           "tests": tests, "elapsed_s": time.time() - t0,
           "code_sha256": {"code/round15_rollout.py": R.sha256_file(R.CODE / "round15_rollout.py"),
                           "code/round15_p2_analyze.py": R.sha256_file(R.CODE / "round15_p2_analyze.py"),
                           "code/round15_stats.py": R.sha256_file(R.CODE / "round15_stats.py")}}
    R.write_json(OUT / "p2_preflight.json", out)
    print(json.dumps(out, indent=2), flush=True)
    assert out["all_pass"]

if __name__ == "__main__":
    main()
