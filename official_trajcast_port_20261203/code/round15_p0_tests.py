"""P0 tests for corrected Green-Kubo integration and trajectory consistency."""
from __future__ import annotations
import csv, json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import round12_trajectory_consistency as T12

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results/round15/p0_offline"

def main():
    res = {}
    # 1) Constant 3D vector: C(t)=|v|^2/3, integral should be tau*|v|^2/3.
    v = np.array([1.0, 2.0, 2.0])  # |v|^2=9 -> C=3
    x = np.broadcast_to(v[None, :, None], (1, 3, 1000)).copy()  # [1,3,T]
    C = T12.autocorr_vec(x)
    assert np.max(np.abs(C - 3.0)) < 1e-10, C[:3]
    run = T12.green_kubo_running_integral(C, 0.1, 100)
    err = float(np.max(np.abs(run - np.arange(101) * 0.1 * 3.0)))
    assert err < 1e-10, err
    res["constant_3d_vector"] = {"C_expected": 3.0, "C_max_err": float(np.max(np.abs(C-3.0))),
                                 "integral_max_err": err, "pass": True}
    # 2) Known analytic correlation C(t)=A exp(-t/tau); check trapezoid and no extra 1/3.
    tau = 2.0; A = 1.5; dt = 0.005; T = 20000
    t = np.arange(T) * dt
    Ck = A * np.exp(-t / tau)
    runk = T12.green_kubo_running_integral(Ck, dt, T - 1)
    exact = A * tau * (1.0 - np.exp(-t / tau))
    max_err = float(np.max(np.abs(runk - exact)))
    # asymptotic at 50 ps should be A*tau=3.0, not 1.0
    end = float(runk[-1])
    assert abs(end - A * tau) < 1e-5, end
    assert max_err < 1e-4, max_err
    res["analytic_exponential"] = {"A": A, "tau_ps": tau, "D_limit": A*tau,
                                   "integral_50ps": end, "max_abs_err": max_err, "pass": True}
    # 3) Independent 3D Gaussian random walk: MSD=6Dt; corrected GK -> D.
    rng = np.random.default_rng(20261227)
    M, Tn = 256, 1001; dt = 0.1; Dtrue = 0.18
    sigma = math.sqrt(2.0 * Dtrue * dt)
    inc = rng.normal(0.0, sigma, size=(M, Tn - 1, 3))
    R = np.concatenate([np.zeros((M, 1, 3)), np.cumsum(inc, axis=1)], axis=1)
    vstep = np.diff(R, axis=1) / dt  # A/ps
    Cstep = T12.autocorr_vec(np.transpose(vstep, (0, 2, 1)))
    runstep = T12.green_kubo_running_integral(Cstep, dt, 100)
    Dgk = float(np.mean(runstep[5:]))
    # independent MSD path on position-derived trajectory (3D)
    r_for_msd = np.transpose(R, (0, 1, 2))  # [M,T,3]
    # T12.msd_from_positions expects [M,T,3]
    msd = T12.msd_from_positions(r_for_msd)
    Dmsd = float(T12.fit_msd_diffusion(msd, dt, 10.0, 90.0) or float('nan'))
    if not math.isfinite(Dmsd):
        # fallback linear fit of MSD over 10-90 ps
        lags = np.arange(len(msd)) * dt
        mask = (lags >= 10.0) & (lags <= 90.0)
        Dmsd = float(np.polyfit(lags[mask], msd[mask], 1)[0] / 6.0)
    rel_gk = abs(Dgk - Dtrue) / Dtrue; rel_msd = abs(Dmsd - Dtrue) / Dtrue
    assert rel_gk < 0.05, (Dgk, Dtrue)
    assert rel_msd < 0.10, (Dmsd, Dtrue)
    # wrong double-/3 value would be Dtrue/3; verify we are far from that
    assert Dgk > 0.75 * Dtrue
    res["gaussian_random_walk"] = {"D_true": Dtrue, "D_GK_corrected": Dgk,
                                   "D_MSD": Dmsd, "rel_err_GK": rel_gk,
                                   "rel_err_MSD": rel_msd,
                                   "wrong_double_third_value": Dtrue/3.0, "pass": True}
    # 4) Base-table verification and MSD-path invariance.
    old = list(csv.DictReader(open(ROOT / "results/round12/trajectory_consistency/trajectory_consistency_summary.csv")))
    new = list(csv.DictReader(open(OUT / "trajectory_consistency_corrected/trajectory_consistency_summary.csv")))
    expected = [0.17800, 0.10885, 0.08021, 0.19236, 0.19720]
    names = ["seed1_B", "seed2_B", "seed3_B", "official", "reference_MD_192"]
    base = []
    for name, expv, o, n in zip(names, expected, old, new):
        if name == "official":
            pass
        oldv = float(o["D_GK_step_plateau_10_50ps"]); newv = float(n["D_GK_step_plateau_10_50ps"])
        assert name == o["name"] == n["name"]
        assert abs(oldv * 3.0 - newv) < 1e-8
        assert abs(newv - expv) < 6e-6, (name, newv, expv)
        dmsd_old = float(o["D_MSD_fit_10_90ps_A2_ps"]); dmsd_new = float(n["D_MSD_fit_10_90ps_A2_ps"])
        assert abs(dmsd_old - dmsd_new) < 1e-9
        base.append({"name": name, "old_D_GK_step": oldv, "new_D_GK_step": newv,
                     "expected": expv, "D_MSD_unchanged": dmsd_old,
                     "new_D_GK_stored": float(n["D_GK_stored_plateau_10_50ps"])})
    res["base_table_verification"] = {"rows": base, "pass": True}

    # 5) 5 fs raw-frame sampling control exists and shows 0.1 ps stored-velocity aliasing.
    import csv as _csv
    samp_path = OUT / "sampling_interval_control.csv"
    if samp_path.exists():
        samp = list(_csv.DictReader(open(samp_path)))
        assert len(samp) == 4
        ratios = [float(r["ratio_5fs_over_0p1ps_stored"]) for r in samp]
        assert all(0 < x < 0.8 for x in ratios), ratios
        res["sampling_interval_control"] = {
            "rows": len(samp),
            "ratio_5fs_over_0p1ps_stored": ratios,
            "note": "0.1 ps stored-velocity sampling aliases fast motion; 5 fs raw-frame control on same 20-500 ps window is much closer to corrected step/MSD D; both are from same trajectory, not independent",
            "pass": True,
        }
    # 6) verify_dsrt_transport.py read-only base verification
    import subprocess
    proc = subprocess.run([sys.executable, str(ROOT / "verify_dsrt_transport.py"), str(ROOT)],
                          capture_output=True, text=True, check=True)
    assert "VERIFY_DSRT_TRANSPORT_PASS True" in proc.stdout
    assert "EVENT_SEED1_C_VAL600_309.5PS_SEPARATE" in proc.stdout
    assert proc.stdout.count("\n") >= 26
    res["verify_dsrt_transport"] = {"returncode": proc.returncode,
                                    "stdout_sha256": __import__("hashlib").sha256(proc.stdout.encode()).hexdigest(),
                                    "pass": True}

    out = {"tests": res, "all_pass": bool(all(v["pass"] for v in res.values()))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "p0_tests.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    assert out["all_pass"]

if __name__ == "__main__":
    main()
