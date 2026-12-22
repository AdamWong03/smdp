import sys, time, torch, numpy as np
sys.path.insert(0, "code")
import round12_short_rollouts as SR
import round12_common as C

C.initialize_standard_flags()
t = time.time()
bg = SR.build_start_graphs()
print("build", time.time() - t, flush=True)
frame, g0 = bg[0]
mass = np.where(np.arange(192) % 3 == 0, 15.999, 1.008)
m, pl, cfg = C.load_dsrt_model(C.CKPT_BY_KEY["seed1_B"][3], device="cpu", dtype="fp32")
rows, fail = SR.run_one(m, "dsrt", g0, frame, mass, g0.pos.numpy().astype(float),
                        g0.velocities.numpy().astype(float), np.arange(0, 192, 3),
                        "nve", "cpu", steps=2, dtype="fp32")
print("DSRT ok", len(rows), rows[0]["T_K"], rows[-1]["T_K"], rows[-1]["max_original_OH_A"],
      rows[-1]["finite"], flush=True)
om, opl, ocfg = C.load_official_model(device="cpu", dtype="fp64")
t = time.time()
rows2, fail2 = SR.run_one(om, "official", g0, frame, mass, g0.pos.numpy().astype(float),
                          g0.velocities.numpy().astype(float), np.arange(0, 192, 3),
                          "nve", "cpu", steps=2, dtype="fp64")
print("Official ok", len(rows2), rows2[0]["T_K"], rows2[-1]["T_K"], rows2[-1]["max_original_OH_A"],
      rows2[-1]["finite"], "elapsed", time.time() - t, flush=True)
