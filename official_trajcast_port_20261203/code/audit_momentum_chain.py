"""Stage-by-stage linear-momentum audit of the DSRT -> TrajCast Forecast chain.

Records the mass-weighted total linear momentum at:
input, proposal, final, decoded target, after CSVR, after momentum handling,
and the state that would be written.  Also measures the float32 centering
residual and a short NVE/NVT drift series.
"""

import argparse
import json
import sys
from pathlib import Path

import ase.io
import torch

torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load
torch.load = lambda *a, **k: _ORIGINAL_LOAD(
    *a, **{**k, "weights_only": False})

sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from dsrt_forecast_adapter import DSRTForecastAdapter  # noqa: E402
from relational_transition import RelationalTransition, mass_mean  # noqa: E402
from trajcast.model.forecast import Forecast  # noqa: E402


def load(path, device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = RelationalTransition(cfg["model"],
                                 rms_targets=cfg["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return DSRTForecastAdapter(model), payload


def pnorm(v, m):
    return float((m[:, None] * v).sum(0).norm())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--initial", type=Path, required=True)
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--ensemble", choices=["nvt", "nve"], default="nvt")
    ap.add_argument("--timestep", type=float, default=30.0)
    ap.add_argument("--tdamp", type=float, default=75.0)
    ap.add_argument("--temperature", type=float, default=300.0)
    ap.add_argument("--extra-dof", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--inject-com", type=float, default=0.0,
                    help="add this COM speed (A/fs) along x to every atom")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    torch.set_default_dtype(torch.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter, payload = load(args.checkpoint, device)
    atoms = ase.io.read(str(args.initial), index=args.frame, format="extxyz")
    protocol = {
        "units": "real", "run": args.steps, "temperature": args.temperature,
        "extra_dof": args.extra_dof, "timestep": args.timestep,
        "configuration": atoms, "model_type": "EfficientTrajCastModel",
        "model": adapter, "write": {"filename": str(args.output.with_suffix(".xyz")),
                                    "every": args.steps + 1},
        "device": str(device), "seed": args.seed,
    }
    if args.ensemble == "nvt":
        protocol["thermostat"] = {"Tdamp": args.tdamp}
    forecaster = Forecast(protocol=protocol)
    frame = forecaster.start_graph.clone()
    masses = frame.atomic_masses.reshape(-1).float()
    batch = getattr(frame, "batch", None)
    if batch is None:
        batch = torch.zeros(frame.num_nodes, dtype=torch.long, device=device)

    if args.inject_com:
        frame.velocities = frame.velocities + torch.tensor(
            [args.inject_com, 0.0, 0.0], device=device, dtype=frame.velocities.dtype)

    def stage_p(v):
        return pnorm(v.detach(), masses)

    center32 = mass_mean(frame.velocities, masses, batch)
    center64 = mass_mean(frame.velocities.double(), masses.double(), batch).float()
    centering = {
        "input_P": stage_p(frame.velocities),
        "center_residual_P_float32": stage_p(frame.velocities - center32),
        "center_residual_P_float64": stage_p(frame.velocities - center64),
        "center_difference_max": float((center32 - center64).abs().max()),
        "dtype": str(frame.velocities.dtype),
    }

    with torch.no_grad():
        out = adapter.model(frame)
        p_prop = stage_p(out["proposal_velocities"])
        p_final = stage_p(out["velocities"])
        target = out["target"]
        disp, vel = torch.split(target, [3, 3], dim=1)
        dec_disp = disp * forecaster.disp_scale
        dec_vel = vel * forecaster.vel_scale
        p_dec = stage_p(dec_vel)
        next_frame = frame.clone()
        next_frame.pos = forecaster.wrap_positions(
            frame.pos + dec_disp) if hasattr(forecaster, "wrap_positions") else frame.pos + dec_disp
        next_frame.velocities = dec_vel
        next_frame.update_edge_index()
        p_thermo = None
        p_mom = None
        if forecaster.nvt:
            th = forecaster.thermo(next_frame.clone(), 1)
            p_thermo = stage_p(th.velocities)
            next_frame = th
        if forecaster.momentum is not None:
            mm = forecaster.momentum(next_frame.clone())
            p_mom = stage_p(mm.velocities)
            next_frame = mm
        p_written = stage_p(next_frame.velocities)

    # Short drift series with the real Forecast loop.
    drift = []
    run_frame = forecaster.start_graph.clone()
    if args.inject_com:
        run_frame.velocities = run_frame.velocities + torch.tensor(
            [args.inject_com, 0.0, 0.0], device=device, dtype=run_frame.velocities.dtype)
    with torch.no_grad():
        for step in range(1, args.steps + 1):
            run_frame = forecaster._make_timestep(run_frame, step)
            v = run_frame.velocities
            drift.append({
                "step": step,
                "P": pnorm(v, masses),
                "com_speed": pnorm(v, masses) / float(masses.sum()),
                "T_reported": float(forecaster.temp(run_frame)),
            })

    result = {
        "checkpoint": str(args.checkpoint),
        "ensemble": args.ensemble,
        "timestep_fs": args.timestep,
        "tdamp_fs": args.tdamp if args.ensemble == "nvt" else None,
        "extra_dof": args.extra_dof,
        "inject_com_A_per_fs": args.inject_com,
        "scales": {"disp": float(forecaster.disp_scale),
                   "vel": float(forecaster.vel_scale)},
        "centering": centering,
        "stages": {
            "input": stage_p(frame.velocities),
            "proposal": p_prop,
            "final": p_final,
            "decoded": p_dec,
            "thermostat": p_thermo,
            "momentum": p_mom,
            "written": p_written,
        },
        "drift_series": drift,
        "drift_final_P": drift[-1]["P"] if drift else None,
        "drift_max_P": max(d["P"] for d in drift) if drift else None,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["stages"], indent=2))
    print("centering", json.dumps(centering, indent=2))


if __name__ == "__main__":
    main()
