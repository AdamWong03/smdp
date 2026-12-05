"""Verify that the published and DSRT Forecast protocols initialize identically.

Checks the exact initial positions/velocities, cell, species, masses, timestep,
removed DOF, CSVR constants, and initial momentum.  Also verifies that omitting
`set_momenta` is behaviorally identical to supplying zero linear / empty angular
momentum for the published model, whose ConservationLayer already carries those
buffers.
"""

import json
import sys
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
torch.serialization.add_safe_globals([slice])
_ORIGINAL_LOAD = torch.load


def _load_with_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _ORIGINAL_LOAD(*args, **kwargs)


torch.load = _load_with_pickle

sys.path.insert(0, "/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107")
sys.path.insert(0, "/data2/wyd/research/foundation_mlip_adaptation/code/h1h2")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ase.io  # noqa: E402

from dsrt_forecast_adapter import DSRTForecastAdapter  # noqa: E402
from relational_transition import RelationalTransition  # noqa: E402
from trajcast.model.forecast import Forecast  # noqa: E402
from trajcast.model.models import EfficientTrajCastModel  # noqa: E402

OFFICIAL = "/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/published_checkpoint.pt"
DSRT = "/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203/runs/dsrt_official_water_5fs/best.pt"
INITIAL = "/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz"


def load_official():
    payload = torch.load(OFFICIAL, map_location="cpu", weights_only=False)
    config = dict(payload["resolved_native_model_config"])
    config["avg_num_neighbors"] = float(payload["model"]["avg_num_neighbors"])
    model = EfficientTrajCastModel(config=config, rms_targets=payload["rms_targets"],
                                   mean_targets=[0.0, 0.0])
    model.load_state_dict(payload["model"])
    return model


def load_dsrt():
    payload = torch.load(DSRT, map_location="cpu", weights_only=False)
    config = payload["config"]
    model = RelationalTransition(config["model"],
                                 rms_targets=config["normalization"]["rms_targets"])
    model.load_state_dict(payload["model"])
    return DSRTForecastAdapter(model), payload


def make_protocol(model, atoms, set_momenta, seed=42):
    protocol = {
        "units": "real", "run": 10, "temperature": 300.0, "extra_dof": 6,
        "timestep": 5.0, "configuration": atoms,
        "model_type": "EfficientTrajCastModel", "model": model,
        "thermostat": {"Tdamp": 50.0},
        "zero_momentum": {"every": 100, "linear": False, "angular": True},
        "device": "cuda", "seed": seed,
    }
    if set_momenta:
        device = torch.device("cuda")
        protocol["set_momenta"] = {
            "linear": torch.zeros(3, device=device),
            "angular": torch.tensor([], device=device),
        }
    return protocol


def summarize_forecast(forecaster):
    graph = forecaster.start_graph
    masses = graph.atomic_masses.reshape(-1).double()
    velocities = graph.velocities.double()
    positions = graph.pos.double()
    com_v = (masses[:, None] * velocities).sum(0) / masses.sum()
    rel = positions - ((masses[:, None] * positions).sum(0) / masses.sum())
    angular = (masses[:, None] * torch.linalg.cross(rel, velocities)).sum(0)
    return {
        "n_atoms": int(graph.num_nodes),
        "n_dofs": int(forecaster.temp._n_dofs),
        "temperature_K": float(forecaster.temp(graph)),
        "c1": float(forecaster.thermo.c1),
        "target_K": float(forecaster.thermo.start_temp),
        "zero_momentum": None if forecaster.momentum is None else {
            "freq": int(forecaster.momentum.adjust_freq),
            "linear": bool(forecaster.momentum.zero_linear),
            "angular": bool(forecaster.momentum.zero_angular),
        },
        "initial_com_velocity": com_v.tolist(),
        "initial_com_speed": float(com_v.norm()),
        "initial_angular_momentum": angular.tolist(),
        "initial_temperature_graph": float(forecaster.temp(graph)),
        "pos_sha": __import__("hashlib").sha256(
            graph.pos.cpu().numpy().tobytes()).hexdigest(),
        "vel_sha": __import__("hashlib").sha256(
            graph.velocities.cpu().numpy().tobytes()).hexdigest(),
        "cell": graph.cell.tolist(),
        "timestep": float(graph.timestep.reshape(-1)[0]),
        "edge_index_shape": list(graph.edge_index.shape),
        "pbc": graph.pbc.tolist(),
    }


def main():
    torch.set_default_dtype(torch.float64)
    atoms = ase.io.read(INITIAL, index=0, format="extxyz")
    official = load_official()
    official_no = Forecast(make_protocol(official, atoms, set_momenta=False))
    official_sm = load_official()
    official_with = Forecast(make_protocol(official_sm, atoms, set_momenta=True))
    torch.set_default_dtype(torch.float32)
    dsrt_model, payload = load_dsrt()
    dsrt = Forecast(make_protocol(dsrt_model, atoms, set_momenta=False))

    summary = {
        "official_without_set_momenta": summarize_forecast(official_no),
        "official_with_set_momenta": summarize_forecast(official_with),
        "dsrt_without_set_momenta": summarize_forecast(dsrt),
        "dsrt_selected_epoch": int(payload["epoch"]) + 1,
    }
    # First-step equivalence for published set_momenta on/off.
    torch.set_default_dtype(torch.float64)
    g1 = official_no.start_graph.clone()
    g2 = official_with.start_graph.clone()
    with torch.no_grad():
        torch.manual_seed(42)
        out1 = official_no._make_timestep(g1, 1)
        torch.manual_seed(42)
        out2 = official_with._make_timestep(g2, 1)
    summary["published_set_momenta_equivalence"] = {
        "pos_max_abs_diff": float((out1.pos - out2.pos).abs().max()),
        "vel_max_abs_diff": float((out1.velocities - out2.velocities).abs().max()),
    }
    summary["official_vs_dsrt_initial_state"] = {
        "pos_max_abs_diff": float((official_no.start_graph.pos.double().cpu()
                                   - dsrt.start_graph.pos.double().cpu()).abs().max()),
        "vel_max_abs_diff": float((official_no.start_graph.velocities.double().cpu()
                                   - dsrt.start_graph.velocities.double().cpu()).abs().max()),
        "cell_max_abs_diff": float((official_no.start_graph.cell.double().cpu()
                                    - dsrt.start_graph.cell.double().cpu()).abs().max()),
        "species_equal": bool(torch.equal(official_no.start_graph.atom_types.cpu(),
                                          dsrt.start_graph.atom_types.cpu())),
        "masses_max_abs_diff": float((official_no.start_graph.atomic_masses.double().cpu()
                                      - dsrt.start_graph.atomic_masses.double().cpu()).abs().max()),
    }
    # DSRT output COM check.
    torch.set_default_dtype(torch.float32)
    g = dsrt.start_graph.clone()
    with torch.no_grad():
        out = dsrt.predictor(g)
    masses = g.atomic_masses.reshape(-1)
    m = masses.double()
    v = out.velocities.double()
    com = (m[:, None] * v).sum(0) / m.sum()
    summary["dsrt_forward_output_com_velocity"] = com.tolist()
    summary["dsrt_forward_output_com_speed"] = float(com.norm())

    out_path = Path("/data2/wyd/research/foundation_mlip_adaptation/experiments/"
                    "official_trajcast_port_20261203/results/rollout_protocol_audit.json")
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
