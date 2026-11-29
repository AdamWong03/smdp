"""Common utilities for the R3 momentum-transport mechanism gate.

Frozen-model diagnostics only. No training and no potential evaluation inside
neural inference or rollout.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from motion_loss import decompose_modes
from periodic import PeriodicGraphBuilder
from physics.units import KINETIC_TO_EV
from relational_inference import load_relational, step
from r0_water_response import load_published
from selection_metrics import minimum_image
from train_relational import read_graphs
from trajcast.data.atomic_graph import AtomicGraph

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
DATA = Path('/data1/wyd/research/foundation_mlip_adaptation/data/smdp_reference_md_v1')
EXPERIMENT = ROOT / 'experiments' / 'r3_momentum_transport_20261129'
WATER_RAW = DATA / 'water/raw_nve/val_04/trajectory.h5'
QUARTZ_RAW = DATA / 'quartz/raw_nve/val_07/trajectory.h5'
WATER_TOPOLOGY = DATA / 'water/equilibration/snapshots/water_5.data'
QUARTZ_TOPOLOGY = DATA / 'quartz/equilibration/snapshots/quartz_7.data'
MODES = ('translation', 'rotation', 'internal')
ORIGINAL_WATER = Path('/data1/wyd/research/foundation_mlip_adaptation/'
                      'experiments/relational_transition/'
                      'water5_20261103_r3_opt/best.pt')
MW_WATER = ROOT / 'experiments/r3_opt_mass_20261127/water5'
PUBLISHED = ROOT / 'reference/trajcast_published_water/published_checkpoint.pt'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load_one_model(name, device='cuda'):
    device = torch.device(device)
    if name == 'trajcast':
        model, state = load_published(PUBLISHED, device)
        return dict(kind='published', path=str(PUBLISHED),
                    sha256=sha256(PUBLISHED), model=model, state=state,
                    horizon_fs=5.0)
    entries = {
        'r3_original': ORIGINAL_WATER,
        'mw_best': MW_WATER / 'best.pt',
        'mw_best_energy': MW_WATER / 'best_energy.pt',
    }
    if name not in entries:
        raise ValueError(name)
    path = entries[name]
    model, saved = load_relational(path, device)
    return dict(kind='relational', path=str(path), sha256=sha256(path),
                model=model, builder=PeriodicGraphBuilder(model.cfg.cutoff_angstrom),
                horizon_fs=float(model.cfg.horizon_fs))


def load_models(device='cuda'):
    return {name: load_one_model(name, device)
            for name in ('r3_original', 'mw_best', 'mw_best_energy',
                         'trajcast')}


def unwrap_positions(q_new, q_reference, cell):
    relative = torch.as_tensor(q_new - q_reference, dtype=torch.float64)
    cell_t = torch.as_tensor(cell, dtype=torch.float64)
    return q_reference + minimum_image(relative, cell_t).numpy()


def published_step_local(model, state, q, v, cell, z, masses, device='cuda'):
    """Native published-model step with NumPy box wrapping (no GPU inverse)."""
    rms = state['rms_targets'].to(device)
    q64 = np.asarray(q, dtype=np.float64)
    cell64 = np.asarray(cell, dtype=np.float64)
    fractional = q64 @ np.linalg.inv(cell64)
    wrapped = (fractional - np.floor(fractional)) @ cell64
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        graph = AtomicGraph.from_atoms_dict(dict(
            positions=torch.as_tensor(wrapped, dtype=torch.float64),
            velocities=torch.as_tensor(v, dtype=torch.float64),
            cell=torch.as_tensor(cell64, dtype=torch.float64),
            atomic_numbers=torch.as_tensor(z, dtype=torch.long).reshape(-1, 1),
            atomic_masses=torch.as_tensor(masses, dtype=torch.float64).reshape(-1, 1),
            pbc=torch.tensor([True, True, True])),
            r_cut=6.0, atom_type_mapper={1: 0, 8: 1})
        graph = graph.to(device)
        with torch.no_grad():
            out = model(graph)
        split = torch.split(out.target, [3, 3], dim=1)
        q_new = (graph.pos + split[0] * rms[0]).cpu().numpy()
        v_new = (split[1] * rms[1]).cpu().numpy()
        return unwrap_positions(q_new, q64, cell64), v_new
    finally:
        torch.set_default_dtype(old_dtype)


def model_step(entry, q, v, cell, z, masses, device='cuda'):
    q = np.asarray(q, dtype=np.float32)
    v = np.asarray(v, dtype=np.float32)
    if entry['kind'] == 'published':
        q_new, v_new = published_step_local(
            entry['model'], entry['state'], q, v, cell, z, masses, device)
        return q_new, v_new
    q_t = torch.as_tensor(q, dtype=torch.float32, device=device)
    v_t = torch.as_tensor(v, dtype=torch.float32, device=device)
    q_new, v_new = step(entry['model'], q_t, v_t, cell, z, masses, device,
                        builder=entry['builder'])
    return q_new.cpu().numpy(), v_new.cpu().numpy()


def sample_blocks(n_frames, dt_fs, horizon_fs=5.0, n_blocks=8,
                  per_block=8, margin_frames=100):
    horizon_frames = int(round(horizon_fs / dt_fs))
    edges = np.linspace(0, n_frames - 1, n_blocks + 1).astype(int)
    states = []
    for block in range(n_blocks):
        lo = int(edges[block]) + margin_frames
        hi = int(edges[block + 1]) - margin_frames - horizon_frames
        if hi <= lo:
            raise ValueError('validation block too short')
        fractions = (np.arange(per_block) + 0.5) / per_block
        for fraction in fractions:
            idx = int(round(lo + fraction * (hi - lo)))
            states.append(dict(frame=idx, block=block))
    return states


def load_state(raw, frame):
    return (np.asarray(raw['positions_unwrapped_A'][frame], dtype=np.float64),
            np.asarray(raw['velocities_A_per_fs'][frame], dtype=np.float64))


def mode_parts(q_geometry, velocities, masses, molecules, cell):
    part = decompose_modes(
        torch.as_tensor(q_geometry, dtype=torch.float64),
        torch.as_tensor(velocities, dtype=torch.float64),
        torch.as_tensor(masses, dtype=torch.float64),
        torch.as_tensor(molecules, dtype=torch.long),
        torch.as_tensor(cell, dtype=torch.float64))
    return {key: part[key].numpy() for key in MODES + ('total',)}


def mode_ke(parts, masses):
    return {key: float(0.5 * KINETIC_TO_EV
                       * np.sum(masses[:, None] * parts[key] ** 2))
            for key in MODES + ('total',)}


def kinetic_error_terms(v_model, v_reference, q_geometry, masses, molecules,
                        cell):
    """Cross and quadratic KE error at a fixed projector geometry."""
    model_parts = mode_parts(q_geometry, v_model, masses, molecules, cell)
    ref_parts = mode_parts(q_geometry, v_reference, masses, molecules, cell)
    diff_parts = mode_parts(q_geometry,
                            np.asarray(v_model) - np.asarray(v_reference),
                            masses, molecules, cell)
    ke_model = mode_ke(model_parts, masses)
    ke_ref = mode_ke(ref_parts, masses)
    terms = {}
    for key in MODES + ('total',):
        cross = float(KINETIC_TO_EV * np.sum(
            masses[:, None] * ref_parts[key] * diff_parts[key]))
        quadratic = float(0.5 * KINETIC_TO_EV * np.sum(
            masses[:, None] * diff_parts[key] ** 2))
        direct = float(ke_model[key] - ke_ref[key])
        terms[key] = dict(
            cross_eV=cross, quadratic_eV=quadratic, direct_eV=direct,
            identity_residual_eV=cross + quadratic - direct,
            model_eV=ke_model[key], reference_eV=ke_ref[key],
            model_minus_reference_eV=ke_model[key] - ke_ref[key])
    reconstruction = sum(diff_parts[key] for key in MODES)
    terms['diagnostics'] = dict(
        velocity_error_rms_A_fs=float(np.sqrt(np.mean(
            (np.asarray(v_model) - np.asarray(v_reference)) ** 2))),
        component_reconstruction_max=float(np.max(np.abs(
            reconstruction - (np.asarray(v_model) - np.asarray(v_reference))))),
    )
    return terms


def block_stats(values, block_ids):
    values = np.asarray(values, dtype=np.float64)
    block_ids = np.asarray(block_ids, dtype=np.int64)
    blocks = sorted(int(x) for x in np.unique(block_ids))
    block_means = [float(values[block_ids == b].mean()) for b in blocks]
    return dict(
        mean=float(values.mean()),
        std=float(values.std()),
        rms=float(np.sqrt(np.mean(values ** 2))),
        median=float(np.median(values)),
        q05=float(np.quantile(values, 0.05)),
        q25=float(np.quantile(values, 0.25)),
        q75=float(np.quantile(values, 0.75)),
        q95=float(np.quantile(values, 0.95)),
        min=float(values.min()), max=float(values.max()),
        blocks=len(blocks),
        block_means=block_means,
        block_mean=float(np.mean(block_means)),
        block_std=float(np.std(block_means)),
        n=len(values),
    )


def train_velocity_rms():
    cfg = json.loads(Path(ORIGINAL_WATER).with_name('config.json').read_text())
    graphs = read_graphs(Path(cfg['cache']), 'train', cfg)
    numerator = 0.0
    denominator = 0.0
    per_atom_sq = 0.0
    count = 0
    for graph in graphs:
        mass = graph.atomic_masses.reshape(-1).double()
        velocity = graph.velocities.double()
        numerator += float((mass[:, None] * velocity ** 2).sum())
        denominator += float(mass.sum())
        per_atom_sq += float((velocity ** 2).sum())
        count += velocity.numel()
    return dict(
        mass_weighted_rms_A_fs=float(np.sqrt(numerator / denominator)),
        unweighted_atom_rms_A_fs=float(np.sqrt(per_atom_sq / count)),
        atoms=int(count // 3), source='complete TRAIN split initial velocities',
    )


def perturbation_direction(q, masses, molecules, cell, mode, rng):
    q = np.asarray(q, dtype=np.float64)
    masses = np.asarray(masses, dtype=np.float64)
    molecules = np.asarray(molecules, dtype=np.int64)
    _, inverse = np.unique(molecules, return_inverse=True)
    n_molecules = int(inverse.max()) + 1
    if mode == 'translation':
        com = rng.normal(size=(n_molecules, 3))
        delta = com[inverse]
    elif mode == 'rotation':
        omega = rng.normal(size=(n_molecules, 3))
        mass = np.zeros(n_molecules)
        np.add.at(mass, inverse, masses)
        r_com = np.zeros((n_molecules, 3))
        np.add.at(r_com, inverse, masses[:, None] * q)
        r_com /= mass[:, None]
        r_rel = q - r_com[inverse]
        cell_t = torch.as_tensor(cell, dtype=torch.float64)
        r_rel = minimum_image(torch.as_tensor(r_rel), cell_t).numpy()
        delta = np.cross(omega[inverse], r_rel)
    elif mode == 'internal':
        raw = rng.normal(size=q.shape)
        parts = mode_parts(q, raw, masses, molecules, cell)
        delta = parts['internal']
    else:
        raise ValueError(mode)
    # Enforce zero total linear momentum, then unit mass-weighted RMS.
    for _ in range(2):
        com = (masses[:, None] * delta).sum(0) / masses.sum()
        delta = delta - com
        rms = np.sqrt(np.sum(masses[:, None] * delta ** 2) / masses.sum())
        if rms <= 1e-14:
            raise ValueError('degenerate perturbation')
        delta = delta / rms
    return delta


def random_perturbations(q, masses, molecules, cell, seed):
    rng = np.random.default_rng(seed)
    return {mode: perturbation_direction(
        q, masses, molecules, cell, mode, rng) for mode in MODES}


def perturbation_metrics(q, delta, masses, molecules, cell):
    parts = mode_parts(q, delta, masses, molecules, cell)
    return {key: float(np.sqrt(np.sum(masses[:, None] * parts[key] ** 2)
                               / masses.sum()))
            for key in MODES}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
