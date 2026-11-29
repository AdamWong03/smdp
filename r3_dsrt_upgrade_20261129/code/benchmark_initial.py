"""Mandatory same-state prediction benchmark on the project validation split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from dsrt_upgrade import DSRTUpgrade
from relational_inference import load_relational
from train_relational import read_graphs
from water_mid_data import CUTOFF, SPECIES

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
DATA = Path('/data1/wyd/research/foundation_mlip_adaptation/data/smdp_reference_md_v1')
WATER = DATA / 'water'
VAL_TRANSITIONS = WATER / 'transitions/5fs/val.h5'
R3_VAL_CACHE = WATER / 'derived_graphs/dsrt_5fs'
R3_RUN = Path('/data1/wyd/research/foundation_mlip_adaptation/experiments/'
              'relational_transition/water5_20261103_r3_opt')
MW_RUN = ROOT / 'experiments/r3_opt_mass_20261127/water5'
PUBLISHED = ROOT / 'reference/trajcast_published_water/published_checkpoint.pt'


def mae_rmse(diff, reference):
    diff = np.asarray(diff, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    return dict(
        mae=float(np.mean(np.abs(diff))),
        rmse=float(np.sqrt(np.mean(diff ** 2))),
        relative_mae=float(np.sum(np.abs(diff)) / max(np.sum(np.abs(reference)), 1e-15)),
        denominator_sum_abs=float(np.sum(np.abs(reference))),
    )


def per_species(diff, reference, z):
    out = {}
    for species in sorted(int(v) for v in np.unique(z)):
        mask = z == species
        if diff.ndim == 3:
            out[str(species)] = mae_rmse(diff[:, mask, :], reference[:, mask, :])
        else:
            out[str(species)] = mae_rmse(diff[mask], reference[mask])
    return out


def _bond_arrays(q_pred, q_ref, cell, z, molecules):
    """O-H, H-H distances and H-O-H angles for one SPC/Fw state."""
    def minimum_image(x):
        fractional = x @ np.linalg.inv(cell)
        return (fractional - np.rint(fractional)) @ cell
    lengths_pred, lengths_ref = [], []
    angles_pred, angles_ref = [], []
    for molecule in np.unique(molecules):
        idx = np.where(molecules == molecule)[0]
        oxygen = idx[z[idx] == 8]
        hydrogens = idx[z[idx] == 1]
        if len(oxygen) != 1 or len(hydrogens) != 2:
            continue
        o = oxygen[0]
        h1, h2 = hydrogens
        def geometry(q):
            r1 = minimum_image(q[h1] - q[o])
            r2 = minimum_image(q[h2] - q[o])
            rhh = minimum_image(q[h2] - q[h1])
            angle = np.degrees(np.arccos(np.clip(
                np.dot(r1, r2) / (np.linalg.norm(r1) * np.linalg.norm(r2)),
                -1.0, 1.0)))
            return np.array([np.linalg.norm(r1), np.linalg.norm(r2),
                             np.linalg.norm(rhh)]), angle
        lp, ap = geometry(q_pred)
        lr, ar = geometry(q_ref)
        lengths_pred.extend(lp.tolist())
        lengths_ref.extend(lr.tolist())
        angles_pred.append(ap)
        angles_ref.append(ar)
    return (np.asarray(lengths_pred), np.asarray(lengths_ref),
            np.asarray(angles_pred), np.asarray(angles_ref))


def bond_metrics(q_pred, q_ref, q0, cell, z, molecules):
    if q_pred.ndim == 3:
        lp, lr, ap, ar = [], [], [], []
        for i in range(len(q_pred)):
            a, b, c, d = _bond_arrays(q_pred[i], q_ref[i], cell, z, molecules)
            lp.append(a); lr.append(b); ap.append(c); ar.append(d)
        lp = np.concatenate(lp); lr = np.concatenate(lr)
        ap = np.concatenate(ap); ar = np.concatenate(ar)
    else:
        lp, lr, ap, ar = _bond_arrays(q_pred, q_ref, cell, z, molecules)
    return dict(
        bond_length=mae_rmse(lp - lr, lr),
        bond_angle=mae_rmse(ap - ar, ar),
        molecules=len(ap),
    )


def load_r3(system, path):
    model, saved = load_relational(path, 'cuda')
    return model, saved, model.cfg.cutoff_angstrom


def load_upgrade(device='cuda'):
    state = torch.load(PUBLISHED, map_location='cpu', weights_only=False)
    scales = json.loads((EXP / 'data/scales.json').read_text())
    stats = scales['relation_stats']
    torch.set_default_dtype(torch.float64)
    model = DSRTUpgrade(
        config=state['resolved_native_model_config'],
        rms_targets=state['rms_targets'].tolist(),
        mean_targets=[0.0, 0.0],
        mid_disp_scale=scales['train']['midpoint_displacement_rms'],
        mid_vel_scale=scales['train']['midpoint_velocity_rms'],
        relation_mean=stats['mean'], relation_std=stats['std'])
    result = model.load_state_dict(state['model'], strict=False)
    if result.unexpected_keys:
        raise RuntimeError(result.unexpected_keys)
    model.eval().to(device)
    return model, state


def load_random(device='cuda'):
    state = torch.load(PUBLISHED, map_location='cpu', weights_only=False)
    scales = json.loads((EXP / 'data/scales.json').read_text())
    stats = scales['relation_stats']
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(20261129)
    model = DSRTUpgrade(
        config=state['resolved_native_model_config'],
        rms_targets=[scales['train']['displacement_rms'],
                     scales['train']['velocity_rms']],
        mean_targets=[0.0, 0.0],
        mid_disp_scale=scales['train']['midpoint_displacement_rms'],
        mid_vel_scale=scales['train']['midpoint_velocity_rms'],
        relation_mean=stats['mean'], relation_std=stats['std'])
    model.eval().to(device)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--six-batch-size', type=int, default=8)
    parser.add_argument('--out', type=Path, default=EXP / 'benchmark' / 'initial.json')
    args = parser.parse_args()
    device = torch.device('cuda')
    with h5py.File(VAL_TRANSITIONS) as handle:
        n = int(handle.attrs['n_samples'])
        if args.limit:
            n = min(n, args.limit)
        molecules = np.asarray(handle['molecule_ids'][:], dtype=np.int64)
        z = np.asarray(handle['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(handle['masses_u'][:], dtype=np.float64)
        cell = np.asarray(handle['cell_A'][0], dtype=np.float64)
        ref_disp = np.asarray(handle['delta_positions_A'][:n], dtype=np.float64)
        ref_vel = np.asarray(handle['velocities_final_A_per_fs'][:n], dtype=np.float64)
        init_vel = np.asarray(handle['velocities_initial_A_per_fs'][:n], dtype=np.float64)
        init_pos = np.asarray(handle['positions_initial_A'][:n], dtype=np.float64)
    graphs6 = torch.load(EXP / 'data/val.pt')[:n]
    for graph in graphs6:
        graph.molecule_ids = torch.as_tensor(molecules, dtype=torch.long)
    # R3 4.5 A graphs, same validation order.
    cfg = json.loads((R3_RUN / 'config.json').read_text())
    graphs45 = read_graphs(Path(cfg['cache']), 'val', cfg)[:n]
    for graph in graphs45:
        graph.molecule_ids = torch.as_tensor(molecules, dtype=torch.long)
    # Confirm that both graph sets carry the same labels.
    label_check = float(np.max(np.abs(
        graphs6[0].displacements.numpy() - graphs45[0].displacements.numpy())))
    result = dict(
        validation_states=n, label_order_check_max_abs_A=label_check,
        cutoff_r3_45=4.5, cutoff_official_6=6.0,
        models={})

    def evaluate_r3(name, path):
        torch.set_default_dtype(torch.float32)
        model, saved, cutoff = load_r3('water', path)
        model.eval()
        pred_disp, pred_vel = [], []
        with torch.no_grad():
            for start in range(0, n, 8):
                batch = Batch.from_data_list(
                    [g.to(device) for g in graphs45[start:start + 8]])
                out = model(batch)
                pred_disp.append(out['displacements'].cpu().numpy())
                pred_vel.append(out['velocities'].cpu().numpy())
        return (np.concatenate(pred_disp).reshape(n, -1, 3),
                np.concatenate(pred_vel).reshape(n, -1, 3), dict(
                    checkpoint=str(path), sha256=saved.get('checkpoint_sha256'),
                    kind='R3-Opt', cutoff=cutoff))

    def evaluate_six(name, model, is_upgrade=False):
        pred_disp, pred_vel = [], []
        if is_upgrade:
            model.mode = 'dynamic'
            rms = model.rms_targets.detach().cpu().numpy()
        else:
            rms = model.rms_targets.detach().cpu().numpy()
        with torch.no_grad():
            for start in range(0, n, args.six_batch_size):
                batch = Batch.from_data_list(
                    [g.to(device) for g in graphs6[start:start + args.six_batch_size]])
                out = model(batch)
                pred_disp.append(out.target[:, :3].cpu().numpy() * rms[0])
                pred_vel.append(out.target[:, 3:].cpu().numpy() * rms[1])
        return (np.concatenate(pred_disp).reshape(n, -1, 3),
                np.concatenate(pred_vel).reshape(n, -1, 3))

    for name, path in [
            ('r3_original', R3_RUN / 'best.pt'),
            ('r3_mw_best', MW_RUN / 'best.pt'),
            ('r3_mw_best_energy', MW_RUN / 'best_energy.pt')]:
        pred_disp, pred_vel, meta = evaluate_r3(name, path)
        result['models'][name] = dict(meta=meta)
        result['models'][name].update(
            displacement=mae_rmse(pred_disp - ref_disp, ref_disp),
            velocity=mae_rmse(pred_vel - ref_vel, ref_vel),
            momentum=mae_rmse(masses[None, :, None] * (pred_vel - ref_vel),
                              masses[None, :, None] * ref_vel),
            displacement_per_species=per_species(
                pred_disp - ref_disp, ref_disp, z),
            velocity_per_species=per_species(
                pred_vel - ref_vel, ref_vel, z),
            ballistic_displacement=mae_rmse(
                (pred_disp - 5.0 * init_vel) - (ref_disp - 5.0 * init_vel),
                ref_disp - 5.0 * init_vel),
            ballistic_velocity=mae_rmse(
                (pred_vel - init_vel) - (ref_vel - init_vel),
                ref_vel - init_vel),
            bonds=bond_metrics(init_pos[:n] + pred_disp, init_pos[:n] + ref_disp,
                               init_pos[:n], cell, z, molecules),
        )
    # Published TrajCast and upgraded initial.
    torch.set_default_dtype(torch.float64)
    published, state = torch.load(PUBLISHED, map_location='cpu',
                                  weights_only=False), None
    from r0_water_response import load_published
    p_model, p_state = load_published(PUBLISHED, device)
    pd_pred, pv_pred = evaluate_six('published', p_model)
    result['models']['published_trajcast'] = dict(
        meta=dict(checkpoint=str(PUBLISHED),
                  sha256=__import__('hashlib').sha256(PUBLISHED.read_bytes()).hexdigest(),
                  kind='official TrajCast', cutoff=6.0))
    result['models']['published_trajcast'].update(
        displacement=mae_rmse(pd_pred - ref_disp, ref_disp),
        velocity=mae_rmse(pv_pred - ref_vel, ref_vel),
        momentum=mae_rmse(masses[None, :, None] * (pv_pred - ref_vel),
                          masses[None, :, None] * ref_vel),
        displacement_per_species=per_species(pd_pred - ref_disp, ref_disp, z),
        velocity_per_species=per_species(pv_pred - ref_vel, ref_vel, z),
        ballistic_displacement=mae_rmse(
            (pd_pred - 5.0 * init_vel) - (ref_disp - 5.0 * init_vel),
            ref_disp - 5.0 * init_vel),
        ballistic_velocity=mae_rmse(
            (pv_pred - init_vel) - (ref_vel - init_vel),
            ref_vel - init_vel),
        bonds=bond_metrics(init_pos[:n] + pd_pred, init_pos[:n] + ref_disp,
                           init_pos[:n], cell, z, molecules),
    )
    up_model, up_state = load_upgrade(device)
    up_disp, up_vel = [], []
    up_model.mode = 'dynamic'
    with torch.no_grad():
        for start in range(0, n, 8):
            batch = Batch.from_data_list(
                [g.to(device) for g in graphs6[start:start + 8]])
            out = up_model(batch)
            up_disp.append(out.target[:, :3].cpu().numpy() * up_model.rms_targets[0].item())
            up_vel.append(out.target[:, 3:].cpu().numpy() * up_model.rms_targets[1].item())
    up_disp = np.concatenate(up_disp).reshape(n, -1, 3)
    up_vel = np.concatenate(up_vel).reshape(n, -1, 3)
    result['models']['upgraded_initial'] = dict(
        meta=dict(checkpoint=str(PUBLISHED), kind='DSRT upgrade, zero-init dynamic',
                  cutoff=6.0,
                  parameters=sum(p.numel() for p in up_model.parameters()),
                  new_parameters=sum(p.numel() for name, p in up_model.named_parameters()
                                     if name.startswith(('mid_', 'relation_', 'dynamic_')))),
        displacement=mae_rmse(up_disp - ref_disp, ref_disp),
        velocity=mae_rmse(up_vel - ref_vel, ref_vel),
        momentum=mae_rmse(masses[None, :, None] * (up_vel - ref_vel),
                          masses[None, :, None] * ref_vel),
        displacement_per_species=per_species(up_disp - ref_disp, ref_disp, z),
        velocity_per_species=per_species(up_vel - ref_vel, ref_vel, z),
        ballistic_displacement=mae_rmse(
            (up_disp - 5.0 * init_vel) - (ref_disp - 5.0 * init_vel),
            ref_disp - 5.0 * init_vel),
        ballistic_velocity=mae_rmse(
            (up_vel - init_vel) - (ref_vel - init_vel),
            ref_vel - init_vel),
        bonds=bond_metrics(init_pos[:n] + up_disp, init_pos[:n] + ref_disp,
                           init_pos[:n], cell, z, molecules),
    )
    random_model = load_random(device)
    random_model.mode = 'dynamic'
    rnd_disp, rnd_vel = [], []
    with torch.no_grad():
        for start in range(0, n, args.six_batch_size):
            batch = Batch.from_data_list(
                [g.to(device) for g in graphs6[start:start + args.six_batch_size]])
            out = random_model(batch)
            rnd_disp.append(out.target[:, :3].cpu().numpy() * random_model.rms_targets[0].item())
            rnd_vel.append(out.target[:, 3:].cpu().numpy() * random_model.rms_targets[1].item())
    rnd_disp = np.concatenate(rnd_disp).reshape(n, -1, 3)
    rnd_vel = np.concatenate(rnd_vel).reshape(n, -1, 3)
    result['models']['upgraded_random_initial'] = dict(
        meta=dict(kind='DSRT upgrade, random initialization', cutoff=6.0,
                  parameters=sum(p.numel() for p in random_model.parameters()),
                  new_parameters=sum(p.numel() for name, p in random_model.named_parameters()
                                     if name.startswith(('mid_', 'relation_', 'dynamic_')))),
        displacement=mae_rmse(rnd_disp - ref_disp, ref_disp),
        velocity=mae_rmse(rnd_vel - ref_vel, ref_vel),
        momentum=mae_rmse(masses[None, :, None] * (rnd_vel - ref_vel),
                          masses[None, :, None] * ref_vel),
        displacement_per_species=per_species(rnd_disp - ref_disp, ref_disp, z),
        velocity_per_species=per_species(rnd_vel - ref_vel, ref_vel, z),
        ballistic_displacement=mae_rmse(
            (rnd_disp - 5.0 * init_vel) - (ref_disp - 5.0 * init_vel),
            ref_disp - 5.0 * init_vel),
        ballistic_velocity=mae_rmse(
            (rnd_vel - init_vel) - (ref_vel - init_vel),
            ref_vel - init_vel),
        bonds=bond_metrics(init_pos[:n] + rnd_disp, init_pos[:n] + ref_disp,
                           init_pos[:n], cell, z, molecules),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({
        name: dict(disp=model['displacement']['rmse'],
                   vel=model['velocity']['rmse'],
                   bonds=model['bonds']['bond_length']['mae'])
        for name, model in result['models'].items()}, indent=2))


if __name__ == '__main__':
    main()
