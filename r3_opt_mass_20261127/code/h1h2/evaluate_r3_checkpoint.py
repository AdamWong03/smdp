"""Endpoint and validation-energy evaluation for an arbitrary R3 checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from train_relational import (build_model, dataset_system, evaluate,
                              read_graphs)
from validation_energy import ValidationEnergy


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--energy-samples', type=int, default=32)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads((args.run / 'config.json').read_text())
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    graphs = read_graphs(Path(cfg['cache']), args.split, cfg)
    rms = saved.get('config', {}).get('normalization', {}).get(
        'rms_targets', saved.get('model', {}).get('rms_targets'))
    if rms is None:
        rms = json.loads((args.run / 'metadata.json').read_text())[
            'normalization_train_only']
    model = build_model(cfg, tuple(rms), None).to(device)
    model.load_state_dict(saved['model'])
    loader = DataLoader(graphs, batch_size=cfg['batch_size'], shuffle=False)
    mass_scales = (saved.get('config', {}).get('normalization', {})
                   .get('mass_weighted', {}).get('rms_targets'))
    loss_cfg = cfg.get('loss') or {}
    result = evaluate(
        model, loader, device, cfg['precision'], cfg.get('selection'),
        dataset_system(cfg), loss_cfg=loss_cfg,
        mode_rms=cfg.get('normalization', {}).get('mode_rms'),
        proposal_weight=cfg['proposal_weight'], mass_scales=mass_scales)
    if args.split == 'val':
        energy = ValidationEnergy(
            dataset_system(cfg), graphs, samples=args.energy_samples,
            seed=int(cfg['seed']) + 101, device=device,
            precision=cfg['precision'])
        try:
            result['validation_energy'] = energy.evaluate(model)
        finally:
            energy.close()
    result.update(
        checkpoint=str(args.checkpoint), run=str(args.run), split=args.split,
        epoch=int(saved.get('epoch', -1)) + 1,
        optimizer_steps=saved.get('optimizer_steps'),
        config=cfg, rms_targets=list(rms),
        mass_weighted_scales=mass_scales,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in result if k not in (
        'config', 'validation_energy')}, indent=2), flush=True)
    if 'validation_energy' in result:
        print('energy', json.dumps({
            k: result['validation_energy'][k] for k in
            ('pe_error_eV', 'ke_error_eV', 'total_energy_error_eV',
             'mean_abs_per_atom_eV')}), flush=True)


if __name__ == '__main__':
    main()
