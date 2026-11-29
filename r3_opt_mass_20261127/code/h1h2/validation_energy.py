"""Offline validation energy diagnostics for R3-Opt checkpoints.

This module is never called by the neural propagator or by autonomous rollouts.
It evaluates reference potential energy only on held-out validation endpoints,
for checkpoint diagnostics/selection.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from physics.units import KINETIC_TO_EV

WATER_TOPOLOGY = Path(
    "/data1/wyd/research/foundation_mlip_adaptation/data/"
    "smdp_reference_md_v1/water/equilibration/snapshots/water_5.data")


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    return dict(mean=float(values.mean()),
                mean_abs=float(np.abs(values).mean()),
                rmse=float(np.sqrt(np.mean(values ** 2))),
                std=float(values.std()),
                min=float(values.min()), max=float(values.max()))


class ValidationEnergy:
    def __init__(self, system, graphs, samples=64, seed=20261127,
                 device="cuda", precision="fp32"):
        self.system = system
        self.device = torch.device(device)
        self.precision = precision
        g = torch.Generator().manual_seed(seed)
        idx = torch.randperm(len(graphs), generator=g)[:samples].tolist()
        self.graphs = [graphs[i] for i in idx]
        self.indices = idx
        self.calculator = None
        self._build_calculator()

    def _build_calculator(self):
        if self.system == "water":
            from physics.spcfw import WaterReference
            g0 = self.graphs[0]
            cell = g0.cell.cpu().numpy()
            if cell.ndim == 1:
                cell = cell.reshape(3, 3)
            z = g0.atomic_numbers.reshape(-1).cpu().numpy().astype(int)
            self.calculator = WaterReference(str(WATER_TOPOLOGY), cell, z)
            self._close = self.calculator.close
            self._eval = lambda q, cell, z: float(
                self.calculator.evaluate(q)["pe"])
        elif self.system == "quartz":
            from ase import Atoms
            from physics import bks
            self._bks = bks
            self._ase = Atoms
            self._lammps = bks.make_calculator()
            self._atoms = None
            self._close = lambda: self._lammps.lmp.close()
            def evaluate(q, cell, z):
                if self._atoms is None:
                    self._atoms = Atoms(numbers=z, positions=q,
                                        cell=cell, pbc=True)
                else:
                    self._atoms.set_positions(q)
                    self._atoms.set_cell(cell)
                    self._atoms.pbc = True
                return float(bks.energy(self._atoms, self._lammps)[0])
            self._eval = evaluate
        else:
            raise ValueError(self.system)

    @torch.no_grad()
    def evaluate(self, model):
        model.eval()
        loader = DataLoader(self.graphs, batch_size=8, shuffle=False)
        rows = []
        for batch in loader:
            batch = batch.to(self.device)
            out = model(batch)
            for i in range(batch.num_graphs):
                mask = batch.batch == i
                cell = batch.cell
                if cell.ndim == 3:
                    cell_i = cell[i].cpu().numpy()
                elif cell.shape == (3, 3):
                    cell_i = cell.cpu().numpy()
                else:
                    cell_i = cell.reshape(-1, 3, 3)[i].cpu().numpy()
                z = batch.atomic_numbers.reshape(-1)[mask].cpu().numpy().astype(int)
                masses = batch.atomic_masses.reshape(-1)[mask].cpu().numpy()
                q_pred = out["positions"][mask].cpu().numpy().astype(np.float64)
                q_ref = (batch.pos[mask] + batch.displacements[mask]
                         ).cpu().numpy().astype(np.float64)
                v_pred = out["velocities"][mask].cpu().numpy().astype(np.float64)
                v_ref = batch.update_velocities[mask].cpu().numpy().astype(np.float64)
                pe_pred = self._eval(q_pred, cell_i, z)
                pe_ref = self._eval(q_ref, cell_i, z)
                ke_pred = 0.5 * KINETIC_TO_EV * np.sum(
                    masses[:, None] * v_pred ** 2)
                ke_ref = 0.5 * KINETIC_TO_EV * np.sum(
                    masses[:, None] * v_ref ** 2)
                rows.append(dict(
                    pe_pred=pe_pred, pe_ref=pe_ref,
                    ke_pred=ke_pred, ke_ref=ke_ref,
                    total_pred=pe_pred + ke_pred,
                    total_ref=pe_ref + ke_ref))
        pe = np.array([r["pe_pred"] - r["pe_ref"] for r in rows])
        ke = np.array([r["ke_pred"] - r["ke_ref"] for r in rows])
        total = np.array([r["total_pred"] - r["total_ref"] for r in rows])
        return dict(
            samples=len(rows), indices=self.indices,
            pe_error_eV=_stats(pe), ke_error_eV=_stats(ke),
            total_energy_error_eV=_stats(total),
            mean_abs_per_atom_eV=float(np.abs(total).mean() /
                                      len(self.graphs[0].pos)),
            rows=rows,
        )

    def close(self):
        self._close()
