"""Water 5 fs transition graphs with genuine 2.5 fs midpoint labels."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch_geometric.data import Data

from periodic import PeriodicGraphBuilder
from trajcast.data.atomic_graph import AtomicGraph

DATA = Path('/data1/wyd/research/foundation_mlip_adaptation/data/smdp_reference_md_v1')
TRANSITIONS = DATA / 'water/transitions/5fs'
CUTOFF = 6.0
SPECIES = {1: 0, 8: 1}


def _wrap(q, cell):
    fractional = q @ np.linalg.inv(cell)
    return (fractional - np.floor(fractional)) @ cell


def _graph(q, v, dq, vf, mid_dq, mid_vf, cell, z, masses,
           builder: PeriodicGraphBuilder):
    qw = _wrap(q, cell)
    edges, shifts = builder.one(qw, cell)
    edge_index = np.stack([edges[1], edges[0]])  # receiver, sender
    graph = AtomicGraph(
        pos=torch.tensor(qw, dtype=torch.float64),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        shifts=torch.tensor(shifts, dtype=torch.float64),
        cell=torch.tensor(cell, dtype=torch.float64),
        pbc=torch.tensor([True, True, True]),
        atomic_numbers=torch.tensor(z, dtype=torch.long).reshape(-1, 1),
        atomic_masses=torch.tensor(masses, dtype=torch.float64).reshape(-1, 1),
        total_mass=torch.tensor(masses.sum(), dtype=torch.float64),
        velocities=torch.tensor(v, dtype=torch.float64),
        displacements=torch.tensor(dq, dtype=torch.float64),
        update_velocities=torch.tensor(vf, dtype=torch.float64),
        mid_displacements=torch.tensor(mid_dq, dtype=torch.float64),
        mid_update_velocities=torch.tensor(mid_vf, dtype=torch.float64),
        atom_types=torch.tensor(
            [SPECIES[int(x)] for x in z], dtype=torch.long).reshape(-1, 1),
        cutoff_radius=CUTOFF,
        timestep=torch.tensor([5.0], dtype=torch.float64),
    )
    graph.compute_edge_vectors()
    return graph


def load_split(split: str, max_samples: int | None = None):
    path = TRANSITIONS / f'{split}.h5'
    with h5py.File(path) as handle:
        n = int(handle.attrs['n_samples'])
        if max_samples:
            n = min(n, int(max_samples))
        arrays = dict(
            q=np.asarray(handle['positions_initial_A'][:n], dtype=np.float64),
            v=np.asarray(handle['velocities_initial_A_per_fs'][:n], dtype=np.float64),
            dq=np.asarray(handle['delta_positions_A'][:n], dtype=np.float64),
            vf=np.asarray(handle['velocities_final_A_per_fs'][:n], dtype=np.float64),
            mid_dq=(np.asarray(handle['positions_midpoint_A'][:n], dtype=np.float64)
                    - np.asarray(handle['positions_initial_A'][:n], dtype=np.float64)),
            mid_vf=np.asarray(handle['velocities_midpoint_A_per_fs'][:n], dtype=np.float64),
            cell=np.asarray(handle['cell_A'][:n], dtype=np.float64),
        )
        z = np.asarray(handle['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(handle['masses_u'][:], dtype=np.float64)
    graphs = []
    builder = PeriodicGraphBuilder(CUTOFF)
    for i in range(n):
        graphs.append(_graph(
            arrays['q'][i], arrays['v'][i], arrays['dq'][i], arrays['vf'][i],
            arrays['mid_dq'][i], arrays['mid_vf'][i],
            arrays['cell'][i], z, masses, builder))
    scales = dict(
        displacement_rms=float(np.sqrt(np.mean(arrays['dq'] ** 2))),
        velocity_rms=float(np.sqrt(np.mean(arrays['vf'] ** 2))),
        midpoint_displacement_rms=float(np.sqrt(np.mean(arrays['mid_dq'] ** 2))),
        midpoint_velocity_rms=float(np.sqrt(np.mean(arrays['mid_vf'] ** 2))),
        samples=n,
    )
    return graphs, scales


def relation_stats(graphs, max_graphs: int = 256):
    values = []
    for graph in graphs[:max_graphs]:
        sender = graph.edge_index[1]
        receiver = graph.edge_index[0]
        d0 = graph.edge_vectors
        dm = d0 + graph.mid_displacements[sender] - graph.mid_displacements[receiver]
        u0 = graph.velocities[sender] - graph.velocities[receiver]
        um = (graph.mid_update_velocities[sender]
              - graph.mid_update_velocities[receiver])
        r0 = torch.linalg.norm(d0, dim=-1).clamp_min(1e-8)
        rm = torch.linalg.norm(dm, dim=-1).clamp_min(1e-8)
        rad0 = (u0 * d0).sum(-1) / r0
        radm = (um * dm).sum(-1) / rm
        speed0 = torch.linalg.norm(u0, dim=-1)
        speedm = torch.linalg.norm(um, dim=-1)
        corr = (d0 * dm).sum(-1) / (r0 * rm)
        delta_d = torch.linalg.norm(dm - d0, dim=-1)
        values.append(torch.stack([
            r0, rm, rm - r0, rad0, radm, speed0, speedm, corr, delta_d], -1))
    values = torch.cat(values, 0).double()
    return dict(
        mean=values.mean(0).tolist(),
        std=values.std(0).clamp_min(1e-8).tolist(),
        edges=int(values.shape[0]),
    )


def save_graphs(graphs, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, path)
