"""Local relative-motion supervision for DSRT endpoint training.

The edge set is determined once from the initial geometry by a configured
species pair and distance cutoff.  Water uses intramolecular O-H; Quartz uses
first-neighbour Si-O.  The loss compares relative displacement increments and
relative endpoint velocities on those edges, without mass weighting.
"""

from __future__ import annotations

import torch


def _cell_for_graph(cell: torch.Tensor, graph: int, n_graph: int):
    if cell.ndim == 2:
        if cell.shape == (3, 3):
            return cell
        if cell.shape[0] == 3 * n_graph:
            return cell.reshape(n_graph, 3, 3)[graph]
        raise ValueError(f"unexpected cell shape {tuple(cell.shape)}")
    if cell.shape[0] != n_graph:
        raise ValueError(f"unexpected cell shape {tuple(cell.shape)}")
    return cell[graph]


def local_edge_index(pos: torch.Tensor, numbers: torch.Tensor,
                     cell: torch.Tensor, batch: torch.Tensor,
                     first: int, second: int, cutoff: float) -> torch.Tensor:
    """Return [2,E] global node indices for initial-geometry local pairs.

    Edges are undirected species pairs (first, second); periodic minimum-image
    distances are used, so a pair crossing a cell boundary is still found.
    """
    numbers = numbers.reshape(-1)
    n_graph = int(batch.max()) + 1
    out_i, out_j = [], []
    for graph in range(n_graph):
        nodes = torch.where(batch == graph)[0]
        if nodes.numel() == 0:
            continue
        z = numbers[nodes]
        i_local = torch.where(z == first)[0]
        j_local = torch.where(z == second)[0]
        if i_local.numel() == 0 or j_local.numel() == 0:
            continue
        cell_g = _cell_for_graph(cell, graph, n_graph).to(pos.dtype)
        delta = pos[nodes[i_local]][:, None, :] - pos[nodes[j_local]][None, :, :]
        frac = delta @ torch.linalg.inv(cell_g)
        frac = frac - torch.round(frac)
        delta = frac @ cell_g
        distance = torch.linalg.norm(delta, dim=-1)
        hit = torch.nonzero(distance < cutoff, as_tuple=False)
        if hit.numel() == 0:
            continue
        out_i.append(nodes[i_local[hit[:, 0]]])
        out_j.append(nodes[j_local[hit[:, 1]]])
    if not out_i:
        return torch.empty(2, 0, dtype=torch.long, device=pos.device)
    return torch.stack([torch.cat(out_i), torch.cat(out_j)], dim=0)


def relative_motion_rms(graphs, first: int, second: int, cutoff: float):
    """TRAIN-only RMS of local relative displacement and velocity labels."""
    sum_q = 0.0
    sum_v = 0.0
    count = 0
    for graph in graphs:
        batch = torch.zeros(len(graph.pos), dtype=torch.long, device=graph.pos.device)
        edges = local_edge_index(graph.pos, graph.atomic_numbers.reshape(-1),
                                 graph.cell, batch, first, second, cutoff)
        if edges.shape[1] == 0:
            continue
        i, j = edges
        dq = graph.displacements[i] - graph.displacements[j]
        dv = graph.update_velocities[i] - graph.update_velocities[j]
        sum_q += float(dq.square().sum())
        sum_v += float(dv.square().sum())
        count += int(edges.shape[1])
    if count == 0:
        raise ValueError("no local relative-motion edges in TRAIN")
    return (sum_q / count) ** 0.5, (sum_v / count) ** 0.5


def relative_motion_loss(output, batch, first: int, second: int, cutoff: float,
                         rms_position: float, rms_velocity: float):
    """Mean local relative displacement + velocity error, unweighted by mass."""
    edges = local_edge_index(batch.pos, batch.atomic_numbers.reshape(-1),
                             batch.cell, batch.batch, first, second, cutoff)
    if edges.shape[1] == 0:
        zero = output["displacements"].sum() * 0.0
        return zero, dict(relative=zero, relative_position=zero,
                          relative_velocity=zero, relative_edges=0)
    i, j = edges
    pred_q = output["displacements"][i] - output["displacements"][j]
    true_q = batch.displacements[i] - batch.displacements[j]
    pred_v = output["velocities"][i] - output["velocities"][j]
    true_v = batch.update_velocities[i] - batch.update_velocities[j]
    pos = ((pred_q - true_q) / rms_position).square().mean()
    vel = ((pred_v - true_v) / rms_velocity).square().mean()
    loss = 0.5 * (pos + vel)
    return loss, dict(relative=loss, relative_position=pos,
                      relative_velocity=vel, relative_edges=int(edges.shape[1]))
