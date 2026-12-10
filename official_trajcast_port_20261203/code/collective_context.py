"""Lightweight collective-context branch for the next DSRT version.

This module is an opt-in prototype. It does not alter the frozen v1 model or
checkpoints. The local equivariant backbone remains responsible for chemistry;
this branch pools atom states into a small spatial grid, exchanges information
among the bins, and broadcasts an equivariant residual back to atoms.
"""

from __future__ import annotations

import torch
from torch import nn


class CollectiveContext(nn.Module):
    def __init__(self, scalar_channels: int, vector_channels: int,
                 bins_per_dim: int = 2, hidden_channels: int = 64):
        super().__init__()
        self.bins_per_dim = int(bins_per_dim)
        self.n_bins = self.bins_per_dim ** 3
        self.scalar_channels = int(scalar_channels)
        self.vector_channels = int(vector_channels)
        self.hidden = int(hidden_channels)
        self.scalar_in = nn.Linear(scalar_channels, self.hidden)
        self.update = nn.Sequential(
            nn.Linear(self.hidden * 2, self.hidden), nn.SiLU(),
            nn.Linear(self.hidden, self.hidden), nn.SiLU())
        self.to_scalar = nn.Linear(self.hidden, scalar_channels)
        self.to_vector_gate = nn.Linear(self.hidden, vector_channels)
        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, scalar: torch.Tensor, vector: torch.Tensor,
                positions: torch.Tensor, batch: torch.Tensor,
                cell: torch.Tensor):
        """Return (delta_scalar [N,Ds], delta_vector [N,3,Dv]).

        ``cell`` is [G,3,3]; ``batch`` is [N]. Vector features transform under
        rotation because they are pooled/broadcast without learned xyz mixing.
        """
        delta_s = torch.zeros_like(scalar)
        delta_v = torch.zeros_like(vector)
        n_graph = int(batch.max()) + 1
        for graph in range(n_graph):
            idx = torch.where(batch == graph)[0]
            if len(idx) == 0:
                continue
            frac = positions[idx] @ torch.linalg.inv(cell[graph])
            bins = torch.floor(frac * self.bins_per_dim).long()
            bins = bins.clamp(0, self.bins_per_dim - 1)
            bin_id = (bins[:, 0] * self.bins_per_dim * self.bins_per_dim
                      + bins[:, 1] * self.bins_per_dim + bins[:, 2])
            pooled_s = torch.zeros(self.n_bins, self.scalar_channels,
                                   device=scalar.device, dtype=scalar.dtype)
            pooled_v = torch.zeros(self.n_bins, 3, self.vector_channels,
                                   device=scalar.device, dtype=scalar.dtype)
            count = torch.zeros(self.n_bins, device=scalar.device,
                                dtype=scalar.dtype)
            pooled_s.index_add_(0, bin_id, scalar[idx])
            pooled_v.index_add_(0, bin_id, vector[idx])
            count.index_add_(0, bin_id, torch.ones_like(bin_id, dtype=scalar.dtype))
            valid = count > 0
            pooled_s[valid] /= count[valid, None]
            pooled_v[valid] /= count[valid, None, None]
            token = self.scalar_in(pooled_s)
            global_s = token[valid].mean(0, keepdim=True).expand(self.n_bins, -1)
            updated = self.update(torch.cat([token, global_s], dim=-1))
            delta_s[idx] = self.to_scalar(updated)[bin_id]
            gate = torch.sigmoid(self.to_vector_gate(updated))[bin_id]
            delta_v[idx] = gate[:, None, :] * pooled_v[bin_id]
        return delta_s, delta_v
