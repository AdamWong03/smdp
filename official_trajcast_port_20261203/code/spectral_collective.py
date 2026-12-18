"""Periodic spectral collective-context module for DSRT-C v2.

The module is evaluated once between the proposal head and the refinement
blocks.  It aggregates proposal-stage scalar/vector states and the predicted
endpoint velocity into reciprocal-space coefficients, applies learned radial
filters, and reconstructs an equivariant residual at the predicted endpoint
positions.  The final residual projections are zero-initialized so a v1
checkpoint with the module enabled reproduces the v1 output exactly at step 0.

The implementation keeps the mathematically specified real sine/cosine
aggregation.  Batched graphs with equal atom counts share one set of tensor
operations; unequal batches fall back to a per-graph loop.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def mass_center(x: torch.Tensor, masses: torch.Tensor, batch: torch.Tensor):
    """Mass-weighted mean per graph for [N,3] vectors."""
    n_graph = int(batch.max()) + 1
    total = torch.zeros(n_graph, device=x.device, dtype=x.dtype)
    total.index_add_(0, batch, masses.to(x.dtype))
    out = torch.zeros(n_graph, 3, device=x.device, dtype=x.dtype)
    out.index_add_(0, batch, masses[:, None].to(x.dtype) * x)
    return out / total[:, None].clamp_min(1e-12)


_MODE_CACHE = {}
_BATCH_MODE_CACHE = {}

SPECTRAL_OPERATORS = {"relative", "spectral_fixed_physical"}


def _modes_for_cell_cpu(cell_cpu: torch.Tensor, max_index: int = 4,
                        operator: str = "relative",
                        physical_cutoff: float | None = None) -> torch.Tensor:
    """Complete +/- reciprocal set for one cell, sorted deterministically.

    ``operator='relative'`` preserves the frozen DSRT-C v2 definition
    ``|k| <= 2*k_min(cell)`` enumerated on ``[-max_index, max_index]^3``.

    ``operator='spectral_fixed_physical'`` uses the explicit physical cutoff
    (units A^-1) defined once from the training cell.  The integer enumeration
    range is derived safely from the target cell lattice vectors:
    since ``n_i = k . a_i / (2*pi)``, ``|n_i| <= cutoff * ||a_i|| / (2*pi)``.
    This enumerates every reciprocal lattice point inside the cutoff without a
    fixed ``max_index`` cap.
    """
    reciprocal = 2.0 * math.pi * torch.linalg.inv(cell_cpu).T
    if operator == "relative":
        if physical_cutoff is not None:
            raise ValueError("physical_cutoff is only valid for fixed operator")
        rng = torch.arange(-max_index, max_index + 1, dtype=torch.float64)
        grid = torch.stack(
            torch.meshgrid(rng, rng, rng, indexing="ij"), dim=-1).reshape(-1, 3)
        grid = grid[(grid != 0).any(dim=-1)]
        vectors = grid @ reciprocal
        magnitudes = torch.linalg.norm(vectors, dim=-1)
        nonzero = magnitudes > 1e-12
        kmin = magnitudes[nonzero].min()
        selected = nonzero & (magnitudes <= 2.0 * kmin + 1e-9)
    elif operator == "spectral_fixed_physical":
        if physical_cutoff is None or not (float(physical_cutoff) > 0):
            raise ValueError(
                "spectral_fixed_physical requires a positive physical_cutoff")
        cutoff = float(physical_cutoff)
        lattice = cell_cpu.double()
        bounds = []
        for i in range(3):
            norm = float(torch.linalg.norm(lattice[i]))
            bounds.append(int(math.ceil(cutoff * norm / (2.0 * math.pi) + 1e-9)))
        ranges = [torch.arange(-b, b + 1, dtype=torch.float64)
                  for b in bounds]
        grid = torch.stack(
            torch.meshgrid(*ranges, indexing="ij"), dim=-1).reshape(-1, 3)
        grid = grid[(grid != 0).any(dim=-1)]
        vectors = grid @ reciprocal
        magnitudes = torch.linalg.norm(vectors, dim=-1)
        nonzero = magnitudes > 1e-12
        # FP32 graph cells (upcast to FP64 in reciprocal_modes) can perturb
        # boundary-shell magnitudes by ~1e-7; include the intended boundary
        # shell with a relative tolerance tied to the explicit cutoff.
        tol = max(1e-9, 1e-6 * cutoff)
        selected = nonzero & (magnitudes <= cutoff + tol)
    else:
        raise ValueError(f"unknown spectral operator: {operator}")
    vectors = vectors[selected]
    magnitudes = magnitudes[selected]
    order = sorted(
        range(len(magnitudes)),
        key=lambda i: (round(float(magnitudes[i]), 8),
                       tuple(grid[selected][i].tolist())),
    )
    return vectors[order]


def _mode_key(cell_cpu, max_index, operator, physical_cutoff):
    key = [operator,
           tuple(torch.round(cell_cpu.reshape(-1), decimals=8).tolist())]
    if operator == "relative":
        key.append(int(max_index))
    else:
        key.append(round(float(physical_cutoff), 12))
    return tuple(key)


def reciprocal_modes(cell: torch.Tensor, max_index: int = 4,
                     operator: str = "relative",
                     physical_cutoff: float | None = None):
    """Complete positive/negative reciprocal-vector set for one cell.

    ``cell`` has lattice vectors as rows.  The mode set depends on the cell
    geometry and on all operator/cutoff configuration and is cached; no GPU
    sync is performed after the first lookup for a given configuration.
    """
    cell_cpu = cell.detach().to(device="cpu", dtype=torch.float64)
    key = _mode_key(cell_cpu, max_index, operator, physical_cutoff)
    cached = _MODE_CACHE.get(key)
    if cached is None:
        cached = _modes_for_cell_cpu(
            cell_cpu, max_index=max_index, operator=operator,
            physical_cutoff=physical_cutoff)
        _MODE_CACHE[key] = cached
    return cached.to(device=cell.device, dtype=cell.dtype)


def reciprocal_modes_batched(cell: torch.Tensor, max_index: int = 4,
                             operator: str = "relative",
                             physical_cutoff: float | None = None):
    """Return [G,K,3] if all graphs share one mode count, else ``None``.

    The whole cell stack plus operator/cutoff configuration is hashed in one
    host transfer, so a fixed-cell batch costs one small copy.
    """
    cell_cpu = cell.detach().to(device="cpu", dtype=torch.float64)
    if cell_cpu.ndim == 2:
        cell_cpu = cell_cpu.unsqueeze(0)
    key = (operator, int(max_index),
           round(float(physical_cutoff), 12)
           if physical_cutoff is not None else None,
           tuple(torch.round(cell_cpu.reshape(-1), decimals=8).tolist()))
    if key not in _BATCH_MODE_CACHE:
        modes = [_modes_for_cell_cpu(
            item, max_index=max_index, operator=operator,
            physical_cutoff=physical_cutoff) for item in cell_cpu]
        if len({tuple(item.shape) for item in modes}) == 1:
            _BATCH_MODE_CACHE[key] = torch.stack(modes)
        else:
            _BATCH_MODE_CACHE[key] = None
    cached = _BATCH_MODE_CACHE[key]
    if cached is None:
        return None
    return cached.to(device=cell.device, dtype=cell.dtype)


class SpectralCollective(nn.Module):
    def __init__(self, scalar_channels: int, vector_channels: int,
                 collective_scalar_channels: int = 16,
                 collective_vector_channels: int = 8,
                 mode: str = "spectral_future",
                 spectral_operator: str = "relative",
                 physical_cutoff: float | None = None,
                 normalization_mode_count: int | None = None,
                 training_cell=None,
                 position_source: str | None = None,
                 velocity_source: str | None = None,
                 normalization_mode: str = "training_cell"):
        super().__init__()
        if mode not in {"spectral_future", "spectral_current"}:
            raise ValueError("mode must be spectral_future or spectral_current")
        if spectral_operator not in SPECTRAL_OPERATORS:
            raise ValueError(f"unknown spectral_operator: {spectral_operator}")
        if position_source is None:
            position_source = "proposed" if mode == "spectral_future" else "current"
        if velocity_source is None:
            velocity_source = "proposed" if mode == "spectral_future" else "current"
        if position_source not in {"current", "proposed"}:
            raise ValueError("position_source must be current or proposed")
        if velocity_source not in {"current", "proposed"}:
            raise ValueError("velocity_source must be current or proposed")
        if normalization_mode not in {"training_cell", "current_cell"}:
            raise ValueError("normalization_mode must be training_cell or current_cell")
        if (spectral_operator == "relative" and
                normalization_mode != "training_cell"):
            raise ValueError("current_cell normalization is only defined for "
                             "spectral_fixed_physical")
        self.mode = mode
        self.position_source = position_source
        self.velocity_source = velocity_source
        self.normalization_mode = normalization_mode
        self.spectral_operator = spectral_operator
        self.physical_cutoff = (None if physical_cutoff is None
                                else float(physical_cutoff))
        self.normalization_mode_count = (None if normalization_mode_count is None
                                         else int(normalization_mode_count))
        self.training_cell = None
        if spectral_operator == "spectral_fixed_physical":
            if self.physical_cutoff is None or not (self.physical_cutoff > 0):
                raise ValueError("spectral_fixed_physical requires explicit "
                                 "positive physical_cutoff")
            if (self.normalization_mode_count is None
                    or self.normalization_mode_count <= 0):
                raise ValueError("spectral_fixed_physical requires explicit "
                                 "positive normalization_mode_count (K_train)")
            if training_cell is None:
                raise ValueError("spectral_fixed_physical requires explicit "
                                 "training_cell")
            tc = torch.as_tensor(training_cell, dtype=torch.float64)
            if tc.shape != (3, 3):
                raise ValueError("training_cell must be 3x3")
            train_modes = _modes_for_cell_cpu(
                tc, operator="spectral_fixed_physical",
                physical_cutoff=self.physical_cutoff)
            if train_modes.shape[0] != self.normalization_mode_count:
                raise ValueError(
                    "normalization_mode_count does not match modes selected "
                    f"on training_cell: {train_modes.shape[0]} vs "
                    f"{self.normalization_mode_count}")
            self.training_cell = tc.tolist()
        else:
            if (self.physical_cutoff is not None
                    or self.normalization_mode_count is not None):
                raise ValueError("relative operator must not set fixed-physical "
                                 "cutoff/K_train fields")
        self.scalar_channels = int(scalar_channels)
        self.vector_channels = int(vector_channels)
        self.cs = int(collective_scalar_channels)
        self.cv = int(collective_vector_channels)
        self.s_proj = nn.Linear(scalar_channels, self.cs)
        self.v_proj = nn.Linear(vector_channels, self.cv, bias=False)
        self.vel_gate = nn.Sequential(
            nn.Linear(self.cs, 2 * self.cs), nn.SiLU(),
            nn.Linear(2 * self.cs, self.cv), nn.Tanh())
        self.s_filter = nn.Sequential(
            nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1))
        self.v_filter = nn.Sequential(
            nn.Linear(1, 16), nn.SiLU(), nn.Linear(16, 1))
        self.s_out = nn.Linear(self.cs, scalar_channels)
        self.v_out = nn.Linear(self.cv, vector_channels, bias=False)
        # Eval-only caches: the fixed cell and its mode set are reused by every
        # MD step, avoiding a host round-trip in the rollout inner loop.
        self._cell_ref = None
        self._cell_version = None
        self._modes_value = None
        self._filter_modes = None
        self._filter_values = None
        # PyG collation is graph-major by contract.  The strict check is
        # opt-in for synthetic/interleaved batches because a per-step GPU
        # comparison would add a synchronization to the MD inner loop.
        self.strict_batch_order = False
        self.reset_parameters()

    def reset_parameters(self):
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        # Exact v1 recovery at initialization.
        nn.init.zeros_(self.s_out.weight)
        nn.init.zeros_(self.s_out.bias)
        nn.init.zeros_(self.v_out.weight)

    @staticmethod
    def _mix_vector(layer: nn.Linear, vector: torch.Tensor):
        return layer(vector.transpose(-1, -2)).transpose(-1, -2)

    @staticmethod
    def _normalize_cell(cell: torch.Tensor, n_graph: int):
        if cell.ndim == 2:
            if cell.shape == (3, 3):
                return cell[None].expand(n_graph, -1, -1)
            if cell.shape[0] == 3 * n_graph:
                return cell.reshape(n_graph, 3, 3)
            raise ValueError(f'unexpected cell shape {tuple(cell.shape)}')
        if cell.shape[0] != n_graph:
            raise ValueError(f'unexpected cell shape {tuple(cell.shape)}')
        return cell

    @staticmethod
    def _tensor_version(tensor):
        # Inference-mode tensors are immutable and do not track a version
        # counter; reading _version raises RuntimeError in that mode.
        try:
            return tensor._version
        except RuntimeError:
            return None

    def _cached_modes(self, cell):
        ref = self._cell_ref
        version = self._tensor_version(cell)
        if (ref is not None and cell is ref
                and version == self._cell_version):
            return self._modes_value
        kvec = reciprocal_modes_batched(
            cell, operator=self.spectral_operator,
            physical_cutoff=self.physical_cutoff)
        if kvec is not None:
            self._cell_ref = cell
            self._cell_version = version
            self._modes_value = kvec
            self._filter_modes = None
            self._filter_values = None
        return kvec

    def _normalization(self, kvec):
        if self.spectral_operator == "spectral_fixed_physical":
            if self.normalization_mode == "current_cell":
                return float(max(1, kvec.shape[-2]))
            return float(self.normalization_mode_count)
        return float(max(1, kvec.shape[-2]))

    def _filters(self, kvec):
        if (not self.training and self._filter_modes is kvec
                and self._filter_values is not None):
            return self._filter_values
        kmag = torch.linalg.norm(kvec, dim=-1).unsqueeze(-1)
        values = (self.s_filter(kmag)[..., 0], self.v_filter(kmag)[..., 0])
        if not self.training:
            self._filter_modes = kvec
            self._filter_values = values
        return values

    def train(self, mode: bool = True):
        self._filter_modes = None
        self._filter_values = None
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs):
        self._cell_ref = None
        self._cell_version = None
        self._modes_value = None
        self._filter_modes = None
        self._filter_values = None
        super()._load_from_state_dict(*args, **kwargs)

    def _forward_batched(self, s_feat, v_feat, qc, masses, batch, cell, n_graph):
        """Fast path for equal-size graphs in a graph-major PyG batch."""
        n = s_feat.shape[0] // n_graph
        if n * n_graph != s_feat.shape[0]:
            return None
        counts = torch.bincount(batch, minlength=n_graph)
        if counts.numel() != n_graph or not bool((counts == n).all()):
            return None
        # Optional strict guard for synthetic/interleaved batches; the
        # per-graph fallback handles them when enabled.
        if self.strict_batch_order and not torch.equal(
                batch, torch.arange(n_graph, device=batch.device).repeat_interleave(n)):
            return None
        kvec = self._cached_modes(cell)
        if kvec is None:
            return None

        domain = kvec.shape[-2]
        s_b = s_feat.reshape(n_graph, n, self.cs)
        v_b = v_feat.reshape(n_graph, n, self.cv, 3)
        q_b = qc.reshape(n_graph, n, 3)
        weight = masses.reshape(n_graph, n).to(qc.dtype)
        weight = weight / weight.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        phase = torch.bmm(q_b, kvec.transpose(1, 2))
        cos = torch.cos(phase)
        sin = torch.sin(phase)
        basis = torch.cat([cos, sin], dim=-1).transpose(1, 2)  # [G, 2K, n]
        feature = torch.cat([s_b, v_b.reshape(n_graph, n, 3 * self.cv)], dim=-1)
        coefficients = torch.bmm(basis * weight[:, None, :], feature)

        fs, fv = self._filters(kvec)
        filter_all = torch.cat([
            fs[..., None].expand(n_graph, domain, self.cs),
            fv[..., None].expand(n_graph, domain, 3 * self.cv),
        ], dim=-1)
        coefficients = coefficients * torch.cat([filter_all, filter_all], dim=1)
        reconstructed = torch.bmm(basis.transpose(1, 2), coefficients)
        norm = self._normalization(kvec)
        recon_s = reconstructed[..., :self.cs] / norm
        recon_v = reconstructed[..., self.cs:].reshape(
            n_graph, n, self.cv, 3) / norm
        delta_s = self.s_out(recon_s).reshape(-1, self.scalar_channels)
        delta_v = self._mix_vector(self.v_out, recon_v).reshape(
            -1, self.vector_channels, 3)
        return delta_s, delta_v

    def _forward_graph(self, s_feat, v_feat, qc, masses, batch, cell, graph):
        idx = torch.where(batch == graph)[0]
        if len(idx) == 0:
            return
        kvec = reciprocal_modes(
            cell[graph], operator=self.spectral_operator,
            physical_cutoff=self.physical_cutoff).to(qc.dtype)
        phase = qc[idx] @ kvec.T
        cos = torch.cos(phase)
        sin = torch.sin(phase)
        weight = masses[idx].to(qc.dtype)
        weight = weight / weight.sum().clamp_min(1e-12)
        s_cos = weight[:, None] * s_feat[idx]
        a_s = cos.T @ s_cos
        b_s = sin.T @ s_cos
        v_cos = weight[:, None, None] * v_feat[idx]
        a_v = torch.einsum("nk,ncd->kcd", cos, v_cos)
        b_v = torch.einsum("nk,ncd->kcd", sin, v_cos)
        kmag = torch.linalg.norm(kvec, dim=-1, keepdim=True)
        fs = self.s_filter(kmag)[:, 0]
        fv = self.v_filter(kmag)[:, 0]
        recon_s = torch.einsum("nk,kd,k->nd", cos, a_s, fs) + \
            torch.einsum("nk,kd,k->nd", sin, b_s, fs)
        recon_v = torch.einsum("nk,kcd,k->ncd", cos, a_v, fv) + \
            torch.einsum("nk,kcd,k->ncd", sin, b_v, fv)
        norm = self._normalization(kvec)
        return idx, self.s_out(recon_s / norm), \
            self._mix_vector(self.v_out, recon_v / norm)

    def forward(self, scalar: torch.Tensor, vector: torch.Tensor,
                q_pred: torch.Tensor, vel_pred: torch.Tensor,
                q_current: torch.Tensor, vel_current: torch.Tensor,
                masses: torch.Tensor, batch: torch.Tensor,
                cell: torch.Tensor):
        """Return residual (delta_scalar, delta_vector) for every atom.

        scalar: [N,Ds]; vector: [N,Dv,3] (channels first); q/vel: [N,3];
        cell: [G,3,3].
        """
        q_use = q_pred if self.position_source == "proposed" else q_current
        vel_use = vel_pred if self.velocity_source == "proposed" else vel_current
        n_graph = int(batch.max()) + 1
        cell = self._normalize_cell(cell, n_graph)
        s_feat = self.s_proj(scalar)
        v_feat = self._mix_vector(self.v_proj, vector)
        # Fourier phases use periodic positions directly; a global translation
        # multiplies every coefficient and reconstruction by cancelling phases.
        qc = q_use
        vc = vel_use - mass_center(vel_use, masses, batch)[batch]
        # vector layout is [N, Dv, 3], channels first.
        v_feat = v_feat + vc[:, None, :] * self.vel_gate(s_feat)[:, :, None]

        batched = self._forward_batched(
            s_feat, v_feat, qc, masses, batch, cell, n_graph)
        if batched is not None:
            return batched

        delta_s = torch.zeros_like(scalar)
        delta_v = torch.zeros_like(vector)
        for graph in range(n_graph):
            result = self._forward_graph(
                s_feat, v_feat, qc, masses, batch, cell, graph)
            if result is None:
                continue
            idx, ds, dv = result
            delta_s[idx] = ds
            delta_v[idx] = dv
        return delta_s, delta_v
