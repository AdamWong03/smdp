"""DSRT-v3: Fast O(3)-Equivariant Cartesian l<=2 + Receiver-Velocity-Conditioned Propagator.

Directly closes the three untested architectural gaps vs Official EfficientTrajCastModel
while preserving DSRT's fast FP32 PyTorch execution and SpectralCollective S2 interface:
  1. Full 0e + 1o + 2e (symmetric traceless 3x3 Cartesian tensor) node state &
     edge-level equivariant tensor contractions (no slow e3nn CG overhead);
  2. Per-layer receiver-velocity conditioning (modulating pooled neighborhood
     0e/1o/2e fields by receiver speed RBF, velocity direction v_hat, and
     velocity quadrupole Q(v_hat) in every layer);
  3. Fixed training-set avg_weighted_degree normalization (preserving local
     coordination-density fluctuations instead of erasing them via per-node degree);
  4. Configurable direct absolute (Official-style) vs ballistic output head with
     exact mass-weighted linear-momentum conservation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from dsrt_primitives import RBF, mlp
from relational_transition import mass_mean, mix_vectors
from spectral_collective import SpectralCollective


@dataclass
class DSRTv3Config:
    scalar_channels: int = 128
    vector_channels: int = 32
    tensor_channels: int = 24
    message_channels: int = 48
    edge_channels: int = 64
    radial_channels: int = 16
    vel_radial_channels: int = 12
    vel_max_A_fs: float = 0.08
    cutoff_angstrom: float = 6.0
    horizon_fs: float = 5.0
    num_layers: int = 4
    collective_after_layer: int = 2
    avg_weighted_degree: float = 17.01
    velocity_scale: float = 0.01
    collective_context: str = "spectral_future"
    collective_scalar_channels: int = 16
    collective_vector_channels: int = 8
    spectral_operator: str = "relative"
    spectral_physical_cutoff_Ainv: float | None = None
    spectral_normalization_mode_count: int | None = None
    spectral_training_cell_A: list | None = None
    spectral_normalization_mode: str = "training_cell"
    output_mode: str = "direct"  # "direct" or "ballistic"


def sym_traceless(m: torch.Tensor) -> torch.Tensor:
    """Project [..., 3, 3] tensor onto the 5D symmetric traceless (l=2, 2e) irrep."""
    sym = 0.5 * (m + m.transpose(-1, -2))
    tr = (sym[..., 0, 0] + sym[..., 1, 1] + sym[..., 2, 2]) / 3.0
    eye = torch.eye(3, device=m.device, dtype=m.dtype)
    return sym - tr[..., None, None] * eye


def mix_tensors(layer: nn.Linear, t: torch.Tensor) -> torch.Tensor:
    """Channel-only linear mixing on [N, C, 3, 3] symmetric traceless tensors."""
    # Move channel dim to last: [N, 3, 3, C] -> linear -> [N, C_out, 3, 3]
    return layer(t.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class GaussianSpeedRBF(nn.Module):
    """Smooth Gaussian radial basis for scalar atomic speed ||v||."""

    def __init__(self, num_basis: int, v_max: float):
        super().__init__()
        centers = torch.linspace(0.0, float(v_max), int(num_basis))
        width = float(v_max) / max(int(num_basis) - 1, 1)
        self.register_buffer("centers", centers)
        self.gamma = 1.0 / max(width * width, 1e-8)

    def forward(self, speed: torch.Tensor) -> torch.Tensor:
        diff = speed.unsqueeze(-1) - self.centers
        return torch.exp(-self.gamma * diff * diff)


class CartesianTensorRelationalBlock(nn.Module):
    """O(3)-equivariant 0e+1o+2e block with edge-level TP & receiver-velocity conditioning."""

    def __init__(self, cfg: DSRTv3Config):
        super().__init__()
        ds = cfg.scalar_channels
        dv = cfg.vector_channels
        dt = cfg.tensor_channels
        cm = cfg.message_channels
        self.ds, self.dv, self.dt, self.cm = ds, dv, dt, cm
        self.avg_weighted_degree = float(cfg.avg_weighted_degree)

        # Sender projections to message width
        self.sender_s = nn.Linear(ds, cm)
        self.sender_v = nn.Linear(dv, cm, bias=False)
        self.sender_t = nn.Linear(dt, cm, bias=False)

        # Factorized edge filter MLP: [s_src, s_dst, rbf] -> 11 * cm
        self.edge_src = nn.Linear(ds, ds, bias=False)
        self.edge_dst = nn.Linear(ds, ds, bias=False)
        self.edge_rbf = nn.Linear(cfg.radial_channels, ds)
        self.edge_out = nn.Sequential(nn.SiLU(), nn.Linear(ds, ds), nn.SiLU(), nn.Linear(ds, 11 * cm))

        # Per-layer receiver-velocity conditioning MLP: [s, vel_rbf, elem_s] -> 11 * cm
        self.vel_cond = nn.Sequential(
            nn.Linear(ds + cfg.vel_radial_channels, ds),
            nn.SiLU(),
            nn.Linear(ds, ds),
            nn.SiLU(),
            nn.Linear(ds, 11 * cm),
        )

        # Projection from message width back to node channels
        self.out_s = nn.Linear(cm, ds)
        self.out_v = nn.Linear(cm, dv, bias=False)
        self.out_t = nn.Linear(cm, dt, bias=False)

        self.norm_s1 = nn.LayerNorm(ds)
        self.gate_v = nn.Linear(ds, dv)
        self.gate_t = nn.Linear(ds, dt)

        # Node-local invariant + equivariant mixing
        self.mix_v = nn.Linear(dv, 2 * dv, bias=False)
        self.mix_t = nn.Linear(dt, 2 * dt, bias=False)
        self.node_mlp = mlp(ds + 2 * dv + 2 * dt, ds, ds + dv + dt)
        self.norm_s2 = nn.LayerNorm(ds)

    def forward(self, s, v, t, edges, r_hat, q_r, rbf, weight, v_hat, q_v, vel_rbf):
        src, dst = edges

        # 1. Edge-level 0e+1o+2e tensor-product messages
        h_e = self.edge_src(s)[src] + self.edge_dst(s)[dst] + self.edge_rbf(rbf)
        w = self.edge_out(h_e).reshape(-1, 11, self.cm)

        sj = self.sender_s(s)[src]                 # [E, cm]
        vj = mix_vectors(self.sender_v, v)[src]    # [E, cm, 3]
        tj = mix_tensors(self.sender_t, t)[src]    # [E, cm, 3, 3]

        v_dot_r = (vj * r_hat[:, None, :]).sum(dim=-1)                       # [E, cm] (0e)
        t_dot_q = (tj * q_r[:, None, :, :]).sum(dim=(-1, -2))                # [E, cm] (0e)
        t_r = torch.einsum("ecab,eb->eca", tj, r_hat)                        # [E, cm, 3] (1o)
        v_outer_r = sym_traceless(vj[:, :, :, None] * r_hat[:, None, None, :])  # [E, cm, 3, 3] (2e)
        t_q = sym_traceless(torch.einsum("ecab,ebd->ecad", tj, q_r))         # [E, cm, 3, 3] (2e)

        ms = w[:, 0] * sj + w[:, 1] * v_dot_r + w[:, 2] * t_dot_q
        mv = (
            (w[:, 3] * sj + w[:, 5] * v_dot_r)[:, :, None] * r_hat[:, None, :]
            + w[:, 4][:, :, None] * vj
            + w[:, 6][:, :, None] * t_r
        )
        mt = (
            (w[:, 7] * sj)[:, :, None, None] * q_r[:, None, :, :]
            + w[:, 8][:, :, None, None] * tj
            + w[:, 9][:, :, None, None] * v_outer_r
            + w[:, 10][:, :, None, None] * t_q
        )

        # 2. Fixed-constant neighbor aggregation (preserves local density)
        inv_deg = 1.0 / max(self.avg_weighted_degree, 1.0)
        agg_s = torch.zeros(len(s), self.cm, device=s.device, dtype=s.dtype)
        agg_v = torch.zeros(len(s), self.cm, 3, device=v.device, dtype=v.dtype)
        agg_t = torch.zeros(len(s), self.cm, 3, 3, device=t.device, dtype=t.dtype)
        agg_s.index_add_(0, dst, (ms * weight[:, None]).to(s.dtype))
        agg_v.index_add_(0, dst, (mv * weight[:, None, None]).to(v.dtype))
        agg_t.index_add_(0, dst, (mt * weight[:, None, None, None]).to(t.dtype))
        agg_s = agg_s * inv_deg
        agg_v = agg_v * inv_deg
        agg_t = agg_t * inv_deg

        # 3. Per-layer receiver-velocity conditioning (dtp_vel equivalent)
        g = self.vel_cond(torch.cat([s, vel_rbf], dim=-1)).reshape(-1, 11, self.cm)
        av_dot_v = (agg_v * v_hat[:, None, :]).sum(dim=-1)
        at_dot_qv = (agg_t * q_v[:, None, :, :]).sum(dim=(-1, -2))
        at_v = torch.einsum("ncab,nb->nca", agg_t, v_hat)
        av_outer_v = sym_traceless(agg_v[:, :, :, None] * v_hat[:, None, None, :])
        at_qv = sym_traceless(torch.einsum("ncab,nbd->ncad", agg_t, q_v))

        cs = g[:, 0] * agg_s + g[:, 1] * av_dot_v + g[:, 2] * at_dot_qv
        cv = (
            (g[:, 3] * agg_s + g[:, 5] * av_dot_v)[:, :, None] * v_hat[:, None, :]
            + g[:, 4][:, :, None] * agg_v
            + g[:, 6][:, :, None] * at_v
        )
        ct = (
            (g[:, 7] * agg_s)[:, :, None, None] * q_v[:, None, :, :]
            + g[:, 8][:, :, None, None] * agg_t
            + g[:, 9][:, :, None, None] * av_outer_v
            + g[:, 10][:, :, None, None] * at_qv
        )

        # Residual update from conditioned environment
        s = self.norm_s1(s + self.out_s(cs))
        v = v + torch.sigmoid(self.gate_v(s))[:, :, None] * mix_vectors(self.out_v, cv)
        t = t + torch.sigmoid(self.gate_t(s))[:, :, None, None] * mix_tensors(self.out_t, ct)

        # 4. Node-local 0e+1o+2e coupling
        u_v, w_v = mix_vectors(self.mix_v, v).split(self.dv, dim=1)
        u_t, w_t = mix_tensors(self.mix_t, t).split(self.dt, dim=1)
        v_norm = (u_v.square().sum(dim=-1) + 1e-8).sqrt()
        v_dot = (u_v * w_v).sum(dim=-1)
        t_norm = (u_t.square().sum(dim=(-1, -2)) + 1e-8).sqrt()
        t_dot = (u_t * w_t).sum(dim=(-1, -2))

        delta = self.node_mlp(torch.cat([s, v_norm, v_dot, t_norm, t_dot], dim=-1))
        ds_loc, gv_loc, gt_loc = delta.split([self.ds, self.dv, self.dt], dim=-1)
        s = self.norm_s2(s + ds_loc)
        v = v + 0.1 * torch.tanh(gv_loc)[:, :, None] * w_v
        t = t + 0.1 * torch.tanh(gt_loc)[:, :, None, None] * w_t
        return s, v, t


class DSRTv3Readout(nn.Module):
    def __init__(self, cfg: DSRTv3Config):
        super().__init__()
        self.gates = mlp(cfg.scalar_channels, cfg.scalar_channels, 2 * cfg.vector_channels)
        self.vectors = nn.Linear(cfg.vector_channels, cfg.vector_channels, bias=False)
        self.dv = cfg.vector_channels

    def forward(self, s, v):
        coeff = self.gates(s).reshape(len(s), 2, self.dv)
        return torch.einsum("nkc,ncd->nkd", coeff, mix_vectors(self.vectors, v)) / math.sqrt(self.dv)


class DSRTv3Transition(nn.Module):
    """Fast O(3)-equivariant Cartesian l<=2 + SpectralCollective S2 propagator."""

    def __init__(self, config=None, rms_targets=(0.0575425, 0.0130437)):
        super().__init__()
        self.cfg = config if isinstance(config, DSRTv3Config) else DSRTv3Config(**(config or {}))
        self.config = asdict(self.cfg)
        c = self.cfg
        self.register_buffer("rms_targets", torch.tensor(rms_targets, dtype=torch.float32))

        self.element = nn.Embedding(119, c.scalar_channels)
        self.speed_rbf = GaussianSpeedRBF(c.vel_radial_channels, c.vel_max_A_fs)
        self.kinematics = mlp(c.vel_radial_channels + 1, c.scalar_channels, c.scalar_channels)
        self.vel_vec_emb = nn.Embedding(119, c.vector_channels)
        self.vel_ten_emb = nn.Embedding(119, c.tensor_channels)

        self.rbf = RBF(c.radial_channels, c.cutoff_angstrom)
        self.blocks = nn.ModuleList([CartesianTensorRelationalBlock(c) for _ in range(c.num_layers)])
        self.proposal_head = DSRTv3Readout(c)
        self.final_head = DSRTv3Readout(c)

        self.collective = None
        if c.collective_context != "off":
            phase_mode = "spectral_current" if "current" in c.collective_context else "spectral_future"
            self.collective = SpectralCollective(
                c.scalar_channels,
                c.vector_channels,
                c.collective_scalar_channels,
                c.collective_vector_channels,
                mode=phase_mode,
                spectral_operator=c.spectral_operator,
                physical_cutoff=c.spectral_physical_cutoff_Ainv,
                normalization_mode_count=c.spectral_normalization_mode_count,
                training_cell=c.spectral_training_cell_A,
                normalization_mode=c.spectral_normalization_mode,
            )

    def forward(self, data):
        q, vel = data.pos, data.velocities
        z = data.atomic_numbers.reshape(-1).long()
        masses = data.atomic_masses.reshape(-1)
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(len(q), dtype=torch.long, device=q.device)

        edges = data.edge_index.flip(0)
        src, dst = edges
        center = lambda x: x - mass_mean(x, masses, batch)

        v_c = center(vel)
        v_speed = (v_c.square().sum(dim=-1) + 1e-10).sqrt()
        v_hat = v_c / v_speed[:, None]
        q_v = sym_traceless(v_hat[:, :, None] * v_hat[:, None, :])
        vel_rbf = self.speed_rbf(v_speed)

        s = self.element(z) + self.kinematics(torch.cat([masses.log()[:, None], vel_rbf], dim=-1))
        v = self.vel_vec_emb(z)[:, :, None] * (v_c / self.cfg.velocity_scale)[:, None, :]
        t = self.vel_ten_emb(z)[:, :, None, None] * q_v[:, None, :, :]

        d0 = q[src] - q[dst] + data.shifts
        r0 = d0.norm(dim=-1).clamp_min(1e-8)
        r_hat = d0 / r0[:, None]
        q_r = sym_traceless(r_hat[:, :, None] * r_hat[:, None, :])
        rbf = self.rbf(r0)
        weight = torch.where(
            r0 < self.cfg.cutoff_angstrom,
            0.5 * (1.0 + torch.cos(math.pi * r0 / self.cfg.cutoff_angstrom)),
            torch.zeros_like(r0),
        )

        dq0 = None
        v0 = None
        for idx, block in enumerate(self.blocks):
            s, v, t = block(s, v, t, edges, r_hat, q_r, rbf, weight, v_hat, q_v, vel_rbf)
            if idx + 1 == self.cfg.collective_after_layer:
                prop = self.proposal_head(s, v)
                if self.cfg.output_mode == "ballistic":
                    dq0 = self.cfg.horizon_fs * vel + self.rms_targets[0] * center(prop[:, 0])
                    v0 = vel + self.rms_targets[1] * center(prop[:, 1])
                else:
                    dq0 = self.rms_targets[0] * center(prop[:, 0])
                    v0 = self.rms_targets[1] * center(prop[:, 1])
                if self.collective is not None:
                    ds_c, dv_c = self.collective(s, v, q + dq0, v0, q, vel, masses, batch, data.cell)
                    s = s + ds_c
                    v = v + dv_c

        fin = self.final_head(s, v)
        if self.cfg.output_mode == "ballistic":
            dq = dq0 + self.rms_targets[0] * center(fin[:, 0])
            vn = v0 + self.rms_targets[1] * center(fin[:, 1])
        else:
            dq = self.rms_targets[0] * center(fin[:, 0])
            vn = self.rms_targets[1] * center(fin[:, 1])

        return {
            "displacements": dq,
            "positions": q + dq,
            "velocities": vn,
            "proposal_displacements": dq0,
            "proposal_velocities": v0,
            "target": torch.cat([dq / self.rms_targets[0], vn / self.rms_targets[1]], dim=-1),
        }
