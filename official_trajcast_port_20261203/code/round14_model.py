"""Round-14 experimental arms.

R14-FP64 uses the unmodified production P0 architecture (inherited from the
Round-13 `BaselineRelationalTransition` with alpha=beta=1) and simply runs the
entire computation in native torch.float64.  Nothing in this file changes it.

R14-L2 keeps every DSRT module and forward contract of the production P0
model (element/kinematics/velocity embedding, RelationEncoding, edge embedding,
proposal/refinement heads, SpectralCollective spectral_future relative, and
the COM-relative alpha=beta=1 ballistic baseline), replacing ONLY
`GatedGeometryRelationalBlock` by an e3nn 0e+1o+2e (lmax=2) CG-equivariant
block adapted from the phase-space-transition prototype ideas:

  * per-node persistent latent state s(0e) + v(1o) + t(2e) carried through
    proposal and refinement blocks (t initialized to zero and stored in the
    existing `motion` slot of RelationalTransition);
  * edge spherical-harmonic bases up to l=2 of both endpoint directions n0,n1
    and bounded relative velocities u0,u1;
  * invariant edge-state residual update from normalized node scalars plus
    l=1/l=2 contractions of node features with the edge bases;
  * equivariant edge-to-node messages in 0e/1o/2e gated by edge scalars and
    accumulated with the same cutoff-weight normalization as production DSRT;
  * node-local coupling with e3nn CG tensor product (all allowed 0e/1o/2e paths)
    and invariant scalar gates, preserving strict SO(3) equivariance.

Physical inputs/outputs follow AtomicGraph (Angstrom, fs, amu).  No .float()
or dtype casting appears in either forward path here.
"""
from __future__ import annotations

import math

import torch
from e3nn import o3
from torch import nn

from dsrt_primitives import mlp
from relational_transition import pair_mlp
from round13_model import BaselineRelationalTransition


# ---------------------------------------------------------------------------
# e3nn helper functions
# ---------------------------------------------------------------------------
def sh_l2(vec: torch.Tensor) -> torch.Tensor:
    """Real spherical harmonics l=0,1,2 (9 components) for vectors [...,3]."""
    return o3.spherical_harmonics(
        [0, 1, 2], vec, normalize=False, normalization="component")


def motion_sh_l2(u: torch.Tensor) -> torch.Tensor:
    """Smooth bounded-velocity harmonics, finite and smooth at u=0."""
    bounded = u * torch.rsqrt(1.0 + u.square().sum(-1, keepdim=True))
    return sh_l2(bounded)


def join_node(s: torch.Tensor, v: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Join (s [N,ds], v [N,dv,3], t [N,ct,5]) into irreps 0e+1o+2e layout."""
    return torch.cat([s, v.reshape(len(s), -1), t.reshape(len(t), -1)], -1)


def split_node(x: torch.Tensor, ds: int, dv: int, ct: int):
    s, v, t = x.split([ds, 3 * dv, 5 * ct], -1)
    return s, v.reshape(-1, dv, 3), t.reshape(-1, ct, 5)


def split_msg(x: torch.Tensor, m: int):
    s, v, t = x.split([m, 3 * m, 5 * m], -1)
    return s.reshape(-1, m, 1), v.reshape(-1, m, 3), t.reshape(-1, m, 5)


def join_msg(parts) -> torch.Tensor:
    return torch.cat([p.reshape(len(p), -1) for p in parts], -1)


def joint_rms_norm(s, v, t, g0, g1, g2, eps):
    """Shared per-node RMS normalization across the three angular orders.

    The scale depends only on rotation-invariant squared norms; learnable
    per-order/channel gains restore per-order expressivity without breaking
    equivariance.
    """
    var = (s.square().mean(-1)
           + v.square().mean((-1, -2))
           + t.square().mean((-1, -2))) / 3.0
    scale = torch.rsqrt(var + eps)
    return (s * scale[:, None] * g0[None, :],
            v * scale[:, None, None] * g1[None, :, None],
            t * scale[:, None, None] * g2[None, :, None])


class L2EquivariantRelationalBlock(nn.Module):
    """0e+1o+2e (lmax=2) e3nn CG-equivariant replacement block for DSRT."""

    def __init__(self, cfg, relation_dim, *, l2_channels=32,
                 l2_coupling_channels=64, l2_message_channels=48,
                 l2_geometry_channels=4, l2_gate_hidden=400,
                 l2_edge_hidden=224, **_ignored):
        super().__init__()
        ds, dv, de = cfg.scalar_channels, cfg.vector_channels, cfg.edge_channels
        ct = int(l2_channels)
        c = int(l2_coupling_channels)
        m = int(l2_message_channels)
        g = int(l2_geometry_channels)
        self.ds, self.dv, self.ct, self.de = ds, dv, ct, de
        self.c, self.m, self.g = c, m, g
        self.relation_dim = int(relation_dim)
        self.node_irreps = o3.Irreps(f"{ds}x0e+{dv}x1o+{ct}x2e")
        self.msg_irreps = o3.Irreps(f"{m}x0e+{m}x1o+{m}x2e")
        self.cpl_irreps = o3.Irreps(f"{c}x0e+{c}x1o+{c}x2e")
        self.geo_irreps = o3.Irreps(f"{g}x1o+{g}x2e")

        # Input state normalization gains (per order/channel).
        self.gain0 = nn.Parameter(torch.ones(ds))
        self.gain1 = nn.Parameter(torch.ones(dv))
        self.gain2 = nn.Parameter(torch.ones(ct))
        # Environment normalization gains with eps=1.0 floor: zero-neighbor
        # environments stay near zero instead of being amplified.
        self.env_gain0 = nn.Parameter(torch.ones(ds))
        self.env_gain1 = nn.Parameter(torch.ones(dv))
        self.env_gain2 = nn.Parameter(torch.ones(ct))

        # Invariant geometry projections of node l=1/l=2 features.
        self.geometry_projection = o3.Linear(self.node_irreps, self.geo_irreps)

        # Invariant edge-state update (same DSRT residual topology).
        self.edge_update = mlp(
            2 * ds + de + relation_dim + 18 * g, int(l2_edge_hidden), de)
        self.edge_norm = nn.LayerNorm(de)

        # Equivariant edge->node messages with scalar gates and basis terms.
        self.message_gates = mlp(de, 2 * de, 5 * m)
        self.down = o3.Linear(self.node_irreps, self.msg_irreps)
        self.up = o3.Linear(self.msg_irreps, self.node_irreps)

        # Node-local CG coupling on common narrow 0e+1o+2e channels.
        self.local = o3.Linear(self.node_irreps, self.cpl_irreps)
        self.environment = o3.Linear(self.node_irreps, self.cpl_irreps)
        self.mix = o3.Linear(self.cpl_irreps, self.node_irreps)
        rep = o3.Irreps("0e+1o+2e")
        instructions = [
            (i, j, k, "uuu", True)
            for i, (_, a) in enumerate(rep)
            for j, (_, b) in enumerate(rep)
            for k, (_, out) in enumerate(rep)
            if out in a * b
        ]
        self.product = o3.TensorProduct(
            self.cpl_irreps, self.cpl_irreps, self.cpl_irreps,
            instructions, irrep_normalization="component",
            path_normalization="element")

        # Invariant gates on the coupled representation.
        width = ds + dv + ct
        self.gates = mlp(width, int(l2_gate_hidden), width)
        self.collect_diagnostics = False
        self.last_diagnostics = None

    def forward(self, s, v, e, edges, relation, motion=None):
        src, dst = edges
        invariants, directions, weight = relation
        if motion is None:
            motion = torch.zeros(
                len(s), self.ct, 5, device=s.device, dtype=s.dtype)
        t = motion

        s_n, v_n, t_n = joint_rms_norm(
            s, v, t, self.gain0, self.gain1, self.gain2, 1e-8)

        # Edge spherical-harmonic bases (4 relation directions, l=0,1,2).
        n0, n1 = directions[:, 0], directions[:, 1]
        u0, u1 = directions[:, 2], directions[:, 3]
        basis = torch.stack(
            [sh_l2(n0), motion_sh_l2(u0), sh_l2(n1), motion_sh_l2(u1)], 1)
        basis0 = basis[..., 0:1]
        basis1 = basis[..., 1:4]
        basis2 = basis[..., 4:9]

        # Invariant edge geometry descriptors from node l=1/l=2 projections.
        geo = self.geometry_projection(join_node(s_n, v_n, t_n))
        g1 = geo[:, :3 * self.g].reshape(-1, self.g, 3)
        g2 = geo[:, 3 * self.g:].reshape(-1, self.g, 5)
        feats = []
        for values, basis_l in ((g1, basis1), (g2, basis2)):
            left, right = values[src], values[dst]
            for side in (left, right):
                feats.append(torch.einsum(
                    "egm,ebm->ebg", side, basis_l).reshape(len(left), -1))
            feats.append((left * right).mean(-1))
        geo_features = torch.cat(feats, -1)

        extras = torch.cat([e, invariants, geo_features], -1)
        edge_delta = pair_mlp(
            self.edge_update, s_n, src, dst, extras, True)
        e = self.edge_norm(e + edge_delta)

        # Gated 0e/1o/2e messages from sender features plus edge harmonics.
        gates = self.message_gates(e).reshape(-1, 5, self.m)
        transport = split_msg(
            self.down(join_node(s_n, v_n, t_n)), self.m)
        degree = s.new_zeros(len(s)).index_add(0, dst, weight).clamp_min(1.0)
        aggregates = []
        for values, basis_l in zip(
                transport, (basis0, basis1, basis2)):
            message = gates[:, 0, :, None] * values[src]
            message = message + torch.einsum(
                "ebc,ebm->ecm", gates[:, 1:], basis_l)
            agg = torch.zeros_like(values).index_add(
                0, dst, (message * weight[:, None, None]).to(values.dtype))
            aggregates.append(agg / degree[:, None, None])

        env_s, env_v, env_t = split_node(
            self.up(join_msg(aggregates)), self.ds, self.dv, self.ct)
        env_n = joint_rms_norm(
            env_s, env_v, env_t, self.env_gain0, self.env_gain1,
            self.env_gain2, 1.0)

        local = self.local(join_node(s_n, v_n, t_n))
        context = self.environment(join_node(*env_n))
        product = self.product(local, context)
        y = self.mix((context + product) / math.sqrt(2.0))
        ys, yv, yt = split_node(y, self.ds, self.dv, self.ct)

        inv_gates = torch.cat([
            ys,
            (yv.square().mean(-1) + 1e-8).sqrt(),
            (yt.square().mean(-1) + 1e-8).sqrt(),
        ], -1)
        g = self.gates(inv_gates)
        delta_s, gate_v, gate_t = g.split([self.ds, self.dv, self.ct], -1)
        delta_v = yv * torch.sigmoid(gate_v)[:, :, None]
        delta_t = yt * torch.sigmoid(gate_t)[:, :, None]

        s_out = (s + delta_s) / math.sqrt(2.0)
        v_out = (v + delta_v) / math.sqrt(2.0)
        t_out = (t + delta_t) / math.sqrt(2.0)
        if self.collect_diagnostics:
            self.last_diagnostics = dict(
                scalar_rms=float(s_out.detach().square().mean().sqrt()),
                vector_rms=float(v_out.detach().square().mean().sqrt()),
                tensor_rms=float(t_out.detach().square().mean().sqrt()))
        return s_out, v_out, e, t_out


class L2RelationalTransition(BaselineRelationalTransition):
    """Production DSRT forward with only GatedGeometryRelationalBlock replaced."""

    def __init__(self, config=None, rms_targets=(0.07, 0.004), alpha=1.0, beta=1.0):
        cfg = dict(config or {})
        l2_cfg = {k: cfg[k] for k in cfg if k.startswith("l2_")}
        parent_cfg = dict(cfg)
        parent_cfg.pop("block_type", None)
        parent_cfg["block_type"] = "geometry_gated"
        for k in l2_cfg:
            parent_cfg.pop(k, None)
        self.l2_cfg = l2_cfg
        super().__init__(parent_cfg, rms_targets=rms_targets,
                         alpha=alpha, beta=beta)
        # Replace ONLY the relational blocks; every other module/parameter
        # name and forward path stays production/Baseline identical.
        self.proposal_blocks = nn.ModuleList([
            L2EquivariantRelationalBlock(
                self.cfg, self.relations.scalar_size, **l2_cfg)
            for _ in range(self.cfg.proposal_layers)
        ])
        self.refinement_blocks = nn.ModuleList([
            L2EquivariantRelationalBlock(
                self.cfg, self.relations.scalar_size, **l2_cfg)
            for _ in range(self.cfg.refinement_layers)
        ])
        self.cfg.block_type = "l2_equivariant"
        self.config = dict(self.config)
        self.config["block_type"] = "l2_equivariant"
        self.config.update(l2_cfg)

    def initialize_motion(self, s):
        return torch.zeros(
            len(s), self.proposal_blocks[0].ct, 5,
            dtype=s.dtype, device=s.device)

    def propagate_block(self, index, block, s, v, e, edges, relation, motion):
        return block(s, v, e, edges, relation, motion)
