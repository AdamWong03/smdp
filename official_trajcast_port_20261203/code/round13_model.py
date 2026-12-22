"""Experimental output-baseline subclass for Round 13 Stage 1.

No architecture change: inherits the production RelationalTransition exactly
(same modules, parameter names/shapes/initialization, proposal/refinement
blocks, relation encoding, collective spectral branch, heads, and losses).
Only the Proposal baseline in forward() is parameterized by (alpha, beta):

    Vcom = mass-weighted COM of current velocities v
    u    = v - Vcom
    dq0  = h * Vcom + h * alpha * u + s_q * center(proposal_q)
    v0   = Vcom     +     beta * u + s_v * center(proposal_v)

Refinement remains unchanged:
    dq = dq0 + s_q * center(correction_q)
    vn = v0  + s_v * center(correction_v)

alpha=beta=1 is mathematically identical to the production ballistic baseline.
"""
from __future__ import annotations

import torch

from relational_transition import RelationalTransition, mass_mean


class BaselineRelationalTransition(RelationalTransition):
    def __init__(self, config=None, rms_targets=(0.07, 0.004), alpha=1.0, beta=1.0):
        self.alpha = float(alpha)
        self.beta = float(beta)
        super().__init__(config=config, rms_targets=rms_targets)

    def forward(self, data, return_context=False, use_collective=True):
        q, vel = data.pos, data.velocities
        z, masses = data.atomic_numbers.reshape(-1).long(), data.atomic_masses.reshape(-1)
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(len(q), dtype=torch.long, device=q.device)
        if bool((masses <= 0).any()):
            raise ValueError("Masses must be positive")
        edges = data.edge_index.flip(0)
        src, dst = edges
        if bool((batch[src] != batch[dst]).any()):
            raise ValueError("Cross-system edge in batched graph")
        if getattr(data, "timestep", None) is not None:
            dt = torch.as_tensor(data.timestep, device=q.device, dtype=q.dtype)
            if not bool(torch.allclose(dt, torch.full_like(dt, self.cfg.horizon_fs))):
                raise ValueError("Data timestep differs from fixed model horizon")

        center = lambda value: value - mass_mean(value, masses, batch)
        vrel = center(vel) / self.cfg.velocity_scale
        s = self.element(z) + self.kinematics(
            torch.stack([masses.log(), vrel.square().sum(-1)], -1))
        v = self.velocity_embedding(z)[:, :, None] * vrel[:, None, :]
        motion = self.initialize_motion(s)
        d0 = q[src] - q[dst] + data.shifts
        u0 = vrel[src] - vrel[dst]
        initial = self.relations(d0, u0, d0, u0)
        e = self._pair_mlp(self.edge_embedding, s, src, dst, initial[0])

        for index, block in enumerate(self.proposal_blocks):
            s, v, e, motion = self.propagate_block(index, block, s, v, e, edges, initial, motion)
        proposal = self.proposal_head(s, v)

        # ---- Only change vs production forward: COM-relative baseline ----
        vcom = mass_mean(vel, masses, batch)
        urel = vel - vcom
        dq0 = (self.cfg.horizon_fs * vcom
               + (self.cfg.horizon_fs * self.alpha) * urel
               + self.rms_targets[0] * center(proposal[:, 0]))
        v0 = (vcom + self.beta * urel
              + self.rms_targets[1] * center(proposal[:, 1]))
        # ----------------------------------------------------------------

        # NO detach: final endpoint gradients pass through candidate relations.
        d1 = d0 + dq0[src] - dq0[dst]
        u1 = (v0[src] - v0[dst]) / self.cfg.velocity_scale
        collective_context = None
        if self.collective is not None and use_collective:
            cell = getattr(data, "cell", None)
            if cell is None:
                raise ValueError("Collective context requires data.cell")
            s_before, v_before = s, v
            ds, dv = self.collective(s, v, q + dq0, v0, q, vel, masses, batch, cell)
            if return_context:
                collective_context = dict(
                    scalar_delta=ds, vector_delta=dv,
                    scalar_before=s_before, vector_before=v_before)
            s = s + ds
            v = v + dv

        if self.cfg.relation_conditioning == "current_only":
            future = self.relations(d0, u0, d0, u0)
        else:
            future = self.relations(d0, u0, d1, u1)
        for index, block in enumerate(self.refinement_blocks, len(self.proposal_blocks)):
            s, v, e, motion = self.propagate_block(index, block, s, v, e, edges, future, motion)
        correction = self.correction_head(s, v)
        dq = dq0 + self.rms_targets[0] * center(correction[:, 0])
        vn = v0 + self.rms_targets[1] * center(correction[:, 1])
        output = dict(
            displacements=dq, positions=q + dq, velocities=vn,
            proposal_displacements=dq0, proposal_velocities=v0,
            correction_displacements=dq - dq0, correction_velocities=vn - v0,
            target=torch.cat([dq / self.rms_targets[0], vn / self.rms_targets[1]], -1),
        )
        if return_context:
            ctx = dict(scalar=s, vector=v, modes=motion,
                       vcom=vcom, relative_velocity=urel,
                       alpha=torch.tensor(self.alpha, device=q.device, dtype=q.dtype),
                       beta=torch.tensor(self.beta, device=q.device, dtype=q.dtype))
            if collective_context is not None:
                ctx.update(collective_context)
            output["context"] = ctx
        return output

    def forward_without_collective(self, data, return_context=False):
        """Diagnostic ablation: identical weights/inputs, collective residual omitted."""
        return self.forward(data, return_context=return_context, use_collective=False)

    @staticmethod
    def _pair_mlp(network, nodes, src, dst, extras):
        # Import lazily to avoid duplicating production factorization logic.
        from relational_transition import pair_mlp
        return pair_mlp(network, nodes, src, dst, extras, True)
