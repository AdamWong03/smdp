"""DSRT upgrade: dynamic relation-conditioned equivariant message passing.

The mature TrajCast operator is kept intact. Blocks 1-2 are the original
pretrained layers. After block 2 an intermediate H/2 readout predicts a
midpoint state; blocks 3-4 receive a residual radial-kernel correction and
l=gated effective spherical harmonics. Static mode calls the original model
unchanged.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
from e3nn.o3 import Irreps, spherical_harmonics
from torch import nn
from torch_scatter import scatter

from trajcast.data._keys import (
    ATOM_TYPE_EMBEDDING_KEY,
    DISPLACEMENTS_KEY,
    EDGE_LENGTHS_EMBEDDING_KEY,
    EDGE_VECTORS_KEY,
    NODE_FEATURES_KEY,
    SPHERICAL_HARMONIC_KEY,
    UPDATE_VELOCITIES_KEY,
    VELOCITIES_KEY,
)
from trajcast.model.models import EfficientTrajCastModel
from trajcast.nn._cutoff_functions import PolynomialCutoff
from trajcast.nn._tensor_self_interactions import LinearTensorMixer
from trajcast.nn.modules import ConservationLayer


class DynamicRelationKernel(nn.Module):
    """Residual radial weights and invariant l-gates from a 64-d relation."""

    def __init__(self, relation_dim: int, weight_numel: int, hidden: int = 128):
        super().__init__()
        self.delta_w = nn.Sequential(
            nn.Linear(relation_dim, hidden), nn.SiLU(),
            nn.Linear(hidden, weight_numel))
        self.alpha = nn.Sequential(
            nn.Linear(relation_dim, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 3))
        nn.init.zeros_(self.delta_w[-1].weight)
        nn.init.zeros_(self.delta_w[-1].bias)
        nn.init.zeros_(self.alpha[-1].weight)
        nn.init.zeros_(self.alpha[-1].bias)

    def forward(self, relation):
        return self.delta_w(relation), torch.tanh(self.alpha(relation))


class DSRTUpgrade(EfficientTrajCastModel):
    def __init__(
        self,
        config: Dict,
        rms_targets,
        mean_targets,
        mid_disp_scale: float,
        mid_vel_scale: float,
        relation_mean,
        relation_std,
        relation_dim: int = 64,
    ):
        super().__init__(
            config=config,
            predicted_fields=[DISPLACEMENTS_KEY, UPDATE_VELOCITIES_KEY],
            rms_targets=rms_targets,
            mean_targets=mean_targets,
        )
        self.mid_disp_scale = float(mid_disp_scale)
        self.mid_vel_scale = float(mid_vel_scale)
        self.relation_dim = int(relation_dim)
        self.register_buffer('relation_mean', torch.as_tensor(relation_mean, dtype=torch.float64))
        self.register_buffer('relation_std', torch.as_tensor(relation_std, dtype=torch.float64))
        self.use_dynamic = True
        self.mode = 'dynamic'
        self.collect_diagnostics = False
        self.last_diagnostics = None

        node_irreps = self._int_out[2].irreps_out[NODE_FEATURES_KEY]
        self.node_irreps = node_irreps
        self.node_scalar_slices = [
            s for s, (_, ir) in zip(node_irreps.slices(), node_irreps)
            if ir.l == 0 and ir.p == 1
        ]
        scalar_dim = sum(s.stop - s.start for s in self.node_scalar_slices)
        relation_input_dim = 9 + 4 + 2 * scalar_dim

        mid_irreps_in = dict(self._int_out[2].irreps_out)
        self.mid_compress = LinearTensorMixer(
            input_field=NODE_FEATURES_KEY, output_field='mid_compressed',
            irreps_in=mid_irreps_in, irreps_out='16x1o')
        mid_irreps2 = dict(mid_irreps_in)
        mid_irreps2['mid_compressed'] = Irreps('16x1o')
        self.mid_readout = LinearTensorMixer(
            input_field='mid_compressed', output_field='mid_target',
            irreps_in=mid_irreps2, irreps_out='2x1o')
        self.mid_conservation = ConservationLayer(
            input_field='mid_target', velocity_field=VELOCITIES_KEY,
            disp_norm_const=self.mid_disp_scale,
            vel_norm_const=self.mid_vel_scale,
            index_disp_target=0, index_vel_target=3,
            net_lin_mom=torch.tensor([0.0, 0.0, 0.0]),
        )
        self.relation_encoder = nn.Sequential(
            nn.Linear(relation_input_dim, 128), nn.SiLU(),
            nn.Linear(128, self.relation_dim), nn.SiLU(),
        )
        self.dynamic_kernels = nn.ModuleList([
            DynamicRelationKernel(self.relation_dim,
                                  self._int_out[3 + i].dtp_edge.weight_numel)
            for i in range(2)
        ])
        self.cutoff = PolynomialCutoff(
            float(config['edge_cutoff']), float(config.get('num_edge_poly_cutoff', 6)))
        self.sh_irreps = Irreps.spherical_harmonics(int(self.lmax))
        self.sh_slices = list(self.sh_irreps.slices())

    def static_forward(self, data):
        return super().forward(data)

    def forward(self, data):
        if self.mode == 'reference':
            return self.static_forward(data)
        if self.mode == 'control':
            return self.control_forward(data)
        return self.dynamic_forward(data)

    def _midpoint_readout(self, data):
        data = self.mid_compress(data)
        data = self.mid_readout(data)
        data = self.mid_conservation(data)
        mid_disp = data['mid_target'][:, :3] * self.mid_disp_scale
        mid_vel = data['mid_target'][:, 3:6] * self.mid_vel_scale
        data['mid_displacements'] = mid_disp
        data['mid_velocities'] = mid_vel
        return data, mid_disp, mid_vel

    def _diag(self, key, value):
        if self.collect_diagnostics:
            self.last_diagnostics[key] = float(value)

    def _relation_features(self, data, mid_disp, mid_vel):
        sender = data.edge_index[1]
        receiver = data.edge_index[0]
        d0 = data[EDGE_VECTORS_KEY]
        dm = d0 + mid_disp[sender] - mid_disp[receiver]
        u0 = data[VELOCITIES_KEY][sender] - data[VELOCITIES_KEY][receiver]
        um = mid_vel[sender] - mid_vel[receiver]
        r0 = torch.linalg.norm(d0, dim=-1).clamp_min(1e-8)
        rm = torch.linalg.norm(dm, dim=-1).clamp_min(1e-8)
        rad0 = (u0 * d0).sum(-1) / r0
        radm = (um * dm).sum(-1) / rm
        speed0 = torch.linalg.norm(u0, dim=-1)
        speedm = torch.linalg.norm(um, dim=-1)
        corr = (d0 * dm).sum(-1) / (r0 * rm)
        delta_d = torch.linalg.norm(dm - d0, dim=-1)
        # The first nine physical statistics are normalized using the
        # TRAIN-only mean/std buffers.
        physics = torch.stack([
            r0, rm, rm - r0, rad0, radm, speed0, speedm, corr, delta_d], -1)
        standardized = (physics - self.relation_mean) / self.relation_std
        if self.collect_diagnostics:
            self._diag('relation_raw_absmax', physics.abs().max())
            self._diag('relation_standardized_absmax', standardized.abs().max())
            self._diag('relation_standardized_mean_abs', standardized.abs().mean())
            self._diag('direction_correlation_mean', corr.mean())
            self._diag('direction_correlation_min', corr.min())
            self._diag('direction_correlation_max', corr.max())
        species = torch.nn.functional.one_hot(
            data[ATOM_TYPE_EMBEDDING_KEY].argmax(-1), num_classes=2).to(physics.dtype)
        species = torch.cat([species[sender], species[receiver]], -1)
        scalars = torch.cat([
            data[NODE_FEATURES_KEY][:, s] for s in self.node_scalar_slices], -1)
        node_scalars = torch.cat([scalars[sender], scalars[receiver]], -1)
        relation = torch.cat([standardized, species, node_scalars], -1)
        encoded = self.relation_encoder(relation)
        if self.collect_diagnostics:
            self._diag('relation_encoded_rms', encoded.square().mean().sqrt())
            self._diag('relation_encoded_absmax', encoded.abs().max())
        return encoded

    def _effective_sh(self, data, dm, relation, kernel):
        sh0 = data[f'{SPHERICAL_HARMONIC_KEY}_{EDGE_VECTORS_KEY}']
        shm = spherical_harmonics(
            self.sh_irreps, dm, normalize=True, normalization='component')
        delta_w, alpha = kernel(relation)
        alpha = alpha.to(sh0.dtype)
        effective = sh0.clone()
        for column, sl in enumerate(self.sh_slices):
            effective[:, sl] = sh0[:, sl] + alpha[:, column, None] * (
                shm[:, sl] - sh0[:, sl])
        if self.collect_diagnostics:
            self._diag('alpha_absmean', alpha.abs().mean())
            self._diag('alpha_absmax', alpha.abs().max())
            self._diag('sh0_rms', sh0.square().mean().sqrt())
            self._diag('shm_rms', shm.square().mean().sqrt())
            self._diag('effective_sh_rms', effective.square().mean().sqrt())
        return effective, delta_w

    def _dynamic_layer(self, layer, data, relation, kernel, dm, name='block'):
        sender = data.edge_index[1]
        receiver = data.edge_index[0]
        weights0 = layer.edge_mlp(data[EDGE_LENGTHS_EMBEDDING_KEY])
        effective_sh, delta_w = self._effective_sh(data, dm, relation, kernel)
        cutoff = self.cutoff(torch.linalg.norm(data[EDGE_VECTORS_KEY], dim=-1))
        correction = cutoff[:, None] * delta_w.to(weights0.dtype)
        weights = weights0 + correction
        if self.collect_diagnostics:
            self._diag(f'{name}_w0_absmean', weights0.abs().mean())
            self._diag(f'{name}_w0_absmax', weights0.abs().max())
            self._diag(f'{name}_delta_absmean', correction.abs().mean())
            self._diag(f'{name}_delta_absmax', correction.abs().max())
            self._diag(f'{name}_delta_w0_ratio', correction.abs().mean() / (weights0.abs().mean() + 1e-30))
            self._diag(f'{name}_cutoff_min', cutoff.min())
            self._diag(f'{name}_cutoff_max', cutoff.max())
            self._diag(f'{name}_node_rms_before', data[NODE_FEATURES_KEY].square().mean().sqrt())
        messages = layer.dtp_edge(
            data[NODE_FEATURES_KEY][sender], effective_sh, weights)
        pooled = scatter(messages, receiver, dim=0,
                         dim_size=data.num_nodes, reduce='sum') / layer.avg_num_neighbors
        pooled = layer.linear_contraction(pooled)
        weights_vel = layer.vel_mlp(data[f'{VELOCITIES_KEY}_norm_embedding'])
        pooled = layer.dtp_vel(
            pooled, data[f'{SPHERICAL_HARMONIC_KEY}_{VELOCITIES_KEY}'], weights_vel)
        update = layer.linear_updates(pooled)
        feat_resnet = layer.tp_resnet(
            data[NODE_FEATURES_KEY],
            data[ATOM_TYPE_EMBEDDING_KEY].to(torch.get_default_dtype()))
        data[NODE_FEATURES_KEY] = update
        data = layer.gate(data)
        data[NODE_FEATURES_KEY] += feat_resnet
        data[NODE_FEATURES_KEY] /= 2 ** 0.5
        if self.collect_diagnostics:
            self._diag(f'{name}_node_rms_after', data[NODE_FEATURES_KEY].square().mean().sqrt())
        return data

    def control_forward(self, data):
        """Static-mode continuation with intermediate supervision enabled."""
        data.compute_edge_vectors()
        data = self._encoding(data)
        data[NODE_FEATURES_KEY] = torch.cat((
            data[ATOM_TYPE_EMBEDDING_KEY],
            data[f'{VELOCITIES_KEY}_norm_embedding'],
            data[f'{SPHERICAL_HARMONIC_KEY}_{VELOCITIES_KEY}'][:, 1:],
        ), dim=1)
        data = self._int_out[0](data)
        data = self._int_out[1](data)
        if self.collect_diagnostics:
            self._diag('block1_node_rms', data[NODE_FEATURES_KEY].square().mean().sqrt())
        data = self._int_out[2](data)
        if self.collect_diagnostics:
            self._diag('block2_node_rms', data[NODE_FEATURES_KEY].square().mean().sqrt())
        data, mid_disp, mid_vel = self._midpoint_readout(data)
        data['mid_displacements'] = mid_disp
        data['mid_velocities'] = mid_vel
        data = self._int_out[3](data)
        data = self._int_out[4](data)
        data = self._int_out[5](data)
        data = self._int_out[6](data)
        data = self._conservation(data)
        if self.collect_diagnostics:
            self._diag('output_disp_absmax', data.target[:, :3].abs().max())
            self._diag('output_vel_absmax', data.target[:, 3:].abs().max())
        return data

    def dynamic_forward(self, data):
        if self.collect_diagnostics:
            self.last_diagnostics = {}
        data.compute_edge_vectors()
        data = self._encoding(data)
        data[NODE_FEATURES_KEY] = torch.cat((
            data[ATOM_TYPE_EMBEDDING_KEY],
            data[f'{VELOCITIES_KEY}_norm_embedding'],
            data[f'{SPHERICAL_HARMONIC_KEY}_{VELOCITIES_KEY}'][:, 1:],
        ), dim=1)
        data = self._int_out[0](data)
        data = self._int_out[1](data)
        if self.collect_diagnostics:
            self._diag('block1_node_rms', data[NODE_FEATURES_KEY].square().mean().sqrt())
        data = self._int_out[2](data)
        if self.collect_diagnostics:
            self._diag('block2_node_rms', data[NODE_FEATURES_KEY].square().mean().sqrt())
        data, mid_disp, mid_vel = self._midpoint_readout(data)
        if self.collect_diagnostics:
            self._diag('mid_disp_absmax', mid_disp.abs().max())
            self._diag('mid_vel_absmax', mid_vel.abs().max())
        relation = self._relation_features(data, mid_disp, mid_vel)
        dm = (data[EDGE_VECTORS_KEY] + mid_disp[data.edge_index[1]]
              - mid_disp[data.edge_index[0]])
        data = self._dynamic_layer(
            self._int_out[3], data, relation, self.dynamic_kernels[0], dm, 'block3')
        data = self._dynamic_layer(
            self._int_out[4], data, relation, self.dynamic_kernels[1], dm, 'block4')
        data['mid_displacements'] = mid_disp
        data['mid_velocities'] = mid_vel
        data = self._int_out[5](data)
        data = self._int_out[6](data)
        data = self._conservation(data)
        if self.collect_diagnostics:
            self._diag('output_disp_absmax', data.target[:, :3].abs().max())
            self._diag('output_vel_absmax', data.target[:, 3:].abs().max())
        return data
