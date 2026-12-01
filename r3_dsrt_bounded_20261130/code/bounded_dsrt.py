"""Bounded dynamic-relation DSRT.

The architecture is the 50k DSRT dynamic model with two smooth, frozen
saturation functions added:

  S_b(x) = x                                   |x| <= b
           sign(x) * [b + b tanh((|x|-b)/b)]   otherwise

S_b is odd, C1 at the transition, identity on [-b,b], and bounded by 2b.
The nine standardized physical relation features are saturated
elementwise. Each dynamic radial-kernel residual weight path is saturated
with its own threshold before multiplication by the cutoff. The angular
kernel and all original tensor-product operations are unchanged.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
from torch import nn

from dsrt_upgrade import DSRTUpgrade
from trajcast.data._keys import (
    ATOM_TYPE_EMBEDDING_KEY,
    EDGE_LENGTHS_EMBEDDING_KEY,
    EDGE_VECTORS_KEY,
    NODE_FEATURES_KEY,
    SPHERICAL_HARMONIC_KEY,
    VELOCITIES_KEY,
)


def smooth_saturate(x: torch.Tensor, b) -> torch.Tensor:
    """Numerically stable odd C1 saturation with |S_b(x)| < 2b."""
    b_t = torch.as_tensor(b, dtype=x.dtype, device=x.device)
    if torch.any(b_t <= 0):
        raise ValueError('saturation thresholds must be strictly positive')
    ax = x.abs()
    over = ax > b_t
    z = (ax - b_t) / b_t
    sat = b_t + b_t * torch.tanh(z)
    return torch.where(over, torch.sign(x) * sat, x)


class BoundedDSRTUpgrade(DSRTUpgrade):
    NUM_RELATION_FEATURES = 9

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
        relation_b: Optional[Sequence[float]] = None,
        delta_b: Optional[Sequence[Sequence[float]]] = None,
    ):
        super().__init__(
            config=config,
            rms_targets=rms_targets,
            mean_targets=mean_targets,
            mid_disp_scale=mid_disp_scale,
            mid_vel_scale=mid_vel_scale,
            relation_mean=relation_mean,
            relation_std=relation_std,
            relation_dim=relation_dim,
        )
        if relation_b is None:
            relation_b = [4.0] * self.NUM_RELATION_FEATURES
        if delta_b is None:
            delta_b = [[1.0] * 30, [1.0] * 30]
        self.register_buffer('relation_b',
                             torch.as_tensor(relation_b, dtype=torch.float64))
        self.register_buffer('delta_b',
                             torch.as_tensor(delta_b, dtype=torch.float64))
        self.num_delta_paths = int(self.delta_b.shape[1])
        self.collect_saturation = False
        self.last_saturation = {}

    # ------------------------------------------------------------------
    # Relation features
    # ------------------------------------------------------------------
    def _relation_standardized(self, data, mid_disp, mid_vel):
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
        physics = torch.stack([
            r0, rm, rm - r0, rad0, radm, speed0, speedm, corr, delta_d], -1)
        return (physics - self.relation_mean) / self.relation_std

    def _relation_input(self, data, features):
        sender = data.edge_index[1]
        receiver = data.edge_index[0]
        species = torch.nn.functional.one_hot(
            data[ATOM_TYPE_EMBEDDING_KEY].argmax(-1), num_classes=2).to(features.dtype)
        species = torch.cat([species[sender], species[receiver]], -1)
        scalars = torch.cat([
            data[NODE_FEATURES_KEY][:, s] for s in self.node_scalar_slices], -1)
        node_scalars = torch.cat([scalars[sender], scalars[receiver]], -1)
        return torch.cat([features, species, node_scalars], -1)

    def _relation_features(self, data, mid_disp, mid_vel):
        standardized = self._relation_standardized(data, mid_disp, mid_vel)
        if self.collect_diagnostics:
            self._diag('relation_standardized_absmax_pre', standardized.abs().max())
            self._diag('relation_standardized_mean_abs_pre', standardized.abs().mean())
        bounded = smooth_saturate(standardized, self.relation_b)
        if self.collect_saturation:
            frac = (standardized.abs() > self.relation_b).double().mean(0)
            self.last_saturation['relation_per_feature'] = frac.cpu().tolist()
            self.last_saturation['relation_fraction'] = float(frac.mean())
        if self.collect_diagnostics:
            self._diag('relation_standardized_absmax', bounded.abs().max())
            self._diag('relation_standardized_mean_abs', bounded.abs().mean())
            self._diag('relation_saturation_fraction',
                       (standardized.abs() > self.relation_b).double().mean())
        encoded = self.relation_encoder(self._relation_input(data, bounded))
        if self.collect_diagnostics:
            self._diag('relation_encoded_rms', encoded.square().mean().sqrt())
            self._diag('relation_encoded_absmax', encoded.abs().max())
        return encoded

    def _relation_encoded_raw(self, data, mid_disp, mid_vel):
        standardized = self._relation_standardized(data, mid_disp, mid_vel)
        return self.relation_encoder(self._relation_input(data, standardized))

    # ------------------------------------------------------------------
    # Dynamic radial kernel
    # ------------------------------------------------------------------
    def _dynamic_layer(self, layer, data, relation, kernel, dm,
                       name='block', kernel_index=0):
        sender = data.edge_index[1]
        receiver = data.edge_index[0]
        weights0 = layer.edge_mlp(data[EDGE_LENGTHS_EMBEDDING_KEY])
        effective_sh, delta_raw = self._effective_sh(data, dm, relation, kernel)
        # e3nn lays out weights path-by-path (30 paths x 64 weights here).
        paths = delta_raw.reshape(delta_raw.shape[0], self.num_delta_paths, -1)
        b = self.delta_b[kernel_index].to(delta_raw.dtype)[None, :, None]
        delta_bounded = smooth_saturate(paths, b).reshape(delta_raw.shape)
        cutoff = self.cutoff(torch.linalg.norm(data[EDGE_VECTORS_KEY], dim=-1))
        correction = cutoff[:, None] * delta_bounded.to(weights0.dtype)
        weights = weights0 + correction
        if self.collect_saturation:
            frac_path = (paths.abs() > b).double().mean(dim=(0, 2))
            self.last_saturation[f'{name}_per_path'] = frac_path.cpu().tolist()
            self.last_saturation[f'{name}_fraction'] = float(frac_path.mean())
        if self.collect_diagnostics:
            self._diag(f'{name}_w0_absmean', weights0.abs().mean())
            self._diag(f'{name}_w0_absmax', weights0.abs().max())
            self._diag(f'{name}_delta_raw_absmax', delta_raw.abs().max())
            self._diag(f'{name}_delta_absmean', correction.abs().mean())
            self._diag(f'{name}_delta_absmax', correction.abs().max())
            self._diag(f'{name}_delta_w0_ratio',
                       correction.abs().mean() / (weights0.abs().mean() + 1e-30))
            self._diag(f'{name}_cutoff_min', cutoff.min())
            self._diag(f'{name}_cutoff_max', cutoff.max())
            self._diag(f'{name}_node_rms_before',
                       data[NODE_FEATURES_KEY].square().mean().sqrt())
        messages = layer.dtp_edge(
            data[NODE_FEATURES_KEY][sender], effective_sh, weights)
        pooled = torch_scatter_sum(messages, receiver, data.num_nodes) / layer.avg_num_neighbors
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
            self._diag(f'{name}_node_rms_after',
                       data[NODE_FEATURES_KEY].square().mean().sqrt())
        return data

    # ------------------------------------------------------------------
    # Calibration hook and forward
    # ------------------------------------------------------------------
    @torch.no_grad()
    def calibration_activations(self, data):
        """Return pre-saturation relation features and raw delta_W paths."""
        self.eval()
        data.compute_edge_vectors()
        data = self._encoding(data)
        data[NODE_FEATURES_KEY] = torch.cat((
            data[ATOM_TYPE_EMBEDDING_KEY],
            data[f'{VELOCITIES_KEY}_norm_embedding'],
            data[f'{SPHERICAL_HARMONIC_KEY}_{VELOCITIES_KEY}'][:, 1:],
        ), dim=1)
        data = self._int_out[0](data)
        data = self._int_out[1](data)
        data = self._int_out[2](data)
        data, mid_disp, mid_vel = self._midpoint_readout(data)
        standardized = self._relation_standardized(data, mid_disp, mid_vel)
        encoded = self._relation_encoded_raw(data, mid_disp, mid_vel)
        raw = []
        for kernel in self.dynamic_kernels:
            delta = kernel.delta_w(encoded)
            raw.append(delta.reshape(delta.shape[0], self.num_delta_paths, -1))
        return standardized.detach(), raw[0].detach(), raw[1].detach()

    def dynamic_forward(self, data):
        if self.collect_diagnostics:
            self.last_diagnostics = {}
        if self.collect_saturation:
            self.last_saturation = {}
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
            self._int_out[3], data, relation, self.dynamic_kernels[0], dm,
            'block3', 0)
        data = self._dynamic_layer(
            self._int_out[4], data, relation, self.dynamic_kernels[1], dm,
            'block4', 1)
        data['mid_displacements'] = mid_disp
        data['mid_velocities'] = mid_vel
        data = self._int_out[5](data)
        data = self._int_out[6](data)
        data = self._conservation(data)
        if self.collect_diagnostics:
            rms = self.rms_targets.detach()
            self._diag('output_disp_absmax_normalized',
                       data.target[:, :3].abs().max())
            self._diag('output_vel_absmax_normalized',
                       data.target[:, 3:].abs().max())
            self._diag('output_disp_absmax_A',
                       data.target[:, :3].abs().max() * rms[0])
            self._diag('output_vel_absmax_A_fs',
                       data.target[:, 3:].abs().max() * rms[1])
        return data

    def control_forward(self, data):
        out = super().control_forward(data)
        if self.collect_diagnostics:
            rms = self.rms_targets.detach()
            self._diag('output_disp_absmax_A',
                       out.target[:, :3].abs().max() * rms[0])
            self._diag('output_vel_absmax_A_fs',
                       out.target[:, 3:].abs().max() * rms[1])
        return out


def torch_scatter_sum(messages, receiver, num_nodes):
    from torch_scatter import scatter
    return scatter(messages, receiver, dim=0, dim_size=num_nodes, reduce='sum')


def load_bounded_model(checkpoint, relation_b, delta_b, device,
                       mode: Optional[str] = None,
                       config=None, rms_targets=None, mid_scales=None,
                       relation_mean=None, relation_std=None):
    """Load a bounded model from an existing DSRT checkpoint plus thresholds."""
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if config is None:
        config = saved['config']
    if rms_targets is None:
        rms_targets = saved['rms_targets']
    if mid_scales is None:
        mid_scales = saved['mid_scales']
    if relation_mean is None:
        relation_mean = saved['relation_mean']
    if relation_std is None:
        relation_std = saved['relation_std']
    torch.set_default_dtype(torch.float64)
    model = BoundedDSRTUpgrade(
        config=config,
        rms_targets=rms_targets.tolist() if torch.is_tensor(rms_targets) else rms_targets,
        mean_targets=[0.0, 0.0],
        mid_disp_scale=float(mid_scales[0]),
        mid_vel_scale=float(mid_scales[1]),
        relation_mean=relation_mean.tolist() if torch.is_tensor(relation_mean) else relation_mean,
        relation_std=relation_std.tolist() if torch.is_tensor(relation_std) else relation_std,
        relation_b=relation_b,
        delta_b=delta_b,
    )
    missing, unexpected = model.load_state_dict(saved['model'], strict=False)
    model.to(device).eval()
    if mode is not None:
        model.mode = mode
    else:
        model.mode = saved.get('mode', 'dynamic')
    return model, saved, list(missing), list(unexpected)
