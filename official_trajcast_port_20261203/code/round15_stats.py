"""Round-15 P1 training-time molecular motion statistics.

Six per-molecule-averaged per-frame statistics from the existing
mass-orthogonal translation/rotation/internal projection on two states
(each state projected with its own geometry, fixed initial O,H,H molecule
assignment, minimum-image whole molecules, common laboratory frame):

  K_s = 0.5 * KINETIC_TO_EV * sum_i m_i ||v'_{s,i}||^2 / n_mol
  J_s = 0.5 * KINETIC_TO_EV * sum_i m_i ||v'_{s,i}-v_{s,i}||^2 / n_mol
  for s in {translation, rotation, internal}; K uses the end state and J the
  two projected states' velocity change from the same initial molecule labels.

All training targets are computed ONLY from the official Water 5 fs TRAIN
split (5000 pairs).  VAL/TEST, diffusion/RDF/rotational-correlation targets,
published rollout trajectories and synthetic-potential trajectories are never
used here.

T1: first state = real TRAIN start; second state = model one-step prediction.
T2: first state = sampled state from 8 autonomous replicas maintained from 8
distinct TRAIN starts; second state = one differentiable model prediction.
Autonomous propagation before sampling runs under torch.no_grad; statistics
differentiate only through the final one-step mapping.  T2 age counts the
8 no-grad 5-fs propagation steps per sampling event; at total age 1000 steps
all replicas reset to fresh distinct TRAIN starts.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

import torch

from motion_loss import decompose_modes
from physics.units import KINETIC_TO_EV

STAT_NAMES = ["K_translation", "K_rotation", "K_internal",
              "J_translation", "J_rotation", "J_internal"]
KEYS = ["translation", "rotation", "internal"]


def _cells_for_batch(cell, n_graphs, device):
    c = torch.as_tensor(cell)
    if c.ndim == 2:
        if tuple(c.shape) == (3, 3):
            return [c.to(device)] * n_graphs
        if c.shape[0] == 3 * n_graphs:
            return [c[3 * g:3 * g + 3].to(device) for g in range(n_graphs)]
        raise ValueError(f"unexpected cell shape {tuple(c.shape)}")
    if c.ndim == 3 and c.shape[0] == n_graphs:
        return [c[g].to(device) for g in range(n_graphs)]
    raise ValueError(f"unexpected cell shape {tuple(c.shape)}")


def _molecule_ids(n_atoms, device):
    if n_atoms % 3:
        raise ValueError("water atom count must be divisible by 3")
    return torch.arange(n_atoms // 3, dtype=torch.long,
                        device=device).repeat_interleave(3)


def unwrap_water_geometry(q, masses, molecule_ids, cell, z=None):
    """Return whole-molecule coordinates anchored at each molecular O atom.

    The fixed initial molecule assignment (O,H,H triplets) is preserved.
    Hydrogen positions are reconstructed from their oxygen anchor by the
    minimum-image displacement in the supplied cell.  This makes the geometry
    invariant to arbitrary per-atom periodic reimaging before applying the
    existing mass-orthogonal decompose_modes() projection.  It is differentiable
    with respect to q (rounding selects the periodic branch only).
    """
    q = q.reshape(-1, 3)
    n = len(q)
    if n % 3:
        raise ValueError("water atom count must be divisible by 3")
    if z is not None:
        zz = z.reshape(-1).long()
        if len(zz) != n or not bool((zz.reshape(-1, 3)[:, 0] == 8).all()
                                    and (zz.reshape(-1, 3)[:, 1:] == 1).all()):
            raise ValueError("expected water O,H,H atom order for unwrapping")
    expected = torch.arange(n // 3, dtype=molecule_ids.dtype,
                            device=molecule_ids.device).repeat_interleave(3)
    if not torch.equal(molecule_ids.reshape(-1), expected):
        raise ValueError("initial O,H,H molecule assignment required")
    anchors = q[0::3]
    anchor_per_atom = anchors.repeat_interleave(3, dim=0)
    cell64 = torch.as_tensor(cell, dtype=torch.float64, device=q.device)
    delta = (q - anchor_per_atom).to(torch.float64)
    inv = torch.linalg.inv(cell64)
    frac = delta @ inv
    frac = frac - torch.round(frac)
    delta_mic = frac @ cell64
    return (anchor_per_atom.to(q.dtype) + delta_mic.to(q.dtype)).reshape(n, 3)


def pair_statistics_single(q0, v0, q1, v1, masses, molecule_ids, cell, z=None):
    """Six statistics (eV per molecule) for one water graph; differentiable.

    Each state is projected with its own geometry; molecule labels are the
    fixed initial O,H,H assignment; minimum image is applied consistently and
    all quantities stay in the same laboratory frame.
    """
    dtype = v0.dtype
    q0w = unwrap_water_geometry(q0, masses, molecule_ids, cell, z=z)
    q1w = unwrap_water_geometry(q1, masses, molecule_ids, cell, z=z)
    p0 = decompose_modes(q0w, v0, masses, molecule_ids, cell)
    p1 = decompose_modes(q1w, v1, masses, molecule_ids, cell)
    m = masses.reshape(-1).to(torch.float64)
    nm = int(molecule_ids.max()) + 1
    ks, js = [], []
    for key in KEYS:
        a = p0[key].to(torch.float64).reshape(len(m), 3)
        b = p1[key].to(torch.float64).reshape(len(m), 3)
        K = 0.5 * KINETIC_TO_EV * (m[:, None] * b.square()).sum() / nm
        J = 0.5 * KINETIC_TO_EV * (m[:, None] * (b - a).square()).sum() / nm
        ks.append(K.to(dtype))
        js.append(J.to(dtype))
    return torch.stack(ks + js)


def graph_stat_slices(q0, v0, q1, v1, masses, cell, batch=None, z=None):
    q0 = q0.reshape(-1, 3); v0 = v0.reshape(-1, 3)
    q1 = q1.reshape(-1, 3); v1 = v1.reshape(-1, 3)
    masses = masses.reshape(-1)
    n = len(q0)
    if batch is None:
        batch = torch.zeros(n, dtype=torch.long, device=q0.device)
    batch = batch.reshape(-1)
    if len(batch) != n:
        raise ValueError("batch length mismatch")
    n_graphs = int(batch.max()) + 1
    cells = _cells_for_batch(cell, n_graphs, q0.device)
    zz_all = z.reshape(-1).long() if z is not None else None
    if zz_all is not None and len(zz_all) != n:
        raise ValueError("z length mismatch")
    out = []
    for g in range(n_graphs):
        idx = torch.where(batch == g)[0]
        if len(idx) == 0:
            raise ValueError("empty graph in batch")
        zz = zz_all[idx] if zz_all is not None else None
        if zz is not None:
            if len(zz) % 3 or not bool((zz.reshape(-1, 3)[:, 0] == 8).all()
                                       and (zz.reshape(-1, 3)[:, 1:] == 1).all()):
                raise ValueError("expected water O,H,H atom order")
        mol = _molecule_ids(len(idx), q0.device)
        out.append((q0[idx], v0[idx], q1[idx], v1[idx], masses[idx], mol,
                    cells[g], zz))
    return out


def pair_statistics_batch(q0, v0, q1, v1, masses, cell, batch=None, z=None):
    """Return [B,6] stats in STAT_NAMES order for a batched water graph."""
    parts = graph_stat_slices(q0, v0, q1, v1, masses, cell, batch, z)
    return torch.stack([pair_statistics_single(*p) for p in parts], 0)


@torch.no_grad()
def compute_train_reference(graphs, limit=None, device="cpu", chunk=32):
    """Compute six-stat population mean/std on real official TRAIN 5 fs pairs.

    Records initial-vs-final component kinetic distributions, paired-frame
    differences, t statistics, total-KE drift and frame-index slopes.  These
    diagnostics test the prepared TRAIN initial/final states for non-strict
    stationarity instead of assuming it silently.
    """
    n = len(graphs) if limit is None else min(int(limit), len(graphs))
    stats_chunks = []
    init_chunks = []
    final_chunks = []
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        B = end - start
        q0 = torch.stack([g.pos.float() for g in graphs[start:end]], 0).to(device)
        v0 = torch.stack([g.velocities.float() for g in graphs[start:end]], 0).to(device)
        q1 = torch.stack([(g.pos + g.displacements).float()
                          for g in graphs[start:end]], 0).to(device)
        v1 = torch.stack([g.update_velocities.float()
                          for g in graphs[start:end]], 0).to(device)
        masses = torch.stack([g.atomic_masses.reshape(-1).float()
                              for g in graphs[start:end]], 0).to(device)
        z = torch.stack([g.atomic_numbers.reshape(-1).long()
                         for g in graphs[start:end]], 0).to(device)
        cell = torch.stack([torch.as_tensor(g.cell).float()
                            for g in graphs[start:end]], 0).to(device)
        batch = torch.arange(B, device=device).repeat_interleave(q0.shape[1])
        st = pair_statistics_batch(q0.reshape(-1, 3), v0.reshape(-1, 3),
                                   q1.reshape(-1, 3), v1.reshape(-1, 3),
                                   masses.reshape(-1), cell.reshape(-1, 3),
                                   batch, z.reshape(-1))
        stats_chunks.append(st.detach().cpu())
        # Component kinetic energies for initial and final states separately.
        ks0, ks1 = [], []
        for gi in range(B):
            mol = _molecule_ids(q0.shape[1], q0.device)
            q0w = unwrap_water_geometry(q0[gi], masses[gi], mol, cell[gi], z=z[gi])
            q1w = unwrap_water_geometry(q1[gi], masses[gi], mol, cell[gi], z=z[gi])
            p0 = decompose_modes(q0w, v0[gi], masses[gi], mol, cell[gi])
            p1 = decompose_modes(q1w, v1[gi], masses[gi], mol, cell[gi])
            m = masses[gi].double(); nm = mol.max() + 1
            ks0.append(torch.stack([
                0.5 * KINETIC_TO_EV * (m[:, None] * p0[k].double().reshape(len(m), 3).square()).sum() / nm
                for k in KEYS]))
            ks1.append(torch.stack([
                0.5 * KINETIC_TO_EV * (m[:, None] * p1[k].double().reshape(len(m), 3).square()).sum() / nm
                for k in KEYS]))
        init_chunks.append(torch.stack(ks0, 0).cpu())
        final_chunks.append(torch.stack(ks1, 0).cpu())
    A = torch.cat(stats_chunks, 0).double().numpy()
    I = torch.cat(init_chunks, 0).double().numpy()
    F = torch.cat(final_chunks, 0).double().numpy()
    mean = A.mean(axis=0)
    std_sample = A.std(axis=0, ddof=1)
    std_pop = A.std(axis=0, ddof=0)
    floor = 1e-8
    std_floor = np.maximum(std_sample, floor)
    init_mean = I.mean(axis=0); final_mean = F.mean(axis=0)
    diff = F - I
    diff_mean = diff.mean(axis=0)
    diff_std = diff.std(axis=0, ddof=1)
    se = diff_std / math.sqrt(len(diff))
    tstat = diff_mean / np.maximum(se, 1e-30)
    idx = np.arange(n, dtype=np.float64)
    def slope(y):
        return float(np.polyfit(idx, np.asarray(y, dtype=np.float64), 1)[0])
    return {
        "n_frames": int(n),
        "stat_names": STAT_NAMES,
        "mean": mean.tolist(),
        "std_sample_ddof1": std_sample.tolist(),
        "std_population_ddof0": std_pop.tolist(),
        "std_floor": std_floor.tolist(),
        "std_floor_value": floor,
        "min_std_raw": float(std_sample.min()),
        "mean_abs_std": float(np.mean(std_sample)),
        "init_KE_components_mean_eV_per_mol": init_mean.tolist(),
        "final_KE_components_mean_eV_per_mol": final_mean.tolist(),
        "init_KE_components_std_eV_per_mol": I.std(axis=0, ddof=1).tolist(),
        "final_KE_components_std_eV_per_mol": F.std(axis=0, ddof=1).tolist(),
        "final_minus_init_KE_mean_eV_per_mol": diff_mean.tolist(),
        "final_minus_init_KE_std_eV_per_mol": diff_std.tolist(),
        "final_minus_init_KE_se_eV_per_mol": se.tolist(),
        "final_minus_init_KE_t": tstat.tolist(),
        "init_total_KE_mean_eV_per_mol": float(init_mean.sum()),
        "final_total_KE_mean_eV_per_mol": float(final_mean.sum()),
        "total_KE_drift_final_minus_init_eV_per_mol": float(diff_mean.sum()),
        "total_KE_frame_index_slope_initial_eV_per_mol_per_frame": slope(I.sum(axis=1)),
        "total_KE_frame_index_slope_final_eV_per_mol_per_frame": slope(F.sum(axis=1)),
        "preparation_state_stationarity_note": (
            "TRAIN pairs are official 5 fs consecutive pairs; initial/final component "
            "KE means, paired differences/t and frame-index slopes are recorded because "
            "the prepared split is not assumed strictly stationary."),
        "source": "official Water 5 fs TRAIN split only",
        "units": "six stats in eV per molecule; K end-state component kinetic energy; J component velocity-change energy",
    }


def split_half_stat_loss(stats_batch, ref_mean, ref_std_floor, generator=None):
    """Unbiased split-half estimator of six standardized mean-difference squares.

    Final loss = mean_k [ (mean_A(s_k)-ref_k)*(mean_B(s_k)-ref_k)/std_k^2 ].
    Batch elements are randomly partitioned into two equal halves.  A single
    batch loss may be negative and is never clamped.  Diagnostics record
    full-batch mean bias and variance ratio so distribution compression cannot
    masquerade as successful fitting.
    """
    B = int(stats_batch.shape[0])
    if B < 2 or B % 2:
        raise ValueError("stats batch must be even size >= 2")
    ref_mean = torch.as_tensor(ref_mean, dtype=stats_batch.dtype,
                               device=stats_batch.device)
    ref_std = torch.as_tensor(ref_std_floor, dtype=stats_batch.dtype,
                              device=stats_batch.device)
    if generator is not None:
        perm = torch.randperm(B, generator=generator).to(stats_batch.device)
    else:
        perm = torch.randperm(B, device=stats_batch.device)
    A = perm[:B // 2]; C = perm[B // 2:]
    mean_A = stats_batch[A].mean(0)
    mean_C = stats_batch[C].mean(0)
    dA = mean_A - ref_mean
    dC = mean_C - ref_mean
    zA = dA / ref_std; zC = dC / ref_std
    terms = zA * zC
    loss = terms.mean()
    full_mean = stats_batch.mean(0)
    full_var = stats_batch.var(0, unbiased=False)
    ref_var = ref_std.square()
    diag = {
        "group_A_indices": A.detach().cpu().tolist(),
        "group_B_indices": C.detach().cpu().tolist(),
        "loss": float(loss.detach().item()),
        "group_A_mean_minus_ref": dA.detach().cpu().tolist(),
        "group_B_mean_minus_ref": dC.detach().cpu().tolist(),
        "standardized_products": terms.detach().cpu().tolist(),
        "full_mean_minus_ref": (full_mean - ref_mean).detach().cpu().tolist(),
        "full_stat_mean": full_mean.detach().cpu().tolist(),
        "full_stat_var": full_var.detach().cpu().tolist(),
        "ref_var_floor_sq": ref_var.detach().cpu().tolist(),
        "variance_ratio_full_over_ref": (full_var / ref_var).detach().cpu().tolist(),
        "mean_squared_standardized_bias_full": (
            ((full_mean - ref_mean) / ref_std).square().mean().detach().cpu().item()
        ),
    }
    return loss, diag


# ---------------------------------------------------------------------------
# T2 autonomous replica helpers (only official TRAIN starts are used)
# ---------------------------------------------------------------------------
def fast_periodic_edges_graph(pos, cell, cutoff):
    """Exact periodic cutoff neighbor list for orthogonal water cell.

    Same edge set/shift convention as cached official graph: edge_index[0]=dst,
    edge_index[1]=src, pos[src]-pos[dst]+shifts local. Row-major ordering
    differs only in FP summation order (~1e-7 model output difference).
    """
    pos64 = pos.detach().to(torch.float64)
    cell64 = torch.as_tensor(cell, dtype=torch.float64, device=pos.device).reshape(3, 3)
    vec = pos64[None, :, :] - pos64[:, None, :]
    inv = torch.linalg.inv(cell64)
    frac = vec @ inv
    shift_idx = torch.round(frac)
    local = (frac - shift_idx) @ cell64
    dist = local.norm(dim=-1)
    mask = (dist < float(cutoff)) & (dist > 0.0)
    ii, jj = torch.nonzero(mask, as_tuple=True)
    edge_index = torch.stack([ii, jj], 0).to(torch.long)
    shifts = (-(shift_idx[ii, jj] @ cell64)).to(pos.dtype)
    return edge_index, shifts


def _wrap_box(pos, cell):
    from trajcast.utils.atomic_computes import wrap_positions_back_to_box_torch
    return wrap_positions_back_to_box_torch(pos, cell)


def water_exchange_counts_torch(q, cell, threshold=1.3):
    """Vectorized per-frame exchange counts for stacked water frames.

    q [B,N,3], cell [B,3,3] or [3,3].  Matches the official detector family:
    assigned O-H >1.3 A AND nearest alternative O <1.3 A.  Returns int [B]
    and max assigned O-H norm.
    """
    q = q.reshape(q.shape[0], -1, 3).to(torch.float64)
    if cell.ndim == 2:
        cell = cell.unsqueeze(0).expand(q.shape[0], -1, -1)
    cell = cell.to(torch.float64)
    inv = torch.linalg.inv(cell)
    o = q[:, 0::3, :]
    h = torch.cat([q[:, 1::3, :], q[:, 2::3, :]], dim=1)  # [B,2M,3]
    nm = o.shape[1]
    # assigned O for each H: first M H belong to molecule 0..M-1, next M same
    assigned_o = o
    # aligned by molecule index
    def mic(v):
        extra = v.ndim - 2
        shape_mat = [cell.shape[0]] + [1] * extra + [3, 3]
        f = torch.matmul(v.unsqueeze(-2), inv.reshape(*shape_mat)).squeeze(-2)
        f = f - torch.round(f)
        return torch.matmul(f.unsqueeze(-2), cell.reshape(*shape_mat)).squeeze(-2)
    diff_assigned = torch.cat([
        mic(h[:, :nm, :] - assigned_o),
        mic(h[:, nm:, :] - assigned_o)], dim=1)
    d_assigned = diff_assigned.norm(dim=-1)
    # nearest oxygen for each H
    dist = mic(h[:, :, None, :] - o[:, None, :, :]).norm(dim=-1)  # [B,2M,M]
    nearest = dist.min(dim=-1).values
    ex_h = (d_assigned > threshold) & (nearest < threshold)
    ex = ex_h[:, :nm] | ex_h[:, nm:]
    return ex.sum(dim=1), d_assigned.max()


def _exchange_counts_for_graphs(graphs):
    q = torch.stack([g.pos for g in graphs], 0)
    cells = torch.stack([g.cell.reshape(3, 3) for g in graphs], 0)
    return water_exchange_counts_torch(q, cells)


class PersistentExchangeError(RuntimeError):
    pass


class ReplicaManager:
    """T2 autonomous replicas: 8 distinct official TRAIN starts per seed.

    - Replicas stay at age 0 until the first active sampling update (training
      update >= t2_start_update; formal start update 200).
    - At each active statistics update, before sampling, all replicas advance
      advance_steps=8 no-grad 5-fs steps (no thermostat, no momentum removal,
      no velocity rescaling). Age increments by exactly 8.
    - Sampling then runs one differentiable model step from the detached
      sampled states for the six statistics; only that final mapping is
      differentiated.
    - Age 1000 is sampled once and then all replicas reset to fresh distinct
      TRAIN starts with age 0. Each replica always comes from a distinct
      TRAIN frame in the deterministic seed-specific permutation.
    - Sustained bond exchange (any exchange counts in two consecutive 5-fs
      propagated steps) or any non-finite propagated state raises
      PersistentExchangeError/RuntimeError, which stops the arm.
    """
    def __init__(self, train_graphs, seed, device, t2_start_update=200,
                 advance_steps=8, reset_age=1000, n_replicas=8):
        self.train_graphs = train_graphs
        self.seed = int(seed)
        self.device = torch.device(device)
        self.t2_start_update = int(t2_start_update)
        self.advance_steps = int(advance_steps)
        self.reset_age = int(reset_age)
        self.n = int(n_replicas)
        if self.n != 8:
            raise ValueError("Round-15 T2 requires exactly 8 replicas")
        if self.reset_age % self.advance_steps:
            raise ValueError("reset_age must be a multiple of advance_steps")
        self.gen = torch.Generator(device="cpu").manual_seed(self.seed + 1501)
        self._perm = torch.randperm(len(train_graphs), generator=self.gen).tolist()
        self._cursor = 0
        self.start_ids = []
        self.reset_count = 0
        self.reset_events = []
        self.prev_exchange = torch.zeros(self.n, dtype=torch.long)
        self.total_no_grad_steps = 0
        self._load_fresh()
        self.ages = [0] * self.n

    def _next_ids(self):
        ids = []
        used = set()
        while len(ids) < self.n:
            if self._cursor >= len(self._perm):
                self._perm = torch.randperm(len(self.train_graphs), generator=self.gen).tolist()
                self._cursor = 0
            idx = int(self._perm[self._cursor]); self._cursor += 1
            if idx not in used:
                used.add(idx); ids.append(idx)
        return ids

    def _load_fresh(self):
        self.start_ids = self._next_ids()
        graphs = []
        for idx in self.start_ids:
            import copy
            g = copy.deepcopy(self.train_graphs[idx]).to(self.device)
            g.pos = g.pos.detach().clone()
            g.velocities = g.velocities.detach().clone()
            g.batch = torch.zeros(g.pos.shape[0], dtype=torch.long, device=self.device)
            graphs.append(g)
        self.graphs = graphs
        self.ages = [0] * self.n
        self.prev_exchange = torch.zeros(self.n, dtype=torch.long)
        return graphs

    def reset(self, reason, update):
        old_age = int(max(self.ages)) if self.ages else 0
        self.reset_count += 1
        self.reset_events.append({"update": int(update), "reason": str(reason),
                                  "age_reached": old_age})
        self._load_fresh()

    @torch.no_grad()
    def advance_no_grad(self, model, update):
        """Advance all replicas advance_steps without gradients or thermostat."""
        from torch_geometric.data import Batch
        was_training = model.training
        model.eval()
        for step_i in range(self.advance_steps):
            batch = Batch.from_data_list(self.graphs).to(self.device)
            out = model(batch)
            dq = out["displacements"].detach()
            vnew = out["velocities"].detach()
            if not (bool(torch.isfinite(dq).all()) and bool(torch.isfinite(vnew).all())):
                if was_training:
                    model.train()
                raise RuntimeError(f"non-finite T2 propagated state at update {update} step {step_i}")
            offset = 0
            for g in self.graphs:
                n = g.pos.shape[0]
                g.pos = _wrap_box(g.pos + dq[offset:offset + n], g.cell.reshape(3, 3))
                g.velocities = vnew[offset:offset + n].clone()
                cutoff = g.cutoff_radius.item() if torch.is_tensor(g.cutoff_radius) else float(g.cutoff_radius)
                g.edge_index, g.shifts = fast_periodic_edges_graph(g.pos, g.cell, cutoff)
                if not bool(torch.isfinite(g.pos).all()):
                    if was_training:
                        model.train()
                    raise RuntimeError(f"non-finite T2 positions at update {update}")
                offset += n
            counts, max_oh = _exchange_counts_for_graphs(self.graphs)
            counts_cpu = counts.detach().cpu().long()
            # Official sustained-exchange criterion at 5-fs step resolution:
            # exchange counts > 0 on two consecutive samples.
            sustained = (counts_cpu > 0) & (self.prev_exchange > 0)
            if bool(sustained.any()):
                bad = [int(x) for x in torch.where(sustained)[0].tolist()]
                if was_training:
                    model.train()
                raise PersistentExchangeError(
                    f"sustained bond exchange in T2 replicas {bad} at update {update}, "
                    f"propagation step {step_i + 1}, max_assigned_OH_A={float(max_oh):.4f}")
            self.prev_exchange = counts_cpu
            self.total_no_grad_steps += self.n
        if was_training:
            model.train()
        self.ages = [a + self.advance_steps for a in self.ages]
        return self.graphs

    def sample_and_maybe_reset(self, model, update):
        """Handle one active T2 statistics update; returns detached replica graphs."""
        if int(update) < self.t2_start_update:
            return None
        # If reset was scheduled after the previous age-1000 sample, it was
        # already applied at the end of that call.  Advance no-grad now.
        graphs = self.advance_no_grad(model, update)
        return graphs

    def post_sample_reset_if_due(self, update):
        if min(self.ages) >= self.reset_age:
            self.reset(reason="age_reached_reset_limit", update=update)
            return True
        return False


def predicted_end_state_batch(model, graphs):
    """One differentiable model step from detached sampled replica graphs."""
    from torch_geometric.data import Batch
    batch = Batch.from_data_list(graphs)
    out = model(batch)
    q0 = batch.pos
    v0 = batch.velocities
    q1 = batch.pos + out["displacements"]
    v1 = out["velocities"]
    masses = batch.atomic_masses.reshape(-1)
    cell = batch.cell
    z = batch.atomic_numbers.reshape(-1)
    bsz = batch.batch
    stats = pair_statistics_batch(q0, v0, q1, v1, masses, cell, bsz, z)
    return stats, out, batch


def random_grad_scale_norm(base_grads, param_list, fraction=0.25, zero_threshold=1e-10):
    """Scale stats grads (already in p.grad) to fraction of base-gradient norm."""
    base_sq = 0.0
    for g in base_grads:
        if g is not None:
            base_sq += float(g.detach().double().square().sum().item())
    base_norm = math.sqrt(base_sq)
    stats_sq = 0.0
    for p in param_list:
        if p.grad is not None:
            stats_sq += float(p.grad.detach().double().square().sum().item())
    stats_norm = math.sqrt(stats_sq)
    if stats_norm < float(zero_threshold):
        return {"base_norm": base_norm, "stats_norm": stats_norm,
                "scaled_stats_norm_target": 0.0, "scale": 0.0,
                "stats_treated_zero": True}
    target = float(fraction) * base_norm
    scale = target / stats_norm
    return {"base_norm": base_norm, "stats_norm": stats_norm,
            "scaled_stats_norm_target": target, "scale": scale,
            "stats_treated_zero": False}
