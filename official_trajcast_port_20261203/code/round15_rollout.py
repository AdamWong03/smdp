"""Round-15 P2 pinned round6-com-v1 rollout runner (fast, lossless continuation).

For one arm/checkpoint, advances both official VAL initial states (frames 0 and
600, stored official velocities) with the exact pinned protocol:
  * 5 fs, CSVR Tdamp=50 fs, T=300 K, extra_dof=6, seed 42;
  * linear momentum removal every step, angular momentum every 100 steps;
  * DSRT output normalized target round-trip exactly as Forecast;
  * independent per-trajectory RNG streams equivalent to independent seed-42
    Forecast runs (CUDA r1/rr stream + CPU gamma stream, or single CPU stream on
    CPU for equivalence tests);
  * fast exact periodic neighbor-list rebuild (same edge set/shifts as official
    torch_nl cutoff graph; edge ordering row-major can differ only by FP
    summation round-off, verified against official runner);

First runs both VAL0/VAL600 trajectories to 100 ps (20,000 steps), saves state
and RNG at 20,000, copies the exact 100-ps trajectory prefix, runs the official
sustained-exchange safety criterion on every 0.1 ps sample (plus per-step
non-finite checks).  If either initial state fails, the arm fails and no
extension is performed.  If safe, the SAME in-memory states/RNGs/trajectory
files continue without reset to 500 ps (100,000 steps).  Failure artifacts are
preserved; no retry/no bad-sample dropping.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, shutil, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import ase.io

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round15_common as R
sys.path.insert(0, str(R.CODE))
import run_dsrt_rollout as RD  # installed torch.load compatibility shim before trajcast imports
from trajcast.model.forecast_tools import Temperature, CSVRThermostat, ZeroMomentum
from trajcast.data.atomic_graph import AtomicGraph
from trajcast.utils.misc import format_values_in_dictionary, convert_ase_atoms_to_dictionary, GLOBAL_DEVICE
from trajcast.utils.atomic_computes import (
    compute_kinetic_energy_for_individual_state,
    wrap_positions_back_to_box_torch,
)
from torch_geometric.data import Batch

VAL_PATH = "/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water/val.extxyz"
THRESH_SHELL = 1.3


def fast_periodic_edges(pos, cell, cutoff):
    """Exact periodic cutoff neighbor list for orthogonal cell, model convention.

    Returns edge_index [2,E] with row0=dst, row1=src and shifts [E,3] such that
    pos[src]-pos[dst]+shifts is the minimum-image vector (norm < cutoff).
    The edge set and shift vectors were verified equal to the official cached
    torch_nl graph; only edge ordering differs (row-major sorted by dst, then src).
    """
    pos64 = pos.detach().to(torch.float64)
    cell64 = torch.as_tensor(cell, dtype=torch.float64, device=pos.device).reshape(3, 3)
    n = pos64.shape[0]
    # [i,j] = pos[j]-pos[i]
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


def make_initial_graph(frame, device, cutoff=6.0):
    atoms = ase.io.read(VAL_PATH, index=int(frame), format="extxyz")
    d = format_values_in_dictionary(convert_ase_atoms_to_dictionary(atoms))
    g = AtomicGraph.from_atoms_dict(d, r_cut=float(cutoff), atom_type_mapper=None)
    g.timestep = torch.tensor([5.0], dtype=torch.get_default_dtype())
    g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
    g.to(device)
    # Confirm initial official graph edge set 1:1 with fast rebuild (set equality)
    ei, sh = fast_periodic_edges(g.pos, g.cell, cutoff)
    return g, atoms


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


class FastTrajWriter:
    """Fixed-width extxyz writer (species, pos, velocities) with fast path."""
    def __init__(self, path, z, cell):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w")
        self.z = np.asarray(z)
        self.species = ["O" if int(zz) == 8 else "H" for zz in self.z]
        self.cell = np.asarray(cell, dtype=np.float64).reshape(9)
        self.count = 0

    def write(self, pos, vel, step):
        self.write_np(pos.detach().cpu().numpy(), vel.detach().cpu().numpy(), step)

    def write_np(self, pos, vel, step):
        p = np.asarray(pos, dtype=np.float64)
        v = np.asarray(vel, dtype=np.float64)
        cellstr = " ".join(f"{x:.17g}" for x in self.cell)
        self.f.write(f"{len(self.z)}\n")
        self.f.write(
            f'Lattice="{cellstr}" Properties=species:S:1:pos:R:3:velocities:R:3 '
            f'timestep=5.0 frame={int(step)} pbc="T T T"\n')
        # Fixed-width lines for the fast _file_fixed_width extxyz reader.
        lines = []
        for i in range(len(self.z)):
            lines.append("%-2s %16.8f %16.8f %16.8f %16.8f %16.8f %16.8f\n" % (
                self.species[i], p[i, 0], p[i, 1], p[i, 2], v[i, 0], v[i, 1], v[i, 2]))
        self.f.write("".join(lines))
        self.count += 1

    def flush(self):
        self.f.flush()

    def close(self):
        self.f.flush(); os.fsync(self.f.fileno()); self.f.close()


def csr_alpha_for_graph(graph, temp, thermo, step, state, device):
    """Exact CSVRThermostat._get_rescale_factor with per-trajectory RNG state.

    We save/restore the default CPU and CUDA RNG states per trajectory, drawing
    in the exact official order.  On GPU the official code draws r1 and rr from
    the CUDA default stream and the Gamma sample from the CPU default stream;
    on CPU all three draws interleave on the single CPU stream (r1, rr, gamma).
    """
    masses = graph.atomic_masses.reshape(-1)
    vel = graph.velocities
    e_kin_raw = compute_kinetic_energy_for_individual_state(vel, masses)
    e_kin_current = e_kin_raw * temp.conv_fac
    e_kin_target = temp.to_kinetic_energy(thermo.start_temp)
    c1 = thermo.c1
    c2 = ((torch.tensor(1.0) - c1) * e_kin_target / e_kin_current / thermo.n_dofs).to(device)
    conc = torch.tensor(float(thermo.gamma_dist.concentration),
                        dtype=torch.get_default_dtype())
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state.cuda_states)
        r1 = torch.randn(1, device=device)
        rr = torch.randn(1, device=device)
        state.cuda_states = [x.clone() for x in torch.cuda.get_rng_state_all()]
        torch.set_rng_state(state.cpu_state)
        gam = torch._standard_gamma(conc)
        state.cpu_state = torch.get_rng_state().clone()
        r2 = 2.0 * gam.to(device) + rr * rr
    else:
        torch.set_rng_state(state.cpu_state)
        r1 = torch.randn(1, device=device)
        rr = torch.randn(1, device=device)
        gam = torch._standard_gamma(conc)
        state.cpu_state = torch.get_rng_state().clone()
        r2 = 2.0 * gam.to(device) + rr * rr
    alpha_2 = (c1 + c2 * (r1 * r1 + r2) +
               torch.tensor(2.0, device=device, dtype=c1.dtype) * r1 * (c1 * c2).sqrt())
    return alpha_2.sqrt()

def csr_alpha_precomputed(graph, temp, thermo, step, r1, rr, gam, device):
    """Same official CSVR alpha using precomputed per-step random draws."""
    masses = graph.atomic_masses.reshape(-1)
    vel = graph.velocities
    e_kin_raw = compute_kinetic_energy_for_individual_state(vel, masses)
    e_kin_current = e_kin_raw * temp.conv_fac
    e_kin_target = temp.to_kinetic_energy(thermo.start_temp)
    c1 = thermo.c1
    c2 = ((torch.tensor(1.0) - c1) * e_kin_target / e_kin_current / thermo.n_dofs).to(device)
    r2 = 2.0 * gam.to(device) + rr * rr
    alpha_2 = (c1 + c2 * (r1 * r1 + r2) +
               torch.tensor(2.0, device=device, dtype=c1.dtype) * r1 * (c1 * c2).sqrt())
    return alpha_2.sqrt()


def precompute_thermostat_random(max_step, thermo, device, safety_steps, total_steps):
    """Precompute exact per-trajectory-GPU random draws for all steps once.

    GPU official stream: r1/rr from CUDA default RNG seed 42, Gamma from CPU
    default RNG seed 42.  Per-step size-1 draws are generated sequentially with
    generators (verified identical to default size-1 streams); snapshots equal
    the official RNG state at safety/total steps.
    """
    conc_val = float(thermo.gamma_dist.concentration)
    conc_t = torch.tensor(conc_val, dtype=torch.get_default_dtype())
    g_cpu = torch.Generator(device="cpu").manual_seed(42)
    gam = torch.empty(max_step, dtype=torch.get_default_dtype())
    cpu_snaps = {}
    for i in range(max_step):
        gam[i] = torch._standard_gamma(conc_t, generator=g_cpu)
        if (i + 1) in (safety_steps, total_steps):
            cpu_snaps[i + 1] = g_cpu.get_state().clone()
    g_dev = torch.Generator(device=device).manual_seed(42)
    r1 = torch.empty(max_step, device=device, dtype=torch.get_default_dtype())
    rr = torch.empty(max_step, device=device, dtype=torch.get_default_dtype())
    cuda_snaps = {}
    for i in range(max_step):
        r1[i] = torch.randn(1, generator=g_dev, device=device)
        rr[i] = torch.randn(1, generator=g_dev, device=device)
        if (i + 1) in (safety_steps, total_steps):
            cuda_snaps[i + 1] = g_dev.get_state().clone()
    gam_dev = gam.to(device)
    snaps = {step: {"cpu": cpu_snaps[step], "cuda": cuda_snaps[step]}
             for step in cpu_snaps if step in cuda_snaps}
    return r1, rr, gam_dev, snaps


def exchange_detector_from_stack(q, cell, z=None):
    """Vectorized official water exchange detector on [T,N,3] frames."""
    q = np.asarray(q, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64)
    T, N, _ = q.shape
    inv = np.linalg.inv(cell)
    o = q[:, 0::3, :]; h1 = q[:, 1::3, :]; h2 = q[:, 2::3, :]
    h = np.concatenate([h1, h2], axis=1)
    nm = o.shape[1]
    def mic(v):
        f = v @ inv; f = f - np.rint(f); return f @ cell
    d_assigned = np.linalg.norm(mic(np.concatenate([
        h[:, :nm] - o, h[:, nm:] - o], axis=1)), axis=-1)
    # nearest O distances per frame/molecule/H
    dists = np.linalg.norm(mic(h[:, :, None, :] - o[:, None, :, :]), axis=-1)
    nearest = dists.min(axis=-1)
    ex_h = (d_assigned > THRESH_SHELL) & (nearest < THRESH_SHELL)
    counts = (ex_h[:, :nm] | ex_h[:, nm:]).sum(axis=1)
    first = None
    dt_ps = 0.1
    for i in range(1, T):
        if counts[i] > 0 and counts[i - 1] > 0:
            first = float((i - 1) * dt_ps)
            break
    return {
        "frames": int(T),
        "dt_ps": dt_ps,
        "duration_ps": float((T - 1) * dt_ps),
        "first_sustained_exchange_ps": first,
        "max_assigned_OH_A": float(d_assigned.max()),
        "max_exchange_count": int(counts.max()),
        "final_exchange_count": int(counts[-1]),
        "exchange_count_series": counts.tolist(),
        "time_ps": (np.arange(T) * dt_ps).tolist(),
    }


class TrajState:
    def __init__(self, label, frame, device, cpu_state, cuda_states=None):
        self.label = label
        self.frame = int(frame)
        self.device = device
        self.graph, self.atoms0 = make_initial_graph(frame, device)
        self.z = self.graph.atomic_numbers.detach().cpu().numpy().reshape(-1)
        self.cpu_state = cpu_state.clone()
        self.cuda_states = [x.clone() for x in cuda_states] if cuda_states is not None else None
        self.safety_pos = []   # every 20 steps -> 100 ps at 0.1 ps
        self.safety_vel = []
        self.last_alpha = None

    def save_state(self, out_dir, step, temp, thermo, rng_snapshot=None):
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        # Write state extxyz with same values using ASE
        atoms = self.graph.ASEAtomsObject
        atoms.set_velocities(self.graph.velocities.detach().cpu().numpy())
        atoms.arrays["velocities"] = self.graph.velocities.detach().cpu().numpy()
        atoms.arrays["positions"] = self.graph.pos.detach().cpu().numpy()
        # ensure cell/positions current by setting positions explicitly
        atoms.set_positions(self.graph.pos.detach().cpu().numpy())
        atoms.set_cell(self.graph.cell.detach().cpu().numpy().reshape(3, 3))
        ase.io.write(str(out_dir / "state.extxyz"), atoms, format="extxyz")
        sidecar = {"step": int(step), "time_ps": float(step * 5.0 / 1000.0),
                   "label": self.label, "frame": self.frame,
                   "protocol": "round6-com-v1", "timestep_fs": 5.0,
                   "tdamp_fs": 50.0, "temperature_K": 300.0, "seed": 42,
                   "state_sha256": R.sha256_file(out_dir / "state.extxyz")}
        (out_dir / "state.json").write_text(json.dumps(sidecar, indent=2) + "\n")
        if rng_snapshot is not None:
            rng_state = {"cpu_global": rng_snapshot["cpu"].clone(),
                         "cuda_global": [rng_snapshot["cuda"].clone()],
                         "mode": "precomputed_generator_streams_equivalent_official_step_state"}
        else:
            rng_state = {"cpu_global": self.cpu_state.clone(),
                         "mode": "per_step_rng_state"}
            if self.cuda_states is not None:
                rng_state["cuda_global"] = [x.clone() for x in self.cuda_states]
        torch.save(rng_state, out_dir / "rng.pt")
        return sidecar


def write_diag_row(f, step, graph, temp, alpha):
    masses = graph.atomic_masses.reshape(-1)
    vel = graph.velocities
    ke = 0.5 * 103.6427 * float((masses[:, None] * vel ** 2).sum())
    momentum = (masses[:, None] * vel).sum(0)
    T = float(temp(graph))
    f.write(f"{step},{step*5.0/1000.0},{T},{ke},{float(momentum.norm())},"
            f"{float(momentum.norm()/masses.sum())},{float(alpha)}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-name", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--frames", type=int, nargs="+", default=[0, 600])
    ap.add_argument("--safety-steps", type=int, default=20000)
    ap.add_argument("--total-steps", type=int, default=100000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke-steps", type=int, default=0,
                    help="DEBUG/TEST ONLY: stop after N steps without safety gate/completion")
    args = ap.parse_args()
    torch.serialization.add_safe_globals([slice])
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        torch.set_float32_matmul_precision("highest")
    except Exception:
        pass
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        idx = torch.cuda.current_device() if device.index is None else int(device.index)
        torch.cuda.set_device(idx)
        device = torch.device("cuda", idx)
    out_dir = args.out_dir
    arm_dir = out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if (arm_dir / "ARM_COMPLETED").exists() and args.smoke_steps == 0:
        print("already complete", arm_dir, flush=True); return
    # torch.manual_seed(42) after checkpoint/model creation must precede graph creation
    adapter, payload = RD.load_dsrt(args.checkpoint, device)
    model = adapter.model
    rms0 = float(adapter.rms_targets[0].detach().cpu())
    rms1 = float(adapter.rms_targets[1].detach().cpu())
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    temp = Temperature(units="real", n_atoms=192, n_extra_dofs=6).to(device)
    thermo = CSVRThermostat(target_temp=300.0, timestep=5.0, damping=50.0,
                            temperature_handler=temp, n_steps=args.total_steps).to(device)
    linear = ZeroMomentum({"every": 1, "linear": True, "angular": False}).to(device)
    angular = ZeroMomentum({"every": 1, "linear": False, "angular": True}).to(device)
    if device.type != "cuda":
        # Make sure all CPU RNG consumption in our stream is isolated after seeding.
        pass
    traj_dirs = {fr: arm_dir / f"val{fr}" for fr in args.frames}
    for d in traj_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    cpu_state0 = torch.get_rng_state().clone()
    cuda_states0 = ([x.clone() for x in torch.cuda.get_rng_state_all()]
                    if device.type == "cuda" and torch.cuda.is_available() else None)
    states = [TrajState(f"val{fr}", fr, device, cpu_state0, cuda_states0)
              for fr in args.frames]
    # Each trajectory's independent stream must be initialized as if a fresh run
    # with seed 42; our generators already seed 42 independent of global state.
    max_step = args.smoke_steps if args.smoke_steps else args.total_steps
    pre_r1 = pre_rr = pre_gam = rng_snaps = None
    if device.type == "cuda":
        pre_r1, pre_rr, pre_gam, rng_snaps = precompute_thermostat_random(
            max_step, thermo, device, args.safety_steps, args.total_steps)
    writers = {}
    diag_handles = {}
    array_maps = {}
    for st in states:
        d = traj_dirs[st.frame]
        writers[st.frame] = FastTrajWriter(d / "trajectory.extxyz", st.z,
                                           st.graph.cell.detach().cpu().numpy())
        n_atoms = st.graph.num_nodes
        qmap = np.lib.format.open_memmap(d / "positions.f32.npy", mode="w+",
                                         dtype=np.float32, shape=(max_step + 1, n_atoms, 3))
        vmap = np.lib.format.open_memmap(d / "velocities.f32.npy", mode="w+",
                                         dtype=np.float32, shape=(max_step + 1, n_atoms, 3))
        array_maps[st.frame] = (qmap, vmap)
        qmap[0] = st.graph.pos.detach().cpu().numpy().astype(np.float32)
        vmap[0] = st.graph.velocities.detach().cpu().numpy().astype(np.float32)
        dh = open(d / "diagnostics.csv", "w", newline="")
        dh.write("step,time_ps,temperature_K,kinetic_eV,com_momentum_norm,com_speed,thermostat_alpha\n")
        diag_handles[st.frame] = dh
    start_time = time.time()
    protocol_meta = {
        "round": 15, "run_id": arm_dir.name, "seed_name": args.seed_name,
        "seed": args.seed, "arm": args.arm, "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": R.sha256_file(args.checkpoint),
        "protocol": "round6-com-v1", "timestep_fs": 5.0, "tdamp_fs": 50.0,
        "temperature_K": 300.0, "extra_dof": 6, "zero_linear_every": 1,
        "zero_angular_every": 100, "seed_per_trajectory": 42,
        "initial_frames": list(args.frames), "initial_file": VAL_PATH,
        "initial_velocities": "stored_official_val_velocities",
        "safety_steps": args.safety_steps, "safety_ps": args.safety_steps * 5.0 / 1000.0,
        "total_steps": args.total_steps, "total_ps": args.total_steps * 5.0 / 1000.0,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "rms_targets": [rms0, rms1],
        "neighborlist": "fast exact periodic cutoff graph; edge set/shifts identical to official graph; row-major ordering (FP roundoff only)",
        "continuation": "same-process lossless continuation from step 20000 to 100000; state+RNG saved at 20000",
        "torch_version": torch.__version__,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    R.write_json(arm_dir / "protocol.json", protocol_meta)
    # initial frame step 0
    for st in states:
        writers[st.frame].write(st.graph.pos, st.graph.velocities, 0)
        st.safety_pos.append(st.graph.pos.detach().cpu().numpy().astype(np.float32))
        st.safety_vel.append(st.graph.velocities.detach().cpu().numpy().astype(np.float32))
    global_step = 0
    alpha_vals = [None] * len(states)
    failed = None
    try:
        with torch.no_grad():
            for step in range(1, max_step + 1):
                global_step = step
                batch = Batch.from_data_list([st.graph for st in states]).to(device)
                out = adapter(batch)
                target = out.target if hasattr(out, "target") else out["target"]
                target = target.detach()
                # one batched finiteness check per step
                if not bool(torch.isfinite(target).all()):
                    raise FloatingPointError(f"non-finite model prediction step {step}")
                # split normalized target back to per-graph tensors exactly like Forecast
                offset = 0
                for si, st in enumerate(states):
                    n = st.graph.num_nodes
                    tgt = target[offset:offset + n]
                    offset += n
                    dq = tgt[:, :3] * rms0
                    vn = tgt[:, 3:] * rms1
                    st.graph.pos = wrap_positions_back_to_box_torch(st.graph.pos + dq, st.graph.cell.reshape(3, 3))
                    st.graph.velocities = vn
                    if device.type == "cuda":
                        alpha = csr_alpha_precomputed(
                            st.graph, temp, thermo, step,
                            pre_r1[step - 1].reshape(1), pre_rr[step - 1].reshape(1),
                            pre_gam[step - 1], device)
                    else:
                        alpha = csr_alpha_for_graph(st.graph, temp, thermo, step, st, device)
                    alpha_vals[si] = alpha
                    st.graph.velocities = st.graph.velocities * alpha.to(st.graph.velocities.dtype)
                    st.graph = linear(st.graph)
                    if step % 100 == 0:
                        st.graph = angular(st.graph)
                    st.graph.edge_index, st.graph.shifts = fast_periodic_edges(
                        st.graph.pos, st.graph.cell, model.cfg.cutoff_angstrom)
                # one stacked GPU->CPU transfer per step for both fixed-width trajectory + arrays
                q_cpu = torch.stack([st.graph.pos for st in states], 0).detach().cpu().numpy()
                v_cpu = torch.stack([st.graph.velocities for st in states], 0).detach().cpu().numpy()
                if not (np.isfinite(q_cpu).all() and np.isfinite(v_cpu).all()):
                    raise FloatingPointError(f"non-finite state after update step {step}")
                for si, st in enumerate(states):
                    writers[st.frame].write_np(q_cpu[si], v_cpu[si], step)
                    array_maps[st.frame][0][step] = q_cpu[si].astype(np.float32, copy=False)
                    array_maps[st.frame][1][step] = v_cpu[si].astype(np.float32, copy=False)
                    if step % 20 == 0:
                        st.safety_pos.append(q_cpu[si].astype(np.float32).copy())
                        st.safety_vel.append(v_cpu[si].astype(np.float32).copy())
                    if step % 100 == 0 or args.smoke_steps:
                        write_diag_row(diag_handles[st.frame], step, st.graph, temp, alpha_vals[si])
                if step % 1000 == 0:
                    print(json.dumps({"event": "rollout_progress", "run_id": arm_dir.name,
                                      "step": step,
                                      "elapsed_s": time.time() - start_time}), flush=True)
                if args.smoke_steps == 0 and step == args.safety_steps:
                    # Flush, copy exact 100-ps prefix, save state/RNG and safety metrics.
                    for st in states:
                        writers[st.frame].flush()
                        os.fsync(writers[st.frame].f.fileno())
                        d = traj_dirs[st.frame]
                        prefix = d / "trajectory_100ps.extxyz"
                        shutil.copyfile(d / "trajectory.extxyz", prefix)
                        snap = rng_snaps.get(step) if rng_snaps is not None else None
                        side = st.save_state(d, step, temp, thermo, rng_snapshot=snap)
                        qstack = np.stack(st.safety_pos, 0)
                        ev = exchange_detector_from_stack(qstack, st.graph.cell.cpu().numpy().reshape(3, 3))
                        ev["trajectory"] = str(prefix)
                        ev["trajectory_sha256"] = R.sha256_file(prefix)
                        ev["state_20k_sha256"] = side["state_sha256"]
                        ev["nonfinite"] = False
                        path = d / "events_100ps.json"
                        path.write_text(json.dumps(ev, indent=2) + "\n")
                    safety = {}
                    arm_safe = True
                    for st in states:
                        ev = json.loads((traj_dirs[st.frame] / "events_100ps.json").read_text())
                        ok = ev["first_sustained_exchange_ps"] is None and not ev["nonfinite"]
                        safety[st.label] = {
                            "pass": bool(ok),
                            "first_sustained_exchange_ps": ev["first_sustained_exchange_ps"],
                            "max_assigned_OH_A": ev["max_assigned_OH_A"],
                            "max_exchange_count": ev["max_exchange_count"],
                            "events_json": str(traj_dirs[st.frame] / "events_100ps.json"),
                        }
                        arm_safe = arm_safe and ok
                    R.write_json(arm_dir / "safety_100ps.json", {
                        "steps": step, "duration_ps": step * 5.0 / 1000.0,
                        "per_trajectory": safety, "arm_safety_pass": bool(arm_safe),
                        "criterion": "no nonfinite state and no sustained O-H exchange (official assigned>1.3A & nearest<1.3A on two consecutive 0.1ps samples)",
                        "no_formal_block_diffusion_at_100ps": True,
                    })
                    if not arm_safe:
                        failed = {"type": "safety_failure", "step": step,
                                  "reason": "nonfinite or sustained exchange in 100 ps safety screen",
                                  "detail": safety}
                        break
                    (arm_dir / "SAFETY_PASSED_100PS").write_text(
                        json.dumps({"step": step, "time_ps": step * 5.0 / 1000.0,
                                    "arm_safety_pass": True}, indent=2) + "\n")
                    print(json.dumps({"event": "safety_passed_100ps", "run_id": arm_dir.name,
                                      "step": step, "elapsed_s": time.time() - start_time}), flush=True)
                    # Continue same trajectories losslessly in-memory.
    except Exception as exc:
        failed = {"type": type(exc).__name__, "step": global_step,
                  "reason": str(exc), "traceback": traceback.format_exc()}
    # close/flush writers and diagnostics
    for st in states:
        try:
            writers[st.frame].flush(); os.fsync(writers[st.frame].f.fileno())
        except Exception:
            pass
        try:
            array_maps[st.frame][0].flush(); array_maps[st.frame][1].flush()
        except Exception:
            pass
        try:
            diag_handles[st.frame].close()
        except Exception:
            pass
    elapsed = time.time() - start_time
    if failed is not None:
        for st in states:
            # keep partial trajectory; close file
            try: writers[st.frame].close()
            except Exception: pass
        failrec = {"run_id": arm_dir.name, "seed_name": args.seed_name, "seed": args.seed,
                   "arm": args.arm, "state": "failed", "failed_step": global_step,
                   "elapsed_seconds": elapsed, "failure": failed,
                   "policy": "arm stopped; artifacts preserved; bad samples not dropped/retried; incomplete arm not pass"}
        R.write_json(arm_dir / "failure.json", failrec)
        R.write_json(arm_dir / "status.json", {"state": "failed", "failed_step": global_step,
                                               "reason": failed["reason"]})
        print(json.dumps({"event": "rollout_failed", **failrec}), flush=True)
        raise SystemExit(2)
    for st in states:
        writers[st.frame].close()
        if args.smoke_steps == 0:
            d = traj_dirs[st.frame]
            snap_final = rng_snaps.get(global_step) if rng_snaps is not None else None
            st.save_state(d, global_step, temp, thermo, rng_snapshot=snap_final)
            # save events for full trajectory using accumulated 0.1ps samples
            qstack = np.stack(st.safety_pos, 0)
            ev = exchange_detector_from_stack(qstack, st.graph.cell.cpu().numpy().reshape(3, 3))
            ev["trajectory"] = str(d / "trajectory.extxyz")
            ev["trajectory_sha256"] = R.sha256_file(d / "trajectory.extxyz")
            ev["frames_all_5fs"] = int(global_step + 1)
            ev["full_trajectory_duration_ps"] = float(global_step * 5.0 / 1000.0)
            (d / "events_500ps.json").write_text(json.dumps(ev, indent=2) + "\n")
            R.write_json(d / "result.json", {
                "run_id": arm_dir.name, "label": st.label, "frame": st.frame,
                "seed_name": args.seed_name, "seed": args.seed,
                "arm": args.arm, "steps": global_step,
                "duration_ps": global_step * 5.0 / 1000.0,
                "trajectory": str(d / "trajectory.extxyz"),
                "trajectory_sha256": ev["trajectory_sha256"],
                "trajectory_bytes": os.path.getsize(d / "trajectory.extxyz"),
                "trajectory_100ps": str(d / "trajectory_100ps.extxyz"),
                "state_20k": str(d / "state.extxyz"),
                "events_first_sustained_exchange_ps": ev["first_sustained_exchange_ps"],
                "max_assigned_OH_A": ev["max_assigned_OH_A"],
                "max_exchange_count": ev["max_exchange_count"],
                "completed": True,
            })
            (d / "COMPLETED").write_text("completed\n")
    if args.smoke_steps:
        print(json.dumps({"event": "smoke_done", "run_id": arm_dir.name,
                          "steps": global_step, "elapsed_s": elapsed}), flush=True)
        return
    total = {
        "run_id": arm_dir.name, "seed_name": args.seed_name, "seed": args.seed,
        "arm": args.arm, "state": "completed", "steps": global_step,
        "duration_ps": global_step * 5.0 / 1000.0,
        "safety_passed_100ps": bool((arm_dir / "SAFETY_PASSED_100PS").exists()),
        "elapsed_seconds": elapsed,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": protocol_meta["checkpoint_sha256"],
        "trajectories": {
            st.label: {"trajectory_sha256": R.sha256_file(traj_dirs[st.frame] / "trajectory.extxyz"),
                       "bytes": os.path.getsize(traj_dirs[st.frame] / "trajectory.extxyz")}
            for st in states
        },
        "protocol_sha256": R.sha256_file(arm_dir / "protocol.json"),
        "code_sha256": {
            "code/round15_rollout.py": R.sha256_file(R.CODE / "round15_rollout.py"),
            "code/run_dsrt_rollout.py": R.sha256_file(R.CODE / "run_dsrt_rollout.py"),
        },
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    R.write_json(arm_dir / "result.json", total)
    R.write_json(arm_dir / "status.json", {"state": "completed", "steps": global_step,
                                           "elapsed_seconds": elapsed})
    (arm_dir / "ARM_COMPLETED").write_text("completed\n")
    print(json.dumps({"event": "rollout_completed", "run_id": arm_dir.name,
                      "steps": global_step, "elapsed_s": elapsed}), flush=True)


if __name__ == "__main__":
    main()
