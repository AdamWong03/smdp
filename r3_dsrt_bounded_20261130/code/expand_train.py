"""Build 5,000 additional genuine TRAIN transitions with tail coverage.

Uses only the existing TRAIN raw NVE trajectories (train_01..03). Every new
sample has a genuine 2.5 fs midpoint and 5 fs endpoint from stored 0.5 fs
reference frames. Existing 5,000 transitions are never removed or used as
validation/test data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from water_mid_data import PeriodicGraphBuilder, _graph

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_bounded_20261130'
BASE = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
DATA = Path('/data1/wyd/research/foundation_mlip_adaptation/data/'
            'smdp_reference_md_v1/water')
RAW = DATA / 'raw_nve'
TRAIN_H5 = DATA / 'transitions/5fs/train.h5'
CUTOFF = 6.0
FRAME_FS = 0.5
HORIZON = 10
MID = 5


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def frame_features(q, v, cell, order, masses):
    """Return per-frame tail statistics for a chunk (F, N, 3)."""
    qs = q[:, order].reshape(len(q), 64, 3, 3)
    vs = v[:, order].reshape(len(v), 64, 3, 3)
    ms = masses[order].reshape(64, 3)
    msum = ms.sum(1)
    com = (ms[None, :, :, None] * qs).sum(2) / msum[None, :, None]
    vcom = (ms[None, :, :, None] * vs).sum(2) / msum[None, :, None]
    rel = qs - com[:, :, None, :]
    vrel = vs - vcom[:, :, None, :]
    L = (ms[None, :, :, None]
         * np.cross(rel, vrel)).sum(2)
    eye = np.eye(3)
    r2 = (rel ** 2).sum(-1)
    inertia = ((ms[None, :, :, None, None]
                * (r2[:, :, :, None, None] * eye
                   - rel[:, :, :, :, None] * rel[:, :, :, None, :])).sum(2))
    omega = np.linalg.solve(inertia, L[..., None])[..., 0]
    # Reference order is O,H,H.
    o, h1, h2 = 0, 1, 2
    roh1 = np.linalg.norm(qs[:, :, h1] - qs[:, :, o], axis=-1)
    roh2 = np.linalg.norm(qs[:, :, h2] - qs[:, :, o], axis=-1)
    u1 = (qs[:, :, h1] - qs[:, :, o]) / roh1[..., None]
    u2 = (qs[:, :, h2] - qs[:, :, o]) / roh2[..., None]
    cosang = (u1 * u2).sum(-1).clip(-1, 1)
    angle = np.degrees(np.arccos(cosang))
    rv1 = np.abs((u1 * (vs[:, :, h1] - vs[:, :, o])).sum(-1))
    rv2 = np.abs((u2 * (vs[:, :, h2] - vs[:, :, o])).sum(-1))
    speed = np.linalg.norm(v, axis=-1).max(1)
    com_speed = np.linalg.norm(vcom, axis=-1).max(1)
    rot_speed = np.linalg.norm(omega, axis=-1).max(1)
    bond_dev = np.maximum(np.abs(roh1 - 1.012), np.abs(roh2 - 1.012)).max(1)
    angle_dev = np.abs(angle - 113.24).max(1)
    radial_vel = np.maximum(rv1, rv2).max(1)
    return np.stack([speed, com_speed, rot_speed, bond_dev,
                     angle_dev, radial_vel], -1)


def feature_table(path, order, masses):
    with h5py.File(path) as h:
        q = np.asarray(h['positions_unwrapped_A'], dtype=np.float64)
        v = np.asarray(h['velocities_A_per_fs'], dtype=np.float64)
    feats = []
    for i in range(0, len(q), 2000):
        feats.append(frame_features(q[i:i + 2000], v[i:i + 2000],
                                    None, order, masses))
    return np.concatenate(feats, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path,
                        default=EXP / 'data/train_extra.pt')
    parser.add_argument('--manifest', type=Path,
                        default=EXP / 'data/train_extra_manifest.json')
    parser.add_argument('--report', type=Path,
                        default=EXP / 'data/coverage_report.json')
    parser.add_argument('--tail-fraction', type=float, default=0.5)
    parser.add_argument('--min-gap', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261130)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    with h5py.File(TRAIN_H5) as h:
        existing_traj = np.asarray(h['source_trajectory'][:], dtype=np.int64)
        existing_frame = np.asarray(h['source_frame'][:], dtype=np.int64)
        z = np.asarray(h['atomic_numbers'][:], dtype=np.int64)
        masses = np.asarray(h['masses_u'][:], dtype=np.float64)
    # Atom order is already molecule-grouped O,H,H in the reference files.
    with h5py.File(RAW / 'train_01/trajectory.h5') as h:
        mol = np.asarray(h['molecule_ids'][:], dtype=np.int64)
    order = np.argsort(mol, kind='stable')
    for m in range(1, 65):
        ids = order[mol[order] == m]
        if len(ids) != 3 or z[ids].tolist() != [8, 1, 1]:
            raise RuntimeError('unexpected water atom ordering')
    paths = [RAW / f'train_{i:02d}/trajectory.h5' for i in [1, 2, 3]]
    hashes = {str(p): sha256(p) for p in paths}
    feats = [feature_table(p, order, masses) for p in paths]
    all_feats = np.concatenate(feats, 0)
    mean = all_feats.mean(0)
    std = all_feats.std(0)
    std = np.where(std < 1e-12, 1.0, std)
    zfeat = (all_feats - mean) / std
    score = np.abs(zfeat).max(1)
    score_split = np.split(score, np.cumsum([len(f) for f in feats])[:-1])
    threshold = np.quantile(score, 0.80)
    n_total = 5000
    n_tail = int(round(n_total * args.tail_fraction))
    n_ordinary = n_total - n_tail
    selected = []
    # Distribute across trajectories and ten equal time blocks.
    traj_targets = [n_total // 3] * 3
    traj_targets[2] += n_total - sum(traj_targets)
    tail_targets = [n_tail // 3] * 3
    tail_targets[2] += n_tail - sum(tail_targets)
    for ti, path in enumerate(paths):
        existing = set(existing_frame[existing_traj == ti].tolist())
        n_frames = len(feats[ti])
        block_edges = np.linspace(0, n_frames, 11, dtype=int)
        tgt_tail = tail_targets[ti]
        tgt_ord = traj_targets[ti] - tgt_tail
        # per-block quotas
        tail_quota = [tgt_tail // 10] * 10
        tail_quota[-1] += tgt_tail - sum(tail_quota)
        ord_quota = [tgt_ord // 10] * 10
        ord_quota[-1] += tgt_ord - sum(ord_quota)
        chosen_traj = []
        for bi in range(10):
            lo, hi = block_edges[bi], block_edges[bi + 1]
            block = np.arange(lo, hi)
            block = block[block < n_frames - HORIZON]
            score_t = score_split[ti]
            tail_pool = block[score_t[block] >= threshold]
            ord_pool = block[score_t[block] < threshold]
            rng.shuffle(tail_pool); rng.shuffle(ord_pool)
            def pick(pool, quota, reason):
                picked = []
                # first pass with nominal gap; relax only if necessary
                for gap in (args.min_gap, args.min_gap // 2, 5):
                    for f in pool:
                        if len(picked) >= quota:
                            break
                        if int(f) in existing:
                            continue
                        if any(abs(int(f) - int(x)) < gap for x in chosen_traj):
                            continue
                        if any(abs(int(f) - int(x)) < gap for x in picked):
                            continue
                        picked.append(int(f))
                        selected.append(dict(
                            trajectory=ti, frame=int(f), reason=reason,
                            time_fs=float(f) * FRAME_FS,
                            block=int(bi), tail_score=float(score_split[ti][f])))
                    if len(picked) >= quota:
                        break
                return picked
            got_tail = pick(tail_pool, tail_quota[bi], 'tail')
            chosen_traj.extend(got_tail)
            got_ord = pick(ord_pool, ord_quota[bi], 'ordinary')
            chosen_traj.extend(got_ord)
            print(f'traj {ti} block {bi}: tail {len(got_tail)}/{tail_quota[bi]} '
                  f'ord {len(got_ord)}/{ord_quota[bi]}', flush=True)
        print('trajectory', ti, 'selected', len(chosen_traj), flush=True)
    # Deduplicate and build graphs.
    unique = {}
    for row in selected:
        unique[(row['trajectory'], row['frame'])] = row
    selected = list(unique.values())
    selected = selected[:n_total]
    builder = PeriodicGraphBuilder(CUTOFF)
    graphs = []
    records = []
    for row in selected:
        p = paths[row['trajectory']]
        with h5py.File(p) as h:
            f = row['frame']
            q0 = np.asarray(h['positions_unwrapped_A'][f], dtype=np.float64)
            qm = np.asarray(h['positions_unwrapped_A'][f + MID], dtype=np.float64)
            qh = np.asarray(h['positions_unwrapped_A'][f + HORIZON], dtype=np.float64)
            v0 = np.asarray(h['velocities_A_per_fs'][f], dtype=np.float64)
            vm = np.asarray(h['velocities_A_per_fs'][f + MID], dtype=np.float64)
            vh = np.asarray(h['velocities_A_per_fs'][f + HORIZON], dtype=np.float64)
            cell = np.asarray(h['cell_A'][f], dtype=np.float64)
        graphs.append(_graph(q0, v0, qh - q0, vh, qm - q0, vm,
                             cell, z, masses, builder))
        row = dict(row, source_path=str(p), cell=cell.tolist(),
                   q0_hash=hashlib.sha256(q0.astype(np.float32).tobytes()).hexdigest()[:16])
        records.append(row)
    torch.save(graphs, args.out)
    manifest = dict(
        generated=__import__('datetime').datetime.now(
            __import__('datetime').timezone.utc).isoformat(),
        source_trajectories=[str(p) for p in paths],
        source_sha256=hashes,
        n_existing=5000, n_new=len(graphs),
        tail_fraction=args.tail_fraction,
        tail_threshold=float(threshold),
        min_gap_frames=args.min_gap,
        frame_fs=FRAME_FS, horizon_fs=5.0, midpoint_fs=2.5,
        feature_names=['max_atomic_speed', 'max_com_speed',
                       'max_rot_speed', 'max_OH_bond_dev',
                       'max_HOH_angle_dev', 'max_OH_radial_vel'],
        feature_mean=mean.tolist(), feature_std=std.tolist(),
        records=records)
    args.manifest.write_text(json.dumps(manifest, indent=2) + '\n')
    report = dict(
        n_existing=5000, n_new=len(graphs),
        n_tail=sum(r['reason'] == 'tail' for r in records),
        n_ordinary=sum(r['reason'] == 'ordinary' for r in records),
        per_trajectory={str(i): sum(r['trajectory'] == i for r in records)
                        for i in range(3)},
        min_frame_gap=min(abs(records[i]['frame'] - records[j]['frame'])
                          for i in range(len(records))
                          for j in range(i + 1, len(records))
                          if records[i]['trajectory'] == records[j]['trajectory'])
        if len(records) > 1 else None,
        feature_mean=mean.tolist(), feature_std=std.tolist(),
        tail_threshold=float(threshold),
        source_sha256=hashes)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print('wrote', args.out, len(graphs), 'graphs')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
