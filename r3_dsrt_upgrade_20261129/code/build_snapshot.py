"""Rebuild the DSRT experiment snapshot (text evidence + large-artifact index).

Copies only small, reviewable artifacts into the local snapshot repository.
Checkpoints, datasets, and trajectory HDF5 files are referenced with hashes.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_upgrade_20261129'
SNAP = ROOT / 'reproducibility/snapshot_20261127/r3_dsrt_upgrade_20261129'

DOCS = [
    'DATA_PROVENANCE.md', 'DSRT_UPGRADE_DESIGN.md', 'GO_NO_GO.md',
    'IMPLEMENTATION.md', 'REFERENCE_POTENTIAL_PROVENANCE.md',
    'RESULTS.md', 'SCREEN_PROTOCOL.md', 'TESTS.md',
    'CONTINUATION_RESULTS.md', 'ENGINEERING_FIXES.md',
    'DYNAMIC_KERNEL_STABILITY.md',
]
CODE = [
    'benchmark_checkpoint.py', 'benchmark_initial.py', 'dsrt_upgrade.py',
    'prepare_data.py', 'rollout_dsrt.py', 'train_dsrt.py',
    'water_mid_data.py', 'diagnose_dynamic_kernel.py',
    'evaluate_short_horizon.py', 'build_snapshot.py',
]
BENCHMARKS = ['initial.json', 'smoke.json', 'control_final.json',
              'dynamic_final.json', 'control_30k.json', 'dynamic_30k.json',
              'control_35k.json', 'dynamic_35k.json',
              'control_40k.json', 'dynamic_40k.json',
              'control_45k.json', 'dynamic_45k.json',
              'control_50k.json', 'dynamic_50k.json',
              'short_horizon_control_25k.json',
              'short_horizon_dynamic_25k.json',
              'short_horizon_control_50k.json',
              'short_horizon_dynamic_50k.json']
TESTS = ['results.json', 'periodic_distance.json',
         'test_periodic_distance.py', 'validate_upgrade.py']
TRAIN_TEXT = ['history.jsonl', 'history_25k.jsonl', 'status.json',
              'status_25k.json', 'train.log', 'continuation.log']
SCREEN_FILES = ['rollout.log', 'analysis.log', 'trajectory.summary.json']


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def copy_file(src: Path, rel: str, files: dict):
    if not src.exists():
        return
    dst = SNAP / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    files[rel] = dict(size_bytes=dst.stat().st_size, sha256=sha256(dst))


def main():
    if SNAP.exists():
        shutil.rmtree(SNAP)
    SNAP.mkdir(parents=True)
    files = {}
    for name in DOCS:
        copy_file(EXP / name, name, files)
    for name in CODE:
        copy_file(EXP / 'code' / name, f'code/{name}', files)
    for name in BENCHMARKS:
        copy_file(EXP / 'benchmark' / name, f'benchmark/{name}', files)
    copy_file(EXP / 'data/scales.json', 'data/scales.json', files)
    for name in TESTS:
        copy_file(EXP / 'tests' / name, f'tests/{name}', files)
    for name in TRAIN_TEXT:
        for run in ['random_dynamic', 'random_control']:
            copy_file(EXP / 'training' / run / name,
                      f'training/{run}/{name}', files)
    for screen in sorted((EXP / 'screens').iterdir()):
        if not screen.is_dir():
            continue
        for name in SCREEN_FILES:
            copy_file(screen / name, f'screens/{screen.name}/{name}', files)
        analysis = screen / 'analysis'
        if analysis.is_dir():
            for p in sorted(analysis.glob('*.json')):
                copy_file(p, f'screens/{screen.name}/analysis/{p.name}', files)
    for p in sorted((EXP / 'diagnosis').glob('*.json')):
        copy_file(p, f'diagnosis/{p.name}', files)
    copy_file(EXP / 'SOURCE_MANIFEST.json', 'SOURCE_MANIFEST.json', files)

    large = dict(experiment=EXP.name, created=datetime.now(
        timezone.utc).isoformat(), checkpoints={}, trajectories={},
        data={}, diagnosis={})
    for run in ['random_dynamic', 'random_control']:
        entries = {}
        for p in sorted((EXP / 'training' / run).glob('*.pt')):
            entries[p.name] = dict(path=str(p), size_bytes=p.stat().st_size,
                                   sha256=sha256(p))
        large['checkpoints'][run] = entries
    for p in sorted((EXP / 'screens').glob('*/trajectory.h5')):
        rel = str(p.relative_to(EXP))
        large['trajectories'][rel] = dict(
            path=str(p), size_bytes=p.stat().st_size, sha256=sha256(p),
            summary=str(p.with_name('trajectory.summary.json')))
    for split in ['train', 'val', 'test']:
        p = EXP / 'data' / f'{split}.pt'
        if p.exists():
            large['data'][split] = dict(path=str(p),
                                        size_bytes=p.stat().st_size,
                                        sha256=sha256(p))
    for p in sorted((EXP / 'diagnosis').glob('*.json')):
        large['diagnosis'][p.name] = dict(
            path=str(p), size_bytes=p.stat().st_size, sha256=sha256(p))

    (SNAP / 'LARGE_ARTIFACTS.json').write_text(
        json.dumps(large, indent=2) + '\n')
    files['LARGE_ARTIFACTS.json'] = dict(
        size_bytes=(SNAP / 'LARGE_ARTIFACTS.json').stat().st_size,
        sha256=sha256(SNAP / 'LARGE_ARTIFACTS.json'))
    manifest = dict(experiment=EXP.name, date='2026-11-30', files=files)
    (SNAP / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    lines = [f"{item['sha256']}  ./{rel}" for rel, item in files.items()]
    lines.append(f"{sha256(SNAP / 'MANIFEST.json')}  ./MANIFEST.json")
    (SNAP / 'CHECKSUMS.sha256').write_text('\n'.join(lines) + '\n')
    print(f'copied {len(files)} files')
    print(f"checkpoints indexed: {sum(len(v) for v in large['checkpoints'].values())}")
    print(f"trajectories indexed: {len(large['trajectories'])}")


if __name__ == '__main__':
    main()
