"""Build the bounded-DSRT snapshot (text evidence + large-artifact index)."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/data2/wyd/research/foundation_mlip_adaptation')
EXP = ROOT / 'experiments/r3_dsrt_bounded_20261130'
SNAP = ROOT / 'reproducibility/snapshot_20261127/r3_dsrt_bounded_20261130'

DOCS = ['BOUNDED_DSRT_DESIGN.md', 'TRAIN_CALIBRATION.md', 'DATA_PROVENANCE.md',
        'AUGMENTATION_VERIFICATION.md', 'RESULTS.md', 'GO_NO_GO.md',
        'SOURCE_DIFF.patch']
CODE = ['bounded_dsrt.py', 'calibrate_bounded.py', 'expand_train.py',
        'reverse_augment.py', 'train_bounded.py', 'rollout_bounded.py',
        'benchmark_bounded.py', 'replay_failures.py',
        'build_snapshot_bounded.py', 'water_mid_data.py']
DATA = ['train_calibration.json', 'coverage_report.json',
        'reverse_verification.json', 'train_extra_manifest.json']
TRAIN = ['history.jsonl', 'status.json', 'dynamic_bounded.log',
         'control_bounded.log']


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def copy(src: Path, rel: str, files: dict):
    if not src.exists():
        return
    dst = SNAP / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    files[rel] = dict(size_bytes=dst.stat().st_size, sha256=sha(dst))


def main():
    if SNAP.exists():
        shutil.rmtree(SNAP)
    SNAP.mkdir(parents=True)
    files = {}
    for name in DOCS:
        copy(EXP / name, name, files)
    for name in CODE:
        copy(EXP / 'code' / name, f'code/{name}', files)
    for name in DATA:
        copy(EXP / 'data' / name, f'data/{name}', files)
    for name in ['results.json', 'verify_bounded.py']:
        copy(EXP / 'tests' / name, f'tests/{name}', files)
    for p in sorted((EXP / 'tests/lammps_reverse').glob('*')):
        if p.name == 'states.npz':
            continue
        copy(p, f'tests/lammps_reverse/{p.name}', files)
    for p in sorted((EXP / 'benchmark').glob('*bounded*.json')):
        copy(p, f'benchmark/{p.name}', files)
    for screen in sorted((EXP / 'screens').iterdir()):
        if not screen.is_dir():
            continue
        for name in ['rollout.log', 'analysis.log', 'trajectory.summary.json']:
            copy(screen / name, f'screens/{screen.name}/{name}', files)
        analysis = screen / 'analysis'
        if analysis.is_dir():
            for p in sorted(analysis.glob('*.json')):
                copy(p, f'screens/{screen.name}/analysis/{p.name}', files)
    for run in ['dynamic_bounded', 'control_bounded']:
        for name in TRAIN:
            copy(EXP / 'training' / run / name,
                 f'training/{run}/{name}', files)
    for p in sorted((EXP / 'diagnosis').glob('*.json')):
        copy(p, f'diagnosis/{p.name}', files)

    large = dict(experiment=EXP.name, created=datetime.now(
        timezone.utc).isoformat(), checkpoints={}, data={},
        trajectories={}, tests={})
    for run in ['dynamic_bounded', 'control_bounded']:
        entries = {}
        for p in sorted((EXP / 'training' / run).glob('*.pt')):
            entries[p.name] = dict(path=str(p), size_bytes=p.stat().st_size,
                                   sha256=sha(p))
        large['checkpoints'][run] = entries
    for p in [EXP / 'data/train_extra.pt', EXP / 'data/val_reverse.pt']:
        if p.exists():
            large['data'][p.name] = dict(path=str(p),
                                         size_bytes=p.stat().st_size,
                                         sha256=sha(p))
    for p in sorted((EXP / 'screens').glob('*/trajectory.h5')):
        large['trajectories'][str(p.relative_to(EXP))] = dict(
            path=str(p), size_bytes=p.stat().st_size, sha256=sha(p),
            summary=str(p.with_name('trajectory.summary.json')))
    for p in [EXP / 'tests/lammps_reverse/states.npz']:
        if p.exists():
            large['tests'][p.name] = dict(path=str(p),
                                          size_bytes=p.stat().st_size,
                                          sha256=sha(p))
    (SNAP / 'LARGE_ARTIFACTS.json').write_text(
        json.dumps(large, indent=2) + '\n')
    files['LARGE_ARTIFACTS.json'] = dict(
        size_bytes=(SNAP / 'LARGE_ARTIFACTS.json').stat().st_size,
        sha256=sha(SNAP / 'LARGE_ARTIFACTS.json'))
    manifest = dict(experiment=EXP.name, date='2026-12-01', files=files)
    (SNAP / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n')
    lines = [f"{item['sha256']}  ./{rel}" for rel, item in files.items()]
    lines.append(f"{sha(SNAP / 'MANIFEST.json')}  ./MANIFEST.json")
    (SNAP / 'CHECKSUMS.sha256').write_text('\n'.join(lines) + '\n')
    print('copied', len(files), 'files')
    print('checkpoints', sum(len(v) for v in large['checkpoints'].values()),
          'trajectories', len(large['trajectories']))


if __name__ == '__main__':
    main()
