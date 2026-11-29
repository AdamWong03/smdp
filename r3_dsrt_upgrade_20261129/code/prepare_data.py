"""Build and cache the 6 A water graphs with genuine 2.5 fs midpoint labels."""
from __future__ import annotations
import json, time
from pathlib import Path
import torch
from water_mid_data import load_split, relation_stats, save_graphs

ROOT = Path(__file__).resolve().parents[1]
out = {}
for split in ('train', 'val', 'test'):
    start = time.time()
    graphs, scales = load_split(split)
    save_graphs(graphs, ROOT / 'data' / f'{split}.pt')
    out[split] = scales
    print(split, len(graphs), scales, f'{time.time()-start:.1f}s', flush=True)
train, _ = load_split('train', max_samples=256)
stats = relation_stats(train, max_graphs=256)
out['relation_stats'] = stats
(ROOT / 'data' / 'scales.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out, indent=2))
