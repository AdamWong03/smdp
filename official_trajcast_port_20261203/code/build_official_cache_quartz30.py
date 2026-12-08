import sys, time
from pathlib import Path
import torch
torch.serialization.add_safe_globals([slice])
_orig = torch.load
def _load(*a, **k):
    k.setdefault('weights_only', False)
    return _orig(*a, **k)
torch.load = _load
torch.set_default_dtype(torch.float64)
sys.path.insert(0, '/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107')
from trajcast.data.dataset import AtomicGraphDataset
root = Path('/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203/cache_quartz30')
for name, files in [('quartz_train', ['train.extxyz']), ('quartz_val', ['val.extxyz']), ('quartz_test', ['test.extxyz'])]:
    target = root / f'{name};P:64.pt'
    if target.exists():
        print('exists', target, target.stat().st_size, flush=True); continue
    t = time.time()
    ds = AtomicGraphDataset(root=str(root), name=name, cutoff_radius=4.5, files=files, atom_type_mapper={8:0,14:1})
    print(name, len(ds), 'elapsed', time.time()-t, 'cache', target.stat().st_size, flush=True)
