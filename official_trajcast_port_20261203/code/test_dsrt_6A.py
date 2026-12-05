import sys, time, torch
torch.serialization.add_safe_globals([slice])
_orig=torch.load
def _load(*a,**k):
    k.setdefault('weights_only',False); return _orig(*a,**k)
torch.load=_load
sys.path.insert(0,'/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107')
sys.path.insert(0,'/data2/wyd/research/foundation_mlip_adaptation/code/h1h2')
from torch_geometric.loader import DataLoader
from trajcast.data.dataset import AtomicGraphDataset
from relational_transition import RelationalTransition, endpoint_objective
root='/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset'
torch.set_default_dtype(torch.float64)
ds=AtomicGraphDataset(root=root,name='water_test',cutoff_radius=6.0,files='water_test.extxyz')
graphs=[ds[i].clone().apply(lambda x: x.float() if x.is_floating_point() else x) for i in range(8)]
dl=DataLoader(graphs,batch_size=8,shuffle=False)
torch.set_default_dtype(torch.float32)
cfg=dict(scalar_channels=192,vector_channels=48,edge_channels=96,radial_channels=16,
         cutoff_angstrom=6.0,horizon_fs=5.0,proposal_layers=2,refinement_layers=2,
         velocity_scale=0.01,block_type='geometry_gated')
model=RelationalTransition(cfg,rms_targets=(0.0575424888467746,0.013043715008686495)).cuda()
opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=0.,amsgrad=True)
print('params',sum(p.numel() for p in model.parameters()))
for i in range(8):
 b=graphs[0:8]; b=DataLoader(b,batch_size=8).dataset
 b=next(iter(DataLoader(graphs,batch_size=8)))
 b=b.cuda(); torch.cuda.reset_peak_memory_stats(); t=time.time()
 out=model(b); loss,pieces=endpoint_objective(model,out,b.displacements,b.update_velocities,proposal_weight=.02)
 loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); torch.cuda.synchronize()
 print(i,'time',time.time()-t,'loss',loss.item(),'edges',b.num_edges,'peakGB',torch.cuda.max_memory_allocated()/1e9)
