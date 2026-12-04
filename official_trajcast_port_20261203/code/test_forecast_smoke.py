import sys, warnings, torch
warnings.filterwarnings('ignore')
torch.serialization.add_safe_globals([slice])
_orig=torch.load
def _load(*a,**k):
    k.setdefault('weights_only',False); return _orig(*a,**k)
torch.load=_load
sys.path.insert(0,'/data1/wyd/research/foundation_mlip_adaptation/upstream/trajcast-c52f107')
import ase.io
from trajcast.model.models import EfficientTrajCastModel
from trajcast.model.forecast import Forecast

cp='/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/published_checkpoint.pt'
p=torch.load(cp,map_location='cpu',weights_only=False)
cfg=dict(p['resolved_native_model_config']); cfg['avg_num_neighbors']=float(p['model']['avg_num_neighbors'])
model=EfficientTrajCastModel(config=cfg,rms_targets=p['rms_targets'],mean_targets=[0.,0.])
model.load_state_dict(p['model'])
atoms=ase.io.read('/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/dataset/water_test.extxyz',index=0,format='extxyz')
protocol={
 'units':'real','run':20,'temperature':300.0,'extra_dof':6,'timestep':5.0,
 'configuration':atoms,'model_type':'EfficientTrajCastModel','model':model,
 'thermostat':{'Tdamp':50.0},
 'write':{'filename':'/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203/results/smoke_nvt.extxyz','every':1},
 'device':'cuda','seed':42,
 'set_momenta':{'linear':torch.zeros(3,device='cuda'),'angular':torch.tensor([],device='cuda')},
 'zero_momentum':{'every':100,'linear':False,'angular':True},
}
f=Forecast(protocol=protocol)
print('start temp',f.temp(f.start_graph))
f.generate_trajectory()
print('done')
