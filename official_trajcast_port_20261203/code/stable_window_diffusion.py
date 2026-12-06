import json, sys
from pathlib import Path
import ase.io, numpy as np
sys.path.insert(0,'/data2/wyd/research/foundation_mlip_adaptation/experiments/official_trajcast_port_20261203/code')
from analysis_v2 import molecule_com, msd_fft, unwrap_trajectory, fit_diffusion

def load_segment(path, start, stop):
 q=[];v=[]
 for i,a in enumerate(ase.io.iread(str(path),index=f'{start}:{stop}',format='extxyz')):
  q.append(a.positions.astype(np.float64)); v.append(a.arrays['velocities'].astype(np.float64))
 return np.asarray(q),np.asarray(v),np.asarray(a.cell),np.asarray(a.get_atomic_numbers())

out={}
for label,path in [('val0','results/long_4p5_val0_500ps/trajectory.extxyz'),('val600','results/long_4p5_val600_500ps/trajectory.extxyz')]:
 q,v,cell,z=load_segment(path,4000,40000)  # 20-200 ps
 masses=np.where(z==1,1.008,15.999); mol=np.repeat(np.arange(len(z)//3),3)
 o=z==8
 oxy=unwrap_trajectory(q[:,o,:],cell).reshape(len(q),-1)
 com=unwrap_trajectory(molecule_com(q,masses,mol,cell),cell).reshape(len(q),-1)
 entry={'window_ps':[20,200],'n_frames':len(q)}
 for key,series in [('oxygen',oxy),('com',com)]:
  msd=msd_fft(series); fits=fit_diffusion(msd,5.0,[(10,100),(20,150),(50,150)])
  entry[key]={'fits':fits,'msd_at_ps':{str(x):float(msd[int(x*1000/5)]) for x in [5,10,20,50,100,150]}}
 out[label]=entry
Path('results/long_4p5_stable_window_diffusion.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
