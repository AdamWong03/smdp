import json, numpy as np
from pathlib import Path

out={}
for label,path in [('val0','results/long_4p5_val0_500ps/analysis_v2.json'),('val600','results/long_4p5_val600_500ps/analysis_v2.json')]:
 d=json.loads(Path(path).read_text())
 entry={}
 for key in ['oxygen_msd','com_msd']:
  t=np.array(d[key]['time_ps']); y=np.array(d[key]['msd_A2'])
  fits=[]
  for a,b in [(20,150),(50,150),(100,200),(20,200),(50,200)]:
   m=(t>=a)&(t<=b)
   s,i=np.polyfit(t[m],y[m],1)
   pred=s*t[m]+i; ss=np.sum((y[m]-pred)**2); tot=np.sum((y[m]-y[m].mean())**2)
   fits.append({'start_ps':a,'stop_ps':b,'D_A2_per_ps':float(s/6),'intercept_A2':float(i),'r2':float(1-ss/tot)})
  blocks=d[key]['blocks']
  vals=np.array(blocks['D_values_A2_per_ps'])
  entry[key]={'fits':fits,'block_D_values':vals.tolist(),
              'first4_block_D_median':float(np.median(vals[:4])) if len(vals)>=4 else None,
              'msd_at_ps':{str(x):float(y[np.argmin(abs(t-x))]) for x in [10,50,100,200,400]}}
 onset=None
 for b in d['blocks']:
  if b['translation_eV']>3.0 or b['rdf_rmse']['O-O']>0.08:
   onset={'start_ps':b['start_ps'],'stop_ps':b['stop_ps'],
          'translation_eV':b['translation_eV'],'rdf_OO':b['rdf_rmse']['O-O']}
   break
 entry['failure_onset']=onset
 entry['temperature']={k:d['temperature_K'][k] for k in ['production_mean','production_std']}
 entry['rdf_rmse']=d['rdf']['rmse']
 out[label]=entry
Path('results/long_4p5_stable_diffusion.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
