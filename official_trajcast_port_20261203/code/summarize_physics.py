import json, numpy as np
from pathlib import Path

def load(path):
    return json.loads(Path(path).read_text())

def rdf_rmse(d, pair):
    r=np.array(d['rdf'][pair]['r_A']); g=np.array(d['rdf'][pair]['g'])
    rr=np.array(d['reference']['rdf'][pair]['r_A']); rg=np.array(d['reference']['rdf'][pair]['g'])
    mask=(r>1.2)&(r<8); return float(np.sqrt(np.mean((g[mask]-np.interp(r,rr,rg)[mask])**2)))

def entry(path):
    d=load(path)
    return {
        'temperature_K': {k: d['temperature_K'][k] for k in ['production_mean','production_std','production_min','production_max']},
        'kinetic_partition_eV': d['kinetic_partition_eV'],
        'geometry': d['geometry'],
        'rdf_rmse': {p: rdf_rmse(d,p) for p in ['O-O','O-H','H-H']},
        'diffusion_fit': d['diffusion']['fit'],
    }

out={
 'published_nvt_seed42': entry('results/published_nvt_10ps/analysis.json'),
 'published_nvt_seed43': entry('results/published_nvt_10ps_seed43/analysis.json'),
 'dsrt_nvt_seed42': entry('results/dsrt_nvt_10ps/analysis.json'),
 'dsrt_nvt_seed43': entry('results/dsrt_nvt_10ps_seed43/analysis.json'),
 'published_nve_seed42': entry('results/published_nve_10ps/analysis.json'),
 'dsrt_nve_seed42': entry('results/dsrt_nve_10ps/analysis.json'),
}
for model in ['published','dsrt']:
    for pair in ['O-O','O-H','H-H']:
        out[f'{model}_nvt_two_seed_mean_rdf_rmse_{pair}']=float(np.mean([
            out[f'{model}_nvt_seed{s}']['rdf_rmse'][pair] for s in [42,43]]))
Path('results/physical_comparison.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if 'two_seed' in k},indent=2))
