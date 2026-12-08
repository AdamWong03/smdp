"""Correct historical per-component MSD/D JSON to 3D totals (factor 3)."""
import json
from pathlib import Path
BASE=Path('.')

def scale_fit(f):
    for k in ['slope_A2_per_ps','D_A2_per_ps','intercept_A2']:
        if k in f: f[k]*=3.0

def scale_analysis(path):
    d=json.loads(path.read_text())
    if d.get('msd_definition')=='3D total': return False
    for key in ['oxygen_msd','com_msd']:
        if key not in d: continue
        x=d[key]
        if 'msd_A2' in x: x['msd_A2']=[3.0*v for v in x['msd_A2']]
        for f in x.get('fits',[]): scale_fit(f)
        blocks = x.get('blocks')
        if isinstance(blocks, dict):
            for k in ['D_mean_A2_per_ps','D_std_A2_per_ps']:
                if k in blocks and blocks[k] is not None: blocks[k]*=3.0
            if 'D_values_A2_per_ps' in blocks:
                blocks['D_values_A2_per_ps']=[3.0*v for v in blocks['D_values_A2_per_ps']]
        elif isinstance(blocks, list):
            for b in blocks:
                if not isinstance(b, dict): continue
                for k in ['D_mean_A2_per_ps','D_std_A2_per_ps']:
                    if k in b and b[k] is not None: b[k]*=3.0
                if 'D_values_A2_per_ps' in b:
                    b['D_values_A2_per_ps']=[3.0*v for v in b['D_values_A2_per_ps']]
    d['msd_definition']='3D total'
    d['msd_correction']='per-component values multiplied by 3 to form the 3D mean squared displacement'
    path.write_text(json.dumps(d)+'\n')
    return True

def scale_stable(path):
    d=json.loads(path.read_text())
    if d.get('msd_definition')=='3D total': return False
    for entry in d.values():
        if not isinstance(entry,dict): continue
        for key in ['oxygen','com','oxygen_msd','com_msd']:
            if key not in entry: continue
            for f in entry[key].get('fits',[]): scale_fit(f)
            if 'msd_at_ps' in entry[key]:
                entry[key]['msd_at_ps']={k:3.0*v for k,v in entry[key]['msd_at_ps'].items()}
            if 'block_D_values' in entry[key]:
                entry[key]['block_D_values']=[3.0*v for v in entry[key]['block_D_values']]
            if 'first4_block_D_median' in entry[key] and entry[key]['first4_block_D_median'] is not None:
                entry[key]['first4_block_D_median']*=3.0
    d['msd_definition']='3D total'
    path.write_text(json.dumps(d)+'\n')
    return True

changed=[]
paths=[
 'results/dsrt_nvt_10ps/analysis_v2.json','results/dsrt_nve_10ps/analysis_v2.json',
 'results/dsrt6A_nvt_10ps/analysis_v2.json','results/dsrt6A_nve_10ps/analysis_v2.json',
 'results/published_nve_10ps_v2/analysis_v2.json',
 'results/dsrt4p5_nvt_100ps/analysis_v2.json','results/dsrt6A_nvt_100ps/analysis_v2.json',
 'results/dsrt6A_mass_nvt_10ps/analysis_v2.json','results/dsrt6A_mass_nve_10ps/analysis_v2.json',
 'results/dsrt6A_mass_nvt_100ps/analysis_v2.json',
 'results/long_4p5_val0_500ps/analysis_v2.json','results/long_4p5_val600_500ps/analysis_v2.json',
 'results/long_published_val0_500ps/analysis_v2.json',
 'results/long_6A_mass_val0_500ps/analysis_v2.json','results/long_6A_mass_val600_500ps/analysis_v2.json',
 'results/long_6A_mass_val0_2p5ns/analysis_part1_1p43ns.json',
 'results/long_6A_mass_val0_2p5ns/analysis_continuation2.json',
]
for p in paths:
    path=Path(p)
    if path.exists() and scale_analysis(path): changed.append(p)
for p in ['results/long_4p5_stable_diffusion.json','results/long_4p5_stable_window_diffusion.json']:
    path=Path(p)
    if path.exists() and scale_stable(path): changed.append(p)
print('corrected',len(changed)); print('\n'.join(changed))
