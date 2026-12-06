import json
from pathlib import Path
E={
 'published': {'metrics':'results/endpoint_metrics_published.json','timing_key':'official','training_h':None,'cutoff':6.0},
 'dsrt4.5_mass': {'metrics':'results/endpoint_metrics_dsrt4p5.json','timing_key':'dsrt4.5','training_h':54724.79/3600,'cutoff':4.5},
 'dsrt6_unweighted': {'metrics':'results/endpoint_metrics_dsrt6A_unweighted.json','timing_key':'dsrt6_unweighted','training_h':48535.94/3600,'cutoff':6.0},
 'dsrt6_mass': {'metrics':'results/endpoint_metrics_dsrt6A_mass.json','timing_key':'dsrt6_mass','training_h':52305.69/3600,'cutoff':6.0},
}
t=json.load(open('results/interleaved_inference_timing.json'))
out={}
for name,e in E.items():
 m=json.load(open(e['metrics']))
 nat=t['native'][e['timing_key']]; fp64=t['matched_fp64'][e['timing_key']]
 out[name]={
  'cutoff_A':e['cutoff'],'training_h':e['training_h'],
  'position_RMSE_A':m['position_RMSE_A'],'velocity_RMSE_A_fs':m['velocity_RMSE_A_fs'],
  'mass_weighted_position_RMSE':m['mass_weighted_position_RMSE'],
  'mass_weighted_velocity_RMSE':m['mass_weighted_velocity_RMSE'],
  'com_displacement_RMSE_A':m['com_displacement_RMSE_A'],
  'com_velocity_RMSE_A_fs':m['com_velocity_RMSE_A_fs'],
  'motion_KE_RMSE_eV':m['motion_KE_RMSE_eV'],
  'per_species':m['per_species'],
  'native_forward_mean_s':nat['forward']['mean_s'],
  'native_forward_median_s':nat['forward']['median_s'],
  'native_steps_per_s':nat['forward']['steps_per_s'],
  'native_peak_cuda_MB':nat['peak_cuda_bytes']/1e6,
  'matched_fp64_forward_mean_s':fp64['forward']['mean_s'],
  'matched_fp64_forward_median_s':fp64['forward']['median_s'],
  'matched_fp64_steps_per_s':fp64['forward']['steps_per_s'],
 }
Path('results/accuracy_efficiency_table.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
