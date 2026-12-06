import json, argparse
from pathlib import Path
import numpy as np, pandas as pd
SRC=Path('/data2/wyd/research/foundation_mlip_adaptation/reference/trajcast_published_water/source_data')
CM=33.356

def norm(x,f):
 x=np.maximum(np.asarray(x,float),0); a=np.trapezoid(x,f); return x/a if a>0 else x

def overlap(f,ref,cand):
 ref=norm(ref,f); cand=norm(cand,f); return float(np.trapezoid(np.minimum(ref,cand),f))

def main():
 p=argparse.ArgumentParser(); p.add_argument('--observables',type=Path); p.add_argument('--label'); p.add_argument('--output',type=Path); a=p.parse_args()
 d=json.load(open(a.observables)); out={'label':a.label,'observables':str(a.observables)}
 src=pd.read_csv(SRC/'fig4d_rdf.csv')
 for method in ['md','tc']:
  s=src[src.method==method]; out[f'rdf_vs_{method}']={}
  for pair in ['O-O','O-H','H-H']:
   sp='H-O' if pair=='O-H' else pair; x=s[s.pair==sp].sort_values('distance'); rr=x.distance.values; rg=x.g.values
   r=np.asarray(d['rdf']['pairs'][pair]['r_A']); g=np.asarray(d['rdf']['pairs'][pair]['g']); gi=np.interp(rr,r,g)
   m=(rr>=1.2)&(rr<=rr.max()); out[f'rdf_vs_{method}'][pair]={'rmse':float(np.sqrt(np.mean((gi[m]-rg[m])**2)))}
 src=pd.read_csv(SRC/'fig4b_vdos.csv')
 for method in ['md','tc']:
  s=src[src.method==method]; out[f'vdos_vs_{method}']={}
  for name,z in [('H',1),('O',8)]:
   x=s[s['atomic number']==z].sort_values('freq'); f=x.freq.values; inten=x.intensity.values
   cf=np.asarray(d['vdos'][name]['frequency_thz']); ci=np.asarray(d['vdos'][name]['intensity'])
   out[f'vdos_vs_{method}'][name]={'overlap':overlap(f,inten,np.interp(f,cf*CM,ci))}
 a.output.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
