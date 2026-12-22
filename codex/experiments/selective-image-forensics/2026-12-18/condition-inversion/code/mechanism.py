from pathlib import Path
import sys,pandas as pd,numpy as np
s=Path(sys.argv[1]);r=s/'results'
v=pd.read_csv(r/'second-pass.csv.gz')
g=v[(v.tag=='reserve')&(v.view!='native')&v.p.notna()].copy()
g=g.merge(pd.read_csv(r/'lattice.csv')[['id','view','exact','mse_lanczos','mse_inv']],on=['id','view'],validate='m:1')
g['correct']=(g.inverse==g.y).astype(int)-(g.base==g.y).astype(int)
g['before']=(g.base==g.y).astype(int);g['after']=(g.inverse==g.y).astype(int)
g['fix']=g.correct==1;g['harm']=g.correct==-1;g['pixel_win']=g.mse_inv<g.mse_lanczos
g['old']=g.base==1;g['new']=g.inverse==1
out=[]
for group in ['exact','pixel_win','det']:
    tb=g.groupby(group)[['before','after','fix','harm','correct','old','new']].sum()
    tb['n']=g.groupby(group).size();tb['group']=group
    out.append(tb.rename_axis('level').reset_index())
t=pd.concat(out)
assert t[t.group=='exact'].n.sum()==320
print(t.to_string(index=False))
t.to_csv(r/'mechanism.csv',index=False)
