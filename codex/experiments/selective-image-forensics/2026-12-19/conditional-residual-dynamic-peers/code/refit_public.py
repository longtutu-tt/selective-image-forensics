"""Refit B directly from either portable public calibration table, only NumPy needed."""
from pathlib import Path
import csv,sys,numpy as np
import route
from peer import D,choose
p=Path(__file__).parent
if not (p/'public256.csv').exists():p=p.parent/'results'
name=sys.argv[1] if len(sys.argv)>1 else 'public256'
assert name in ['public256','mixed256']
with (p/(name+'.csv')).open('r',encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
assert len(rows)==len(set(t['id'] for t in rows))==256
P=np.array([[r[d] for d in D] for r in rows],float);X=np.array([[r['x'+str(j)] for j in range(39)] for r in rows],float)
y=np.array([int(r['y']) for r in rows])
print('static, strongest',choose(P,y)[:2])
out={d+'_'+key:v for d in D for key,v in route.fit_one(P,y,X,d).items()}
ref=dict(np.load(p/('route.npz' if name=='public256' else 'mixed.npz')))
mx=max(np.abs(ref[k]-v).max() for k,v in out.items());print('maximum absolute difference',mx)
assert mx<1e-7
if len(sys.argv)>2:
    with Path(sys.argv[2]).open('xb') as f:np.savez_compressed(f,**out)
