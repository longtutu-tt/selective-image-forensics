"""Reproduce the pair selection using only the public calibration scores."""
from peer import *
from pathlib import Path
import csv,sys,hashlib
p=Path(__file__).parent
if not (p/'calibration.csv').exists():p=p.parent/'bank'
with open(p/'calibration.csv',encoding='utf8',newline='') as f:rows=list(csv.DictReader(f))
n=int(sys.argv[1]) if len(sys.argv)>1 else 256
if n not in (32,64,128,256,512):raise ValueError('32/64/128/256/512 expected')
rows=rows[:n]
for r in rows:
    assert r['order']==hashlib.sha256(('peer6'+r['id']).encode()).hexdigest()
    assert r['view']==['native','unknown','recode'][int(r['rank'])%3]
for tag in ('h','i'):
    ids=[r['order'] for r in rows if r['tag']==tag]
    assert sorted(ids)==ids
pairs,strong,table=choose([[float(r[d]) for d in D] for r in rows],[int(r['y']) for r in rows])
for r in table:print(r['det'],r['peer'],round(r['utility'],4))
print('selected',pairs,'accuracy baseline',strong)
