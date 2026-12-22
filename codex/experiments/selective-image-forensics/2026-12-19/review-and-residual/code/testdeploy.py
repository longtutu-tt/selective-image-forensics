import sys,hashlib,time
from pathlib import Path
import numpy as np,pandas as pd
s=Path(sys.argv[1]);sys.path.insert(0,str(s/'plugin'))
from utility import run,DETS
a=np.memmap(s/'h-views.rgb',mode='r',dtype='u1',shape=(3,480,512*512*3))
ref=pd.read_csv(s/'results/decisions.csv.gz')
out=[]
for d in DETS:
    full=pd.read_csv(s/f'check-{d}-meta.csv')
    hashes=pd.read_csv(s/f'check-{d}-hashes.csv').set_index('id')
    raw=pd.read_csv(s/f'check-{d}-{d}.csv')
    assert np.array_equal(np.tile(full.id,3),raw.id)
    for j,v in enumerate(['native','unknown','recode']):
        buffers=[x.tobytes() for x in a[j]]
        z=ref[(ref.det==d)&(ref.tag=='h')&(ref.view==v)].reset_index(drop=True)
        assert np.array_equal(z.id,pd.read_csv(s/'h.csv').id)
        expected=z['first'].to_numpy()
        by=full[full.view==v].reset_index(drop=True)
        for mode in ['adaptive','local']:
            calls=[]
            def cb(blobs):
                got=[]
                for b in blobs:
                    h=hashlib.sha256(b).hexdigest()
                    choice=hashes.loc[(hashes.flip==h)|(hashes.inverse==h)]
                    assert len(choice)==1
                    key=choice.index[0];op='flip' if choice.flip.iloc[0]==h else 'inverse'
                    got.append(raw[(raw.view==op)&(raw.id==key)].p.iloc[0]);calls.append((key,op))
                return got
            start=time.perf_counter();pred,trace=run(buffers,expected,cb,d,s/'plugin',mode=='local')
            ms=1000*(time.perf_counter()-start)
            assert len(trace)==48 and np.array_equal(pred,z[mode])
            planned=[(by.id.iloc[u],k) for u,(i,k,_) in enumerate(trace) if k in ('flip','inverse')]
            assert calls==planned
            assert np.array_equal(z.id.iloc[[i for i,_,_ in trace]],by.origid)
            out.append(dict(det=d,view=v,mode=mode,calls=len(calls),matched=len(z),checked=len(trace),ms_including_lookup=ms))
pd.DataFrame(out).to_csv(s/'results/plugin-check.csv',index=False)
print('checks',sum(q['matched'] for q in out),'matched pixel hashes',sum(q['calls'] for q in out))
