from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from patches import local
import hashlib, sys, shutil, pandas as pd, numpy as np
def one(b):return hashlib.sha256(b).hexdigest(),local(b)
def build(s,k):
    a=s/'bank';a.mkdir(exist_ok=True)
    h=pd.read_csv(s/f'{k}-hashes.csv');n=len(h)
    data=np.memmap(s/f'{k}-views.rgb',dtype='u1',mode='r',shape=(3,n,512*512*3))
    out=[]
    with ProcessPoolExecutor(4) as pool:
        for v,name in enumerate(['native','recode','webp']):
            xs=[]
            for i in range(0,n,80):
                for j,(key,x) in enumerate(pool.map(one,(r.tobytes() for r in data[v,i:i+80]),chunksize=5),i):
                    assert key==h[name][j];xs.append(x)
            out.append(np.stack(xs))
    X=np.stack(out,1);assert np.isfinite(X).all()
    np.save(a/f'{k}.npy',X)
    for f in ['','-chain','-hashes']:shutil.copyfile(s/f'{k}{f}.csv',a/f'{k}{f}.csv')
    if k=='q':shutil.copyfile(s/'q-mask.npy',a/'q-mask.npy')
    print(k,X.shape,flush=True)
if __name__=='__main__':
    for k in sys.argv[2]:build(Path(sys.argv[1]),k)
