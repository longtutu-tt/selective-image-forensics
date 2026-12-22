"""No-edit resampling controls. All three kernels have identical output processing."""
from make8 import Image,Path,chain,rgb,read,io,sha,sys
from patches import local
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
K=['BICUBIC','BILINEAR','LANCZOS']
V=['native','recode','webp']
def run(arg):
    blob,key,seed=arg
    orig=Image.open(io.BytesIO(blob)).convert('RGB')
    a=rgb(orig);assert sha(a)==key and orig.size==(500,500)
    frames=[];hashes=[];dist=[]
    for name in K:
        same=orig.resize((1024,1024),getattr(Image.Resampling,name)).resize((500,500),Image.Resampling.LANCZOS)
        x=rgb(same);b,c,_=chain(x,seed);bs=[x,b,c]
        frames.append(np.stack([local(v) for v in bs]))
        hashes.extend(map(sha,bs))
        dist.append(np.abs(np.frombuffer(a,'u1').astype('f')-np.frombuffer(x,'u1')).mean())
    return key,np.stack(frames),hashes,dist
def build(s):
    import pyarrow.parquet as pq
    old=s.parent/'phase8';a=s/'bank';a.mkdir(exist_ok=True)
    tt=pd.read_csv(old/'q.csv').query('y==0').sort_values('pair').reset_index(drop=True)
    assert np.array_equal(tt.pair,np.arange(240))
    seed=pd.read_csv(old/'q-chain.csv').set_index('id').seed.to_dict()
    f={(int(r.part),int(r.row)):r.id for r in tt.itertuples()}
    jobs=[]
    for j,path in enumerate(sorted(old.glob('dev-*.parquet'))):
        n=0
        for batch in pq.ParquetFile(path).iter_batches(16,columns=['source_img']):
            for record in batch.to_pylist():
                n+=1
                if (j,n) in f:
                    k=f[j,n];jobs.append((record['source_img']['bytes'],k,seed[k]))
    assert len(jobs)==240
    with ProcessPoolExecutor(4) as pool:
        res={k:(x,h,d) for k,x,h,d in pool.map(run,jobs,chunksize=3)}
    features=np.stack([res[k][0] for k in tt.id])
    assert features.shape==(240,3,3,16,25)
    np.save(a/'sham.npy',features)
    pd.DataFrame([dict(id=k,**dict(zip([n+'_'+v for n in K for v in V],res[k][1])),
            **dict(zip([n+'_mae' for n in K],res[k][2]))) for k in tt.id]).to_csv(a/'sham.csv',index=False)
    print('sham',features.shape,flush=True)
if __name__=='__main__':build(Path(sys.argv[1]))
