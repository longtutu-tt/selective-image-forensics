from cohort import *
from patches import local,raw39
import shutil
def one(x):return sha(x),local(x)
def build(s,k,pool):
    t=s.parent/'phase6';src=s if k in 'mno' else t if k in 'jk' else s.parent/'phase5'
    a=s/'bank';a.mkdir(exist_ok=True)
    rows=read(src/f'{k}.csv');n=len(rows)
    hs=read(src/f'{k}-hashes.csv')
    names=list(hs[0])[1:][:3]
    assert [r['id'] for r in rows]==[r['id'] for r in hs]
    raw=np.memmap(src/f'{k}-views.rgb',dtype='u1',mode='r').reshape(-1,n,STEP)
    vec=[];start=time.time()
    for h,v in enumerate(names):
        u=[]
        for start0 in range(0,n,120):
            for i,(idx,z) in enumerate(pool.map(one,(r.tobytes() for r in raw[h,start0:start0+120]),chunksize=5),start0):
                assert idx==hs[i][v];u.append(z)
        vec.append(np.stack(u))
    x=np.stack(vec,1);assert np.isfinite(x).all()
    if k in 'hijk':
        prior=np.load(t/f'bank/{k}.npy')[:,:,:39]
        assert np.allclose(prior,raw39(x),rtol=1e-5,atol=1e-5)
    np.save(a/f'{k}.npy',x)
    for m in ['','-hashes','-chain']:shutil.copyfile(src/f'{k}{m}.csv',a/f'{k}{m}.csv')
    print(k,x.shape,round(time.time()-start,2),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        for k in sys.argv[2]:build(Path(sys.argv[1]),k,pool)
