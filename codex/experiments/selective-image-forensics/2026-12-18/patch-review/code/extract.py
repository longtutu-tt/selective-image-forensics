"""Extract block-local statistics from the exact RGB buffers underlying archived scores."""
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
import csv,gzip,hashlib,io,tarfile,sys,time
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import numpy as np
from PIL import Image

def sha(b): return hashlib.sha256(b).hexdigest()

def read(p):
    with (gzip.open if p.suffix=='.gz' else open)(p,'rt',encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def records(base):
    b,d=(read(base/(m+'-across-datasets')/'scores.csv') for m in ('bfree','drct'))
    dm={r['rgb512_sha256']:r for r in d}
    assert len(b)==len(dm)==4000
    for r in b:
        k=r['rgb512_sha256']; t=dm[k]
        assert all(r[a]==t[a] for a in ('label','dataset','locator','source'))
        yield dict(cohort='A',dataset=r['dataset'],id=k,y=r['label'],name=r['locator'],
                   bfree=r['official_1x'],drct=t['center_1x'],b15=r['official_1.5x'],d15=t['center_1.5x'],
                   bfull=r['full_1x'],dfull=t['full_1x'])
    for r in read(base/'bfree-frozen-replication/image-results.csv.gz'):
        yield dict(cohort='B',dataset=r['dataset'].replace('synthbuster_raise','synthbuster'),id=r['crop_hash'],
                   y=r['label'],name=r['locator'],bfree=r['official_1x'],drct='',b15=r.get('official_1.5x',''),
                   d15='',bfull=r.get('full_1x',''),dfull='')

def blobs(root):
    old=root/'bfree-drct-native-sizes-20261209'
    for path in old.glob('adm-512-*/*.rgb'):
        raw=path.read_bytes()
        for i in range(0,len(raw),512*512*3):
            yield 'A','rgb',raw[i:i+512*512*3]
    for f in (root/'bfree-across-datasets-20261210/synthbuster-tiles.tar',
              root/'drct-across-datasets-20261210/socialrf/sample.tar',old/'sample.tar'):
        with tarfile.open(f,'r') as ar:
            for m in ar:
                if m.isfile() and m.name.lower().endswith(('.png','.jpg','.jpeg','.rgb')):
                    yield 'A',Path(m.name).suffix[1:],ar.extractfile(m).read()
    for p in (root/'bfree-frozen-replication-20261212/tiles').glob('*/*.rgb'):
        yield 'B','rgb',p.read_bytes()

NAMES=['log_grad','log_luma_sd','log_hp','log_chroma_hp','corr_x','corr_y','corr_diag',
       'tail','hv_balance','grid_8','grid_2','chroma_corr','fine_fraction']
def features(rgb):
    # All derivatives use interior pixels of one 64 x 64 tile only.
    a=np.frombuffer(rgb,np.uint8).reshape(8,64,8,64,3).transpose(0,2,1,3,4).reshape(64,64,64,3)
    c=a.transpose(3,0,1,2).astype('f',order='C')
    y=c[0]*.299+c[1]*.587+c[2]*.114
    def avg(x):return x.mean((1,2))
    def rms(x):return np.sqrt(avg(x*x)+1e-5)
    def hp(x):return x[:,1:-1,1:-1]-(x[:,1:-1,:-2]+x[:,1:-1,2:]+x[:,:-2,1:-1]+x[:,2:,1:-1])*.25
    def corr(a,b):return avg(a*b)/(rms(a)*rms(b)+.01)
    def log(x):return np.log(x+.05)
    x=np.abs(y[:,:,1:]-y[:,:,:-1])
    v=np.abs(y[:,1:]-y[:,:-1])
    g=(avg(x)+avg(v))*.5
    f=hp(y); u=hp(c[0]-c[1]); w=hp(c[2]-c[1])
    h=rms(f)
    def grid(q):
        return log(.5*(avg(x[:,:,q-1::q])+avg(v[:,q-1::q])))-log(g)
    return np.stack([log(g),log(y.std((1,2))),log(h),log(.5*(rms(u)+rms(w))),
        corr(f[:,:,1:],f[:,:,:-1]),corr(f[:,1:],f[:,:-1]),corr(f[:,1:,1:],f[:,:-1,:-1]),
        log(h)-log(avg(np.abs(f))),log(avg(x))-log(avg(v)),grid(8),grid(2),corr(u,w),log(h)-log(g)],1)

def worker(item):
    cohort,kind,raw=item
    if kind!='rgb':
        with Image.open(io.BytesIO(raw)) as im:
            x=(im.width-512)//2;y=(im.height-512)//2
            assert min(x,y)>=0
            raw=im.convert('RGB').crop((x,y,x+512,y+512)).tobytes()
    assert len(raw)==786432
    t=time.perf_counter()
    v=features(raw)
    dt=(time.perf_counter()-t)*1000
    return cohort,sha(raw),v,dt

def run(base,root,out,jobs):
    out.mkdir(exist_ok=True,parents=True)
    rows=list(records(base))
    index={(r['cohort'],r['id']):i for i,r in enumerate(rows)}
    print('manifest',len(rows),len(index),len(set(r['id'] for r in rows)),flush=True)
    assert len(index)==len(rows)==len(set(r['id'] for r in rows))==7498
    z=np.full((len(rows),64,len(NAMES)),np.nan,'f')
    ms=np.zeros(len(rows))
    it=iter(blobs(root))
    t=time.perf_counter();n=0
    with ProcessPoolExecutor(jobs) as pool:
        while chunk:=list(islice(it,96)):
            for cohort,k,v,delta in pool.map(worker,chunk,chunksize=2):
                i=index.pop((cohort,k))
                z[i]=v; ms[i]=delta; n+=1
            if n%480==0:print(n,round(time.perf_counter()-t,1),flush=True)
    assert not index and np.isfinite(z).all()
    with (out/'manifest.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader(); w.writerows(rows)
    np.savez_compressed(out/'tiles.npz',z=z,names=NAMES,ms=ms)
    print('verified',n,'elapsed',round(time.perf_counter()-t,2),'median and p95 ms during parallel extraction',np.percentile(ms,[50,95]),flush=True)

if __name__=='__main__':
    run(*(Path(s) for s in sys.argv[1:4]),int(sys.argv[4]))
