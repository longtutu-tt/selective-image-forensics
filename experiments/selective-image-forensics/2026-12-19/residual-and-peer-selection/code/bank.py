from dataset import *
from probe import descriptor
def tri(x):
    a,b,c=x
    if b is None:b=novel(a)[0]
    if c is None:c=process(b,'jpeg75')
    return np.stack([descriptor(z) for z in (a,b,c)]),list(map(sha,(a,b,c)))
def build(s,key,pool):
    base={'known':3,'stream':3,'ext':4,'h':5,'i':5,'j':6,'k':6}[key]
    src=s.parent/f'phase{base}';rows=read(src/f'{key}.csv');hs=read(src/f'{key}-hashes.csv')
    assert [r['id'] for r in rows]==[r['id'] for r in hs]
    n=len(rows);raw=np.memmap(src/f'{key}-views.rgb',dtype='u1',mode='r').reshape(-1,n,STEP)
    tags=['native','unknown','recode'];names=list(hs[0])[1:]
    def source(i):
        return tuple(raw[names.index(v),i].tobytes() if v in names else None for v in tags)
    x=[];out=[];st=time.time()
    for start in range(0,n,72):
        for j,(z,hashes) in enumerate(pool.map(tri,(source(i) for i in range(start,min(start+72,n))),chunksize=3),start):
            for v,h in zip(tags,hashes):assert hs[j].get(v,h)==h
            x.append(z)
            out.append({**{k:rows[j][k] for k in ['id','src','y']},**dict(zip(tags,hashes))})
    folder=s/'bank';folder.mkdir(exist_ok=True)
    dump(folder/(key+'.csv'),out);v=np.array(x);assert v.shape==(n,3,249) and np.isfinite(v).all()
    np.save(folder/(key+'.npy'),v)
    print(key,n,round(time.time()-st,2),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        for key in sys.argv[2:]:build(Path(sys.argv[1]),key,pool)
