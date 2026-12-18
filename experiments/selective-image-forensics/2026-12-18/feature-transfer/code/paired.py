"""Feature bank for external validation, paired processing and matched-prompt controls."""
from patchscore import *
from acquire import decode,dump
import json
STEP=512*512*3
views=['native','jpeg95','jpeg75','resize384','resize256','resize384_jpeg95']
def pixels(raw,mode):
    if mode=='native':return raw
    im=Image.frombytes('RGB',(512,512),raw)
    if mode.startswith('resize'):
        size=int(mode[6:9])
        im=im.resize((size,size),Image.Resampling.BICUBIC).resize((512,512),Image.Resampling.BICUBIC)
    if 'jpeg' in mode:
        stream=io.BytesIO()
        im.save(stream,format='JPEG',quality=int(mode[-2:]),subsampling=2,optimize=False)
        stream.seek(0)
        im=Image.open(stream).convert('RGB')
    return im.tobytes()
def process(item):
    record,source,modes=item
    if source[0]=='tile':
        raw=Path(source[1]).read_bytes()
    elif source[0]=='scene':
        buf=Path(source[1]).read_bytes()
        assert sha(buf)==source[2]
        raw=decode(buf)[0];record['id']=sha(raw)
    else:
        with Path(source[1]).open('rb') as f:
            f.seek(STEP*source[2]);raw=f.read(STEP)
    assert sha(raw)==record['id']
    return record,np.stack([features(pixels(raw,mode)) for mode in modes])
def jobs(s,cache,base,tag):
    rows=read(s.parent/'manifest.csv')
    G,Y,A,R,clusters=metadata(rows)
    if tag in ['tellif','wild','extra','hold','holdjpg','seal']:
        for i,r in enumerate(read(s/(tag+'.csv'))):
            yield r,('file',s/(tag+'.rgb'),i),['native']
    if tag=='cal':
        ids={t['id']:t for i,t in enumerate(rows) if R[i] and not Y[i]}
        k=0
        for cohort,kind,b in blobs(cache):
            if cohort!='A':break
            if kind!='rgb':
                b=decode(b)[0]
            key=sha(b)
            if key not in ids:continue
            name=s/'train'/key;name.write_bytes(b)
            yield ids[key],('tile',name),views[:4]
            k+=1
        assert k==1000
    if tag=='effects':
        lookup={p.stem:p for p in (cache/'bfree-frozen-replication-20261212/tiles').glob('*/*.rgb')}
        rng=np.random.default_rng(SEED)
        for g in SOURCES[:3]:
            for y in [0,1]:
                for i in rng.choice(np.flatnonzero((G==g)&(~A)&(Y==y)),120,replace=False):
                    r=rows[i]
                    yield r,('tile',lookup[r['id']]),views
    if tag=='scenes':
        lib=defaultdict(dict)
        for f in ['blackbox-real1000/unique-manifest.json','fm-r2ba-samples-extra4000/verified-unique-manifest.json']:
            for v in json.load(open(base/f,encoding='utf-8-sig'))['images']:
                if min(v['height'],v['width'])<512:continue
                path=(base/f).parent/'images'/v['relative_path']
                lib[v.get('generator','real')][path.stem]=(path,v)
        targets=set()
        for gen in sorted(lib):
            if gen=='real':continue
            common=sorted(set(lib[gen])&set(lib['real']),key=lambda x:sha((x+str(SEED)).encode()))
            assert len(common)>=100
            for n in common[:100]:
                targets.add(('real',n));targets.add((gen,n))
        for gen,n in sorted(targets):
            path,v=lib[gen][n]
            row=dict(scene=n,gen=gen,width=v['width'],height=v['height'],id='')
            yield row,('scene',path,v['sha256']),['native','jpeg95','jpeg75','resize384']
def run(s,cache,base,tag):
    (s/'train').mkdir(exist_ok=True)
    it=iter(jobs(s,cache,base,tag))
    rows=[];arr=[];tic=time.time()
    with ProcessPoolExecutor(6) as pool:
        while chunk:=list(islice(it,60)):
            for r,z in pool.map(process,chunk,chunksize=2):
                rows.append(r);arr.append(z)
            if len(rows)%600==0:print(tag,len(rows),round(time.time()-tic,1),flush=True)
    z=np.stack(arr)
    assert np.isfinite(z).all()
    if tag in ['cal','effects']:
        original=np.load(s.parent/'tiles.npz')['z']
        pos={r['id']:i for i,r in enumerate(read(s.parent/'manifest.csv'))}
        assert np.allclose(z[:,0],original[[pos[r['id']] for r in rows]],atol=1e-6)
    dump(s/(tag+'-rows.csv'),rows)
    np.save(s/(tag+'-z.npy'),z)
    print('done',tag,z.shape,round(time.time()-tic,1),flush=True)
if __name__=='__main__':
    for tag in sys.argv[4:]:run(*(Path(x) for x in sys.argv[1:4]),tag)
