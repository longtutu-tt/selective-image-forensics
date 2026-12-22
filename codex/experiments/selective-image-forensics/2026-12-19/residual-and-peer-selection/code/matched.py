"""Independent RGB IDs. One real and one fake assigned exactly the same nuisance draw."""
from dataset import *
from PIL import ImageEnhance
import pyarrow.parquet as pq
def draw(a,seed):
    from PIL.Image import Resampling as R
    rng=np.random.default_rng(seed)
    def transcode(im,q,fmt):
        f=io.BytesIO()
        if fmt=='JPEG':im.save(f,fmt,quality=q,subsampling=2)
        else:im.save(f,fmt,quality=q,method=3)
        return Image.open(f).convert('RGB')
    im=Image.frombytes('RGB',(512,512),a)
    side=int(rng.integers(220,489));c=float(rng.uniform(.83,1.18));b=float(rng.uniform(.80,1.20))
    q1=int(rng.integers(55,94));q2=int(rng.integers(38,88))
    kind='WEBP' if rng.random()<.35 else 'JPEG'
    perm=list(rng.permutation(['resize','color','jpeg']))
    kernel=[R.BICUBIC,R.BILINEAR,R.LANCZOS][int(rng.integers(0,3))]
    for step in perm:
        if step=='resize':im=im.resize((side,side),kernel)
        if step=='color':im=ImageEnhance.Brightness(ImageEnhance.Color(im).enhance(c)).enhance(b)
        if step=='jpeg':im=transcode(im,q1,'JPEG')
    im=transcode(im,q2,kind).resize((512,512),R.BICUBIC)
    return process(im.tobytes(),'jpeg75'),dict(seed=seed,side=side,saturation=c,brightness=b,q1=q1,q2=q2,codec=kind,kernel=kernel.name,order='-'.join(perm))
def build_l(s):
    seen=history(s)|{r['id'] for k in 'jk' for r in read(s/f'{k}.csv')}
    rows=[];gens=[0,1,2,5,6,12,13,14,15]
    with (s/'j-pool.rgb').open('rb') as old:
        for part in [13,17,23,27,34]:
            file=pq.ParquetFile(s.parent/f'phase3/bench{part}.parquet')
            names=json.loads(file.schema_arrow.metadata[b'huggingface'])['info']['features']['generator']['names']
            j=0
            for batch in file.iter_batches(48):
                for r in batch.to_pylist():
                    j+=1;g=r['generator']
                    if g not in gens:continue
                    with Image.open(io.BytesIO(r['image']['bytes'])) as im:
                        if im.format!='PNG' or im.size!=(256,256):continue
                        a=im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC).tobytes()
                    idx=sha(a)
                    if idx in seen:continue
                    seen.add(idx);assert int(r['label'])==int(g>0)
                    rows.append(dict(id=idx,y=int(g>0),src=names[g],g=g,part=part,row=j))
    print(collections.Counter(r['src'] for r in rows),flush=True)
    rows.sort(key=lambda r:sha(('L6'+r['id']).encode()))
    count=min([100,sum(r['g']==0 for r in rows)//80*10]+[sum(r['g']==g for r in rows)//10*10 for g in gens[1:]])
    assert count>=50
    real=[r for r in rows if r['g']==0][:count*8]
    fake=sum([[r for r in rows if r['g']==g][:count] for g in gens[1:]],[])
    fake.sort(key=lambda r:sha(('mix6'+r['id']).encode()))
    for i,(a,b) in enumerate(zip(real,fake,strict=True)):a['pair']=b['pair']=i
    rows=sorted(real+fake,key=lambda r:sha(('order6l'+r['id']).encode()))
    # J pool indices include J, locate the selected IDs by SHA only.
    wanted={r['id'] for r in rows};lookup={}
    with (s/'j-pool.rgb').open('rb') as f:
        while (x:=f.read(STEP)):
            key=sha(x)
            if key in wanted:lookup[key]=f.tell()-STEP
    assert set(lookup)==wanted
    meta=[];hashes=[]
    with (s/'j-pool.rgb').open('rb') as f,(s/'l-views.rgb').open('wb') as o:
        for r in rows:
            f.seek(lookup[r['id']]);a=f.read(STEP);assert sha(a)==r['id']
            b,info=draw(a,612190000+r['pair']);o.write(b);meta.append(dict(id=r['id'],**info))
            hashes.append(dict(id=r['id'],recode=sha(b)))
    dump(s/'l.csv',rows);dump(s/'l-hashes.csv',hashes);dump(s/'l-chain.csv',meta)
    print('matched',len(rows),flush=True)
if __name__=='__main__':build_l(Path(sys.argv[1]))
