"""Unseen, heterogeneous dissemination applied separately to withheld originals."""
from views import *
from select_data import select
from PIL import ImageOps
STREAM=['native','unknown']
def collect(s):
    import pyarrow.parquet as pq
    seen=set()
    for tag in ['dev','real','bench','small','fresh','known']:
        seen.update(r['id'] for r in read(s/(tag+'.csv')))
    seen.update(r['id'] for r in read(s.parent/'manifest.csv'))
    for tag in ['wild','extra','hold','seal','tellif']:
        seen.update(r['id'] for r in read(s.parent/'phase2'/(tag+'.csv')))
    gen={0:'real',3:'CycleGAN',5:'GauGAN',6:'GLIDE',14:'StyleGAN2',15:'VQDM'}
    rows=[];cnt=collections.Counter()
    with (s/'stream-pool.rgb').open('wb') as out:
        for j in [1,3,4,6]:
            i=0
            for batch in pq.ParquetFile(s/f'bench{j}.parquet').iter_batches(64):
                for r in batch.to_pylist():
                    i+=1
                    if r['generator'] not in gen:continue
                    with Image.open(io.BytesIO(r['image']['bytes'])) as im:
                        if im.size!=(256,256) or im.format!='PNG':continue
                        x=im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC).tobytes()
                    k=sha(x);y=int(r['label'])
                    cnt[f'available_{y}']+=1
                    if k in seen:cnt[f'dup_{y}']+=1;continue
                    seen.add(k)
                    rows.append(dict(id=k,y=y,src=gen[r['generator']],fmt='PNG',w=256,h=256,loc=sha(f'{j}/{i}'.encode()),index=len(rows)))
                    out.write(x)
    assert len(set(r['src'] for r in rows))==6
    dump(s/'stream-pool.csv',rows)
    (s/'stream-filter.json').write_text(json.dumps(cnt,indent=2))
    select(s,'stream',300,'any')
def novel(raw,return_pre=False):
    from PIL.Image import Resampling as R
    rng=np.random.default_rng(int(sha(raw)[:16],16)^20261218)
    def transcode(im,q,fmt):
        f=io.BytesIO()
        if fmt=='JPEG':im.save(f,'JPEG',quality=q,subsampling=2)
        else:im.save(f,'WEBP',quality=q,method=3)
        return Image.open(f).convert('RGB')
    im=Image.frombytes('RGB',(512,512),raw)
    side=int(rng.integers(220,489));c=float(rng.uniform(.83,1.18));a=float(rng.uniform(.80,1.20))
    q1=int(rng.integers(55,94));q2=int(rng.integers(38,88))
    kind='WEBP' if rng.random()<.35 else 'JPEG'
    perm=list(rng.permutation(['resize','color','jpeg']))
    kernel=[R.BICUBIC,R.BILINEAR,R.LANCZOS][int(rng.integers(0,3))]
    for step in perm:
        if step=='resize':im=im.resize((side,side),kernel)
        if step=='color':im=ImageEnhance.Brightness(ImageEnhance.Color(im).enhance(c)).enhance(a)
        if step=='jpeg':im=transcode(im,q1,'JPEG')
    im=transcode(im,q2,kind)
    if return_pre:return im
    im=im.resize((512,512),R.BICUBIC)
    return im.tobytes(),dict(id=sha(raw),side=side,saturation=c,brightness=a,q1=q1,q2=q2,codec=kind,kernel=kernel.name,order='-'.join(perm))
def make(b):
    y,meta=novel(b)
    return y,np.stack([features(b),features(y)]),meta
def build(s):
    collect(s);rows=read(s/'stream.csv')
    bank=[];h=[];chain=[]
    with (s/'stream.rgb').open('rb') as fi,(s/'stream-views.rgb').open('wb') as fo:
        fo.write(fi.read());fi.seek(0)
        with ProcessPoolExecutor(4) as pool:
            for r,(y,z,meta) in zip(rows,pool.map(make,(fi.read(STEP) for r in rows),chunksize=5),strict=True):
                assert r['id']==meta['id']
                fo.write(y);bank.append(z);chain.append(meta)
                h.append(dict(id=r['id'],native=r['id'],unknown=sha(y)))
    np.save(s/'stream-z.npy',np.stack(bank))
    dump(s/'stream-chain.csv',chain);dump(s/'stream-hashes.csv',h)
if __name__=='__main__':
    if len(sys.argv)>2:sys.path.append(sys.argv[2])
    build(Path(sys.argv[1]))
