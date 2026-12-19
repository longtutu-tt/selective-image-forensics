from cohort import *
import requests
sys.path.extend(sys.argv[2:])
import pyarrow.parquet as pq
s=Path(sys.argv[1]);dst=s/'cross.parquet'
rev='a24ae914e4fe8ae1956c671b4fcd902f5bca1a0d'
base='techjam-aigc/wildfake-eval-subset'
if not dst.exists():
    u='https://huggingface.co/api/datasets/'+base+'/tree/'+rev+'/cross_generator'
    meta=requests.get(u,timeout=25).json()[0]
    for j in range(3):
        try:
            r=requests.get('https://huggingface.co/datasets/'+base+'/resolve/'+rev+'/'+meta['path'],timeout=(18,85))
            r.raise_for_status();assert sha(r.content)==meta['lfs']['oid'];dst.write_bytes(r.content);break
        except Exception as e:print(str(e)[:50])
print(sha(dst.read_bytes()),flush=True)
prev=read(s.parent/'phase2/wild.csv')
old={r['locator_hash'] for r in prev}
oldstems=set().union(*[set(Path(v).stem for v in pq.read_table(s.parent/f'phase2/wild{i}.parquet',columns=['id']).column(0).to_pylist()) for i in [0,1]])
seen=seen7(s)|{r['id'] for k in 'mn' for r in read(s/f'{k}.csv')}
cache={};rows=[];j=0;ids=set()
for batch in pq.ParquetFile(dst).iter_batches(48):
    for r in batch.to_pylist():
        j+=1
        with Image.open(io.BytesIO(r['image']['bytes'])) as im:
            assert im.size==(256,256)
            a=im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC).tobytes()
            fmt=im.format
        loc=sha(r['id'].encode());idx=sha(a)
        if idx in seen or loc in ids or loc in old or Path(r['id']).stem in oldstems:continue
        ids.add(loc);seen.add(idx)
        rows.append(dict(id=idx,y=int(r['label']),src=r['source'],part=0,row=j,fmt=fmt,loc=loc,possible_old=int(loc in old)))
        cache[idx]=a
print(collections.Counter((r['src'],r['fmt'],r['possible_old']) for r in rows),flush=True)
if 'make' in sys.argv:
    rows.sort(key=lambda r:sha(('O7'+r['id']).encode()))
    real=[r for r in rows if r['y']==0][:400]
    fake=sum([[r for r in rows if r['src']==g][:100] for g in ['dalle3','midjourney_v5','sdxl','gigagan']],[])
    assert len(real)==len(fake)==400
    fake.sort(key=lambda r:sha(('O7mix'+r['id']).encode()))
    for i,(aa,bb) in enumerate(zip(real,fake,strict=True)):aa['pair']=bb['pair']=i
    rows=sorted(real+fake,key=lambda r:sha(('order7o'+r['id']).encode()))
    hashes=[];chains=[]
    with (s/'o-views.rgb').open('wb') as out:
        for rr in rows:
            b,info=draw(cache[rr['id']],8207000+rr['pair']);out.write(b)
            hashes.append(dict(id=rr['id'],recode=sha(b)));chains.append(dict(id=rr['id'],**info))
    dump(s/'o.csv',rows);dump(s/'o-hashes.csv',hashes);dump(s/'o-chain.csv',chains)
