from paired import *
def seen7(s):
    return history(s)|{r['id'] for k in 'jkl' for r in read(s.parent/f'phase6/{k}.csv')}
def chain(a,seed):
    b,info=draw(a,seed)
    im=Image.frombytes('RGB',(512,512),a).resize((384,384),Image.Resampling.LANCZOS)
    im=im.filter(ImageFilter.UnsharpMask(radius=1.2,percent=75,threshold=3))
    f=io.BytesIO();im.save(f,'WEBP',quality=72,method=3)
    c=Image.open(f).convert('RGB').resize((512,512),Image.Resampling.BICUBIC).tobytes()
    return b,c,info
def make7(s,k,rows,cache):
    n=len(rows);assert n%100==0 or n%100==60
    rows.sort(key=lambda r:sha(('order7'+k+r['id']).encode()))
    hashes=[];chains=[]
    with (s/f'{k}-views.rgb').open('wb') as out:
        for i,r in enumerate(rows):
            a=cache[r['id']];assert sha(a)==r['id']
            b,c,info=chain(a,7100000+10000*ord(k)+r['pair'])
            for j,x in enumerate((a,b,c)):
                out.seek(STEP*(n*j+i));out.write(x)
            hashes.append(dict(id=r['id'],native=r['id'],recode=sha(b),webp=sha(c)))
            chains.append(dict(id=r['id'],**info))
    dump(s/f'{k}.csv',rows);dump(s/f'{k}-hashes.csv',hashes);dump(s/f'{k}-chain.csv',chains)
    print('done',k,n,flush=True)
def make_m(s):
    import pyarrow.parquet as pq
    seen=seen7(s);rows=[]
    gens=[0,1,2,5,6,12,13,14,15]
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
    rows.sort(key=lambda r:sha(('M7'+r['id']).encode()))
    real=[r for r in rows if r['g']==0][:480]
    fake=sum([[r for r in rows if r['g']==g][:60] for g in gens[1:]],[])
    assert len(real)==len(fake)==480
    fake.sort(key=lambda r:sha(('Mmix7'+r['id']).encode()))
    for i,(a,b) in enumerate(zip(real,fake,strict=True)):a['pair']=b['pair']=i
    rows=real+fake;keep={r['id'] for r in rows};cache={}
    with (s.parent/'phase6/j-pool.rgb').open('rb') as f:
        while (x:=f.read(STEP)):
            key=sha(x)
            if key in keep:cache[key]=x
    make7(s,'m',rows,cache)
if __name__=='__main__':
    sys.path.extend(sys.argv[2:])
    make_m(Path(sys.argv[1]))
