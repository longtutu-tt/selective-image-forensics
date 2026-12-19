from views import *
from novel import novel
def history(s):
    r=s.parent
    seen={q['id'] for q in read(r/'manifest.csv')}
    for folder,tags in [('phase2','wild extra hold seal tellif'),('phase3','real dev fresh bench small known stream'),('phase4','ext reserve'),('phase5','h i')]:
        for k in tags.split():seen.update(t['id'] for t in read(r/folder/f'{k}.csv'))
    return seen
def make(s,tag,rows):
    rows.sort(key=lambda r:sha(('order6'+tag+r['id']).encode()))
    hashes=[];meta=[];n=len(rows)
    with (s/(tag+'-pool.rgb')).open('rb') as f,(s/(tag+'-views.rgb')).open('wb') as o:
        for i,r in enumerate(rows):
            f.seek(STEP*r.pop('index'));a=f.read(STEP)
            assert sha(a)==r['id']
            b,info=novel(a);c=process(b,'jpeg75')
            for j,x in enumerate((a,b,c)):
                o.seek((j*n+i)*STEP);o.write(x)
            meta.append(info);hashes.append(dict(id=r['id'],native=r['id'],unknown=sha(b),recode=sha(c)))
    dump(s/(tag+'-chain.csv'),meta);dump(s/(tag+'.csv'),rows);dump(s/(tag+'-hashes.csv'),hashes)
def build(s):
    import pyarrow.parquet as pq
    rows=[];seen=history(s);gens=[0,1,2,5,6,12,13,14,15]
    with (s/'j-pool.rgb').open('wb') as o:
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
                    rows.append(dict(id=idx,y=int(g>0),src=names[g],g=g,part=part,row=j,index=len(rows)))
                    o.write(a)
    print(collections.Counter(r['src'] for r in rows),flush=True)
    rows.sort(key=lambda r:sha(('J6'+r['id']).encode()))
    take=sum([[r for r in rows if r['g']==g][:400 if g==0 else 50] for g in gens],[])
    assert len(take)==800
    make(s,'j',take)
if __name__=='__main__':
    if len(sys.argv)>2:sys.path.append(sys.argv[2])
    build(Path(sys.argv[1]))
