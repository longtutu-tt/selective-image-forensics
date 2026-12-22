from views import *
from novel import novel
from micro import pixels_descriptor
def make(s):
    import pyarrow.parquet as pq
    t=s.parent/'phase3';f=s.parent/'phase4'
    seen={r['id'] for r in read(s.parent/'manifest.csv')}
    for base,tags in [(t,'real dev fresh bench small known stream'),(f,'ext reserve'),(s.parent/'phase2','wild extra hold seal tellif')]:
        for tag in tags.split():seen.update(x['id'] for x in read(base/f'{tag}.csv'))
    rows=[];gmap={0:'real',12:'StarGAN',13:'StyleGAN'}
    with (s/'pool.rgb').open('wb') as out:
        for part in [0,1,2,3,4]:
            file=pq.ParquetFile(t/f'bench{part}.parquet')
            names=json.loads(file.schema_arrow.metadata[b'huggingface'])['info']['features']['generator']['names']
            assert all(names[j].lower()==g.lower() for j,g in gmap.items())
            row=0
            for batch in file.iter_batches(32):
                for r in batch.to_pylist():
                    row+=1;g=r['generator']
                    if g not in gmap:continue
                    with Image.open(io.BytesIO(r['image']['bytes'])) as im:
                        if im.format!='PNG' or im.size!=(256,256):continue
                        a=im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC).tobytes()
                    idx=sha(a)
                    if idx in seen:continue
                    seen.add(idx)
                    assert int(g>0)==int(r['label'])
                    rows.append(dict(id=idx,y=int(g>0),src=gmap[g],part=part,row=row,index=len(rows)))
                    out.write(a)
    print(collections.Counter(r['src'] for r in rows))
    rows.sort(key=lambda r:sha(('h5'+r['id']).encode()))
    take=sum([[r for r in rows if r['src']==g][:240 if g=='real' else 120] for g in gmap.values()],[])
    assert len(take)==480
    take.sort(key=lambda r:sha(('order5'+r['id']).encode()))
    hashes=[];meta=[];zz=[]
    with (s/'pool.rgb').open('rb') as inp,(s/'h-views.rgb').open('wb') as out:
        for j,r in enumerate(take):
            inp.seek(r.pop('index')*STEP);a=inp.read(STEP);assert sha(a)==r['id']
            b,info=novel(a);c=process(b,'jpeg75')
            meta.append(info)
            hashes.append(dict(id=r['id'],native=r['id'],unknown=sha(b),recode=sha(c)))
            zz.append([pixels_descriptor(x) for x in (a,b,c)])
            for k,x in enumerate((a,b,c)):
                out.seek((k*len(take)+j)*STEP);out.write(x)
    dump(s/'h.csv',take);dump(s/'h-hashes.csv',hashes);dump(s/'h-chain.csv',meta)
    np.save(s/'h.npy',np.stack(zz))
if __name__=='__main__':
    if len(sys.argv)>2:sys.path.append(sys.argv[2])
    make(Path(sys.argv[1]))
