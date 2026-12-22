from views import *
from novel import novel
def new(s,extra=False):
    import pyarrow.parquet as pq
    t=s.parent/'phase3'
    seen={r['id'] for r in read(s.parent/'manifest.csv')}
    for tag in ['fresh','bench','small','known','stream','real','dev']:
        seen.update(t0['id'] for t0 in read(t/f'{tag}.csv'))
    for tag in ['wild','extra','hold','seal','tellif']:seen.update(r['id'] for r in read(s.parent/'phase2'/f'{tag}.csv'))
    rows=[];counts=collections.Counter()
    with (s/('extra-pool.rgb' if extra else 'ext-pool.rgb')).open('wb') as out:
        for file in [1,7]:
            j=0
            for batch in pq.ParquetFile(s/f'aigi{file}.parquet').iter_batches(64):
                for r in batch.to_pylist():
                    j+=1
                    y=r['label']
                    with Image.open(io.BytesIO(r['image']['bytes'])) as im:
                        fmt=im.format
                        if min(im.size)<256:counts['small']+=1;continue
                        group='png' if im.size==(256,256) and fmt=='PNG' else 'sd'
                        if y:assert r['generator']==(1 if group=='png' else 2)
                        elif group=='sd':assert fmt=='JPEG'
                        m=min(im.size);x=(im.width-m)//2;v=(im.height-m)//2
                        a=im.convert('RGB').crop((x,v,x+m,v+m))
                        native=a.resize((512,512),Image.Resampling.BICUBIC).tobytes()
                        buf=a.resize((256,256),Image.Resampling.LANCZOS).resize((512,512),Image.Resampling.BICUBIC).tobytes()
                        if sha(buf) in seen or sha(native) in seen:
                            counts['overlap_'+group+str(y)]+=1;continue
                        seen.update([sha(buf),sha(native)])
                        counts[group+str(y)]+=1
                        rows.append(dict(id=sha(buf),src=['real','ProGAN','SD14'][r['generator']],group=group,y=y,w=im.width,h=im.height,fmt=fmt,part=file,row=j,index=len(rows)))
                        out.write(buf)
    print(counts,flush=True)
    (s/'results/ext-filter.json').write_text(json.dumps(counts,indent=2))
    ranked=sorted(rows,key=lambda r:sha(('xt4'+r['id']).encode()))
    sel=[]
    for g in ['png','sd']:
        for y in [0,1]:
            a=[r for r in ranked if r['group']==g and r['y']==y]
            assert len(a)>=150
            sel.extend(a[150:250] if extra else a[:150])
    sel.sort(key=lambda r:sha(('o4'+r['id']).encode()))
    if extra:
        assert len(sel)==400 and not {a['id'] for a in sel}&{a['id'] for a in read(s/'ext.csv')}
        dump(s/'reserve.csv',[{k:v for k,v in r.items() if k!='index'} for r in sel])
        with (s/'extra-pool.rgb').open('rb') as f,(s/'reserve-views.rgb').open('wb') as o:
            hashes=[];meta=[]
            for i,r in enumerate(sel):
                f.seek(r['index']*STEP);a=f.read(STEP);assert sha(a)==r['id']
                pre=novel(a,True)
                b,info=novel(a);meta.append(info)
                c=pre.resize((512,512),Image.Resampling.BILINEAR).tobytes()
                for j,buf in enumerate([a,b,c]):
                    o.seek((j*len(sel)+i)*STEP);o.write(buf)
                hashes.append(dict(id=r['id'],native=r['id'],unknown=sha(b),linear=sha(c)))
            dump(s/'results/reserve-chain.csv',meta)
            dump(s/'reserve-hashes.csv',hashes)
        return
    dump(s/'ext.csv',[{k:v for k,v in r.items() if k!='index'} for r in sel])
    z=[];hashes=[];chain=[]
    with (s/'ext-pool.rgb').open('rb') as f,(s/'ext-views.rgb').open('wb') as o:
        for i,r in enumerate(sel):
            f.seek(r['index']*STEP);a=f.read(STEP)
            assert sha(a)==r['id']
            b,meta=novel(a)
            chain.append(meta)
            hashes.append(dict(id=r['id'],native=r['id'],unknown=sha(b)))
            o.seek(i*STEP);o.write(a)
            o.seek((len(sel)+i)*STEP);o.write(b)
            z.append(np.stack([features(a),features(b)]))
    np.save(s/'ext-z.npy',np.stack(z))
    dump(s/'results/ext-chain.csv',chain)
    dump(s/'ext-hashes.csv',hashes)
if __name__=='__main__':
    if len(sys.argv)>2:sys.path.append(sys.argv[2])
    new(Path(sys.argv[1]),'reserve' in sys.argv)
