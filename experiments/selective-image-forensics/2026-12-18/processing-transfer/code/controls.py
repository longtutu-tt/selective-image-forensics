from select_data import *
import sys
def build(s):
    import pyarrow.parquet as pq
    known={r['id'] for r in read(s.parent/'manifest.csv')}
    for tag in ['fresh','bench']:known.update(r['id'] for r in read(s/(tag+'.csv')))
    p=s.parent/'phase2'
    for t in ['wild','tellif','extra','hold','seal']:known.update(r['id'] for r in read(p/(t+'.csv')))
    gen={0:'real',1:'ADM',2:'BigGAN',4:'DALLE2',8:'ProGAN'}
    rows=[];cnt=collections.Counter()
    with (s/'small-pool.rgb').open('wb') as out:
        for j in [0,2,5,7]:
            i=0
            for batch in pq.ParquetFile(s/f'bench{j}.parquet').iter_batches(64):
                for t in batch.to_pylist():
                    i+=1
                    if t['generator'] not in gen:continue
                    with Image.open(io.BytesIO(t['image']['bytes'])) as im:
                        if im.size!=(256,256) or im.format!='PNG':continue
                        buf=im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC).tobytes()
                    k=sha(buf);y=int(t['label']);cnt[f'available_{y}']+=1
                    if k in known:cnt[f'excluded_{y}']+=1;continue
                    known.add(k)
                    rows.append(dict(id=k,y=y,src=gen[t['generator']],fmt='PNG',w=256,h=256,loc=sha(f'{j}/{i}'.encode()),index=len(rows)))
                    out.write(buf)
    (s/'small-filter.json').write_text(json.dumps(cnt,indent=2))
    dump(s/'small-pool.csv',rows);select(s,'small',200,'any')
    a=[]
    for j,t in enumerate(read(p/'seal.csv')):
        a.append(dict(id=t['id'],y=t['label'],src=t['source'],fmt=t['fmt'],w=t['w'],h=t['h'],loc=t['locator_hash'],index=j))
    g=lambda r:sha(('phase3-20261218-'+r['id']).encode())
    pick=sum([sorted([r for r in a if r['y']==v],key=g)[:160] for v in ['0','1']],[])
    pick.sort(key=lambda r:sha(('order-'+r['id']).encode()))
    with (p/'seal.rgb').open('rb') as f,(s/'known.rgb').open('wb') as dst:
        for r in pick:
            f.seek(int(r.pop('index'))*STEP)
            buf=f.read(STEP);assert sha(buf)==r['id'];dst.write(buf)
    dump(s/'known.csv',pick)
    print('known',len(pick))
if __name__=='__main__':
    if len(sys.argv)>2:sys.path.append(sys.argv[2])
    build(Path(sys.argv[1]))
