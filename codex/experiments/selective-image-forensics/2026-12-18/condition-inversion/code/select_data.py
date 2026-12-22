"""Hash-sorted, no scoring in the selection procedure."""
from acquire import *
import zipfile
GEN={0:'real',7:'Midjourney',9:'SD14',10:'SD15',11:'SDXL',16:'WhichFaceIsReal',17:'Wukong'}
STEP=512*512*3
def stream(s,tag):
    if tag=='bench':
        import pyarrow.parquet as pq
        for i in [0,2,5,7,11,13,17,23,27,34]:
            j=0
            for b in pq.ParquetFile(s/f'bench{i}.parquet').iter_batches(48):
                for r in b.to_pylist():
                    j+=1
                    if r['generator'] not in GEN or r['generator']==16:continue
                    yield f'{i}/{j}',r['label'],GEN[r['generator']],r['image']['bytes']
    if tag=='fresh':
        with zipfile.ZipFile(s/'dataset.zip') as z:
            for r in read(s/'train_labels.csv'):
                yield r['image_path'],int(r['label']),'unreported',z.read(r['image_path'])
def run(s,tag):
    p=s.parent/'phase2'
    prior={r['id'] for r in read(s.parent/'manifest.csv')}
    for t in ['wild','tellif','extra','hold','seal']:
        prior.update(r['id'] for r in read(p/(t+'.csv')))
    prior.update(r['id'] for r in read(p/'results/scenes-long.csv'))
    if tag=='fresh':prior.update(r['id'] for r in read(s/'bench.csv'))
    seen=set();rows=[];cnt=collections.Counter()
    with (s/(tag+'-pool.rgb')).open('wb') as dst:
        for name,y,src,buf in stream(s,tag):
            cnt[f'available_{y}']+=1
            try:im=decode(buf)
            except Exception:cnt[f'bad_{y}']+=1;continue
            if not im:cnt[f'small_{y}']+=1;continue
            x,w,h,fmt=im;k=sha(x)
            if k in prior:cnt[f'prior_{y}']+=1;continue
            if k in seen:cnt[f'dup_{y}']+=1;continue
            seen.add(k)
            rows.append(dict(id=k,y=y,src=src,fmt=fmt,w=w,h=h,loc=sha(name.encode()),index=len(rows)))
            cnt[f'{fmt}_{y}']+=1
            dst.write(x)
    print(tag,cnt,flush=True)
    dump(s/(tag+'-pool.csv'),rows)
    (s/(tag+'-filter.json')).write_text(json.dumps(cnt,indent=2))
def select(s,tag,n,fmt):
    pool=read(s/(tag+'-pool.csv'))
    if fmt!='any':pool=[r for r in pool if r['fmt']==fmt]
    groups=sorted(set(r['src'] for r in pool if r['y']=='1'))
    a=[r for r in pool if r['y']=='0']
    b=[[r for r in pool if r['y']=='1' and r['src']==g] for g in groups]
    n=min(n,len(a),min(map(len,b))*len(b))//len(b)*len(b)
    key=lambda r:sha(('phase3-20261218-'+r['id']).encode())
    rows=sorted(a,key=key)[:n]
    for v in b:rows.extend(sorted(v,key=key)[:n//len(b)])
    rows.sort(key=lambda r:sha(('order-'+r['id']).encode()))
    with (s/(tag+'-pool.rgb')).open('rb') as f,(s/(tag+'.rgb')).open('wb') as dst:
        for r in rows:
            f.seek(int(r.pop('index'))*STEP)
            buf=f.read(STEP);assert sha(buf)==r['id'];dst.write(buf)
    dump(s/(tag+'.csv'),rows)
    print(tag,len(rows),collections.Counter(r['src'] for r in rows),flush=True)
if __name__=='__main__':
    s=Path(sys.argv[1]);tag=sys.argv[2]
    if sys.argv[3]=='collect':
        if len(sys.argv)>4:sys.path.append(sys.argv[4])
        run(s,tag)
    else:select(s,tag,int(sys.argv[3]),sys.argv[4])
