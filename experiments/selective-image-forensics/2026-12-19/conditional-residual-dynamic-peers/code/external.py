from cohort import *
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
def external(s):
    import pyarrow.parquet as pq
    seen=seen7(s)|{r['id'] for r in read(s/'m.csv')};rows=[];cols=[];cache={}
    for part in [0,8]:
        j=0;pf=pq.ParquetFile(s/f'n{part}.parquet')
        names=json.loads(pf.schema_arrow.metadata[b'huggingface'])['info']['features']['label']['names']
        assert names==['ai','real']
        for batch in pf.iter_batches(32):
            for row in batch.to_pylist():
                j+=1
                with Image.open(io.BytesIO(row['image']['bytes'])) as im:
                    if im.format!='JPEG' or min(im.size)<512 or im.mode!='RGB' or 0 not in im.quantization:continue
                    w,h=im.size
                    qt=float(np.mean(im.quantization[0]));ch=float(np.mean(im.quantization.get(1,im.quantization[0])))
                    x=(w-512)//2;y=(h-512)//2
                    crop=im.crop((x,y,x+512,y+512));buf=crop.tobytes();idx=sha(buf)
                    if idx in seen:continue
                    seen.add(idx);cache[idx]=buf
                    thumb=np.asarray(crop.resize((32,32)).convert('L'),float)
                    z=[np.log(w),np.log(h),np.log(qt),np.log(ch),thumb.mean(),thumb.std(),np.mean(abs(np.diff(thumb)))]
                    cols.append(z)
                    rows.append(dict(id=idx,y=1-int(row['label']),src=names[row['label']],part=part,row=j,w=w,h=h,qmean=qt,cmean=ch,
                        bright=z[4],contrast=z[5],coarse=z[6]))
    x=np.array(cols);x=(x-x.mean(0))/x.std(0).clip(1e-6)
    a,b=[np.array([i for i,r in enumerate(rows) if r['y']==c]) for c in (0,1)]
    dist=cdist(x[a],x[b]);i,j=linear_sum_assignment(dist)
    ii=dist[i,j].argsort()[:400]
    print('external candidates',len(a),len(b),'selected',len(ii),'distance',np.median(dist[i[ii],j[ii]]),flush=True)
    assert len(ii)==400
    take=[]
    for pair,v in enumerate(ii):
        for r in [rows[a[i[v]]],rows[b[j[v]]]]:
            r.update(pair=pair,distance=float(dist[i[v],j[v]]));take.append(r)
    cache={r['id']:cache[r['id']] for r in take}
    make7(s,'n',take,cache)
if __name__=='__main__':
    sys.path.extend(sys.argv[2:]);external(Path(sys.argv[1]))
