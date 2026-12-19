from dataset import *
from acquire import decode
import requests,concurrent.futures as cf
sys.path.extend(sys.argv[2:])
import pyarrow.parquet as pq
s=Path(sys.argv[1])
parts=[9,10,11,34,35,135,136,328,329,65,66,68,331,333,334]
tree=json.loads((s.parent/'phase2/CommunityForensics-Eval-tree.json').read_text())
url='https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval/resolve/7d4a74a88d2cac93b513c0853bf92c260eaceea0/'
def get(i):
    p=s/f'k{i}.parquet'
    for attempt in range(3):
        try:
            if not p.exists():
                with requests.get(url+tree[i]['path'],timeout=(15,70)) as r:
                    r.raise_for_status()
                    assert sha(r.content)==tree[i]['lfs']['oid']
                    p.write_bytes(r.content)
            assert sha(p.read_bytes())==tree[i]['lfs']['oid']
            break
        except Exception as e:print(i,str(e)[:42],flush=True)
    if p.exists():
        tab=pq.read_table(p,columns=['model_name','label','real_source'])
        print(i,len(tab),tab.slice(0,1).to_pylist(),flush=True)
with cf.ThreadPoolExecutor(4) as ex:list(ex.map(get,parts))
seen=history(s)|{r['id'] for r in read(s/'j.csv')};rows=[]
with (s/'k-pool.rgb').open('wb') as o:
    for i in parts:
        p=s/f'k{i}.parquet'
        if not p.exists():continue
        j=0
        for batch in pq.ParquetFile(p).iter_batches(16):
            for r in batch.to_pylist():
                j+=1
                if str(r['nsfw_flag']).lower()!='false':continue
                y=int(r['label']);src=r['model_name'] if y else r['real_source']
                if (y and 'firefly' not in src.lower()) or (not y and src!='LAION'):continue
                tmp=decode(r['image_data'])
                if tmp is None:continue
                a,w,h,fmt=tmp;key=sha(a)
                if fmt!='JPEG' or key in seen:continue
                seen.add(key);rows.append(dict(id=key,y=y,src=src,w=w,h=h,part=i,row=j,index=len(rows)))
                o.write(a)
count=collections.Counter(r['src'] for r in rows);print(count,flush=True)
rows.sort(key=lambda r:sha(('K6'+r['id']).encode()))
take=sum([[r for r in rows if r['src']==k][:200 if k=='LAION' else 100] for k in sorted(count)],[])
assert len(take)==400 and len(count)==3
make(s,'k',take)
