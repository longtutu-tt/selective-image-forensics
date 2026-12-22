from cohort import *
import requests,concurrent.futures as cf
s=Path(sys.argv[1]);sys.path.append(sys.argv[2])
import pyarrow.parquet as pq
rev='7f15e6b97b5508fad51813c27893e4987cb71ef8'
name='theminji/ai-vs-real-20k'
api='https://huggingface.co/api/datasets/'+name+'/tree/'+rev+'/data'
tree={r['path']:r for r in requests.get(api,timeout=25).json()}
def get(i):
    path='data/train-%05d-of-00009.parquet'%i;dst=s/f'n{i}.parquet'
    for attempt in range(3):
        try:
            if not dst.exists():
                with requests.get('https://huggingface.co/datasets/'+name+'/resolve/'+rev+'/'+path,stream=True,timeout=(15,70)) as r:
                    r.raise_for_status();tmp=dst.with_suffix('.tmp')
                    with tmp.open('wb') as f:
                        for block in r.iter_content(1024*1024):f.write(block)
                    with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==tree[path]['lfs']['oid']
                    tmp.replace(dst)
            with dst.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==tree[path]['lfs']['oid']
            file=pq.ParquetFile(dst);count=collections.Counter()
            for batch in file.iter_batches(40):
                for r in batch.to_pylist():
                    with Image.open(io.BytesIO(r['image']['bytes'])) as im:count[(r['label'],im.format,min(im.size)>=512)]+=1
            print(i,tree[path]['lfs']['oid'],count,flush=True);return
        except Exception as e:print(i,str(e)[:55],flush=True)
    raise ValueError(i)
with cf.ThreadPoolExecutor(2) as ex:list(ex.map(get,[0,8]))
