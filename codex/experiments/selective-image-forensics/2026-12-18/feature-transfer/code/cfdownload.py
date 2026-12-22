from pathlib import Path
import os,requests,concurrent.futures as cf,time,json,sys
S=Path(sys.argv[1])
def get(src):
 tag,url=src
 path=S/tag
 if path.exists():return
 for a in range(3):
  try:
   with requests.get(url,stream=True,timeout=(16,80)) as r:
    r.raise_for_status()
    if r.status_code!=200:raise ValueError(r.status_code)
    t=time.time()
    with path.with_suffix('.partial').open('wb') as f:
     for block in r.iter_content(1024*1024):f.write(block)
    if r.headers.get('Content-Length'):assert path.with_suffix('.partial').stat().st_size==int(r.headers['Content-Length'])
    path.with_suffix('.partial').replace(path)
    print(tag,path.stat().st_size,round(time.time()-t,1),flush=True);return
  except Exception as e:
   print(tag,str(e)[:30],flush=True);time.sleep(2)
 raise RuntimeError(tag)
tasks=[]
for i in [8,36,64,78,106,134,148,190,204,232,274,288,302,330,372,386]:
 tasks.append(('cf%03d.parquet'%i,'https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval/resolve/7d4a74a88d2cac93b513c0853bf92c260eaceea0/data/CompEval-%05d-of-00413.parquet'%i))
with cf.ThreadPoolExecutor(4) as ex:list(ex.map(get,tasks))
