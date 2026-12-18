from pathlib import Path
import sys,hashlib,requests,time
from concurrent.futures import ThreadPoolExecutor
s=Path(sys.argv[1])
base='https://huggingface.co/datasets/TheKernel01/AIGIBench/resolve/f125eabc5ac34a4729d74adc1aa1214540f91947/data/'
def retrieve(i):
    path=s/f'aigi{i}.parquet'
    for retry in range(3):
        try:
            if not path.exists():
                with requests.get(base+'validation-%05d-of-00009.parquet'%i,stream=True,timeout=(18,90)) as req:
                    req.raise_for_status()
                    with path.with_suffix('.temp').open('wb') as f:
                        for b in req.iter_content(1024*1024):f.write(b)
                    if req.headers.get('Content-Length'):assert path.with_suffix('.temp').stat().st_size==int(req.headers['Content-Length'])
                    path.with_suffix('.temp').replace(path)
            with path.open('rb') as f:print(i,path.stat().st_size,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
            return
        except Exception as e:
            print(i,str(e)[:35],flush=True);time.sleep(3)
    raise RuntimeError(i)
with ThreadPoolExecutor(3) as ex:list(ex.map(retrieve,[int(i) for i in sys.argv[2:]]))
