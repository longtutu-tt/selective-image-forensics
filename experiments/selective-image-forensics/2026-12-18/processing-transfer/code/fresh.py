from pathlib import Path
import requests,sys,hashlib
s=Path(sys.argv[1])
url='https://huggingface.co/datasets/emiliiia/ai-generated-image-detection-benchmark/resolve/ab5ac7470f495fff579cc1ebae0962a54cedc40d/'
for name in ['train_labels.csv','dataset.zip']:
 p=s/name
 if p.exists():continue
 for i in range(4):
    try:
        tmp=p.with_suffix('.part')
        n=tmp.stat().st_size if tmp.exists() else 0
        with requests.get(url+name,stream=True,headers={'Range':f'bytes={n}-'} if n else {},timeout=(25,100)) as r:
            r.raise_for_status()
            if r.status_code==206:assert r.headers['Content-Range'].startswith('bytes '+str(n)+'-')
            with tmp.open('ab' if r.status_code==206 else 'wb') as f:
                for b in r.iter_content(2**20):
                    f.write(b)
                    if f.tell()%(256*2**20)==0:print(f.tell(),flush=True)
        tmp.replace(p)
        with p.open('rb') as f:print(name,hashlib.file_digest(f,'sha256').hexdigest(),flush=True)
        break
    except Exception as e:print(str(e)[:50],flush=True)
 if not p.exists():raise RuntimeError(name)
