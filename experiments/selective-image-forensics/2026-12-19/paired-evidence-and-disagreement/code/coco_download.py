from pathlib import Path
import sys,requests,zipfile,hashlib
s=Path(sys.argv[1]);u='https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip'
p=s/'val2017.zip'
for run in range(6):
    try:
        curr=p.stat().st_size if p.exists() else 0
        if curr==815585330:break
        with requests.get(u,headers={'Range':f'bytes={curr}-815585329'},stream=True,timeout=(18,110)) as resp:
            resp.raise_for_status()
            assert resp.status_code==206 and resp.headers['Content-Range'].startswith(f'bytes {curr}-')
            with p.open('ab') as f:
                for x in resp.iter_content(1024*1024):f.write(x)
        print('COCO',p.stat().st_size,flush=True)
    except Exception as e:print(str(e)[:90])
assert p.stat().st_size==815585330
with zipfile.ZipFile(p) as z:assert z.testzip() is None
with p.open('rb') as f:print('COCO val2017',hashlib.file_digest(f,'sha256').hexdigest())
