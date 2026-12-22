from pathlib import Path
import requests,sys,json,time,hashlib,concurrent.futures as cf
s=Path(sys.argv[1])
def get(u):
    repo,rev,pre,directory=u
    url='https://huggingface.co/api/datasets/'+repo+'/tree/'+rev+directory
    z=requests.get(url,timeout=25);z.raise_for_status()
    fs=[a for a in z.json() if a['path'].startswith(pre)]
    (s/('tree8-'+repo.split('/')[-1]+'.json')).write_text(json.dumps(fs))
    return [(a,'https://huggingface.co/datasets/'+repo+'/resolve/'+rev+'/'+a['path']) for a in fs]
def load(x):
    a,url=x;path=s/Path(a['path']).name
    temp=path.with_suffix('.partial')
    for j in range(4):
        try:
            if not path.exists():
                start=temp.stat().st_size if temp.exists() else 0
                if start<a['size']:
                    with requests.get(url,headers={'Range':f'bytes={start}-'} if start else {},stream=True,timeout=(25,150)) as r:
                        r.raise_for_status()
                        if r.status_code==206:assert r.headers['Content-Range'].startswith(f'bytes {start}-')
                        else:assert r.status_code==200;start=0
                        with temp.open('ab' if start else 'wb') as w:
                            for data in r.iter_content(1024*1024):w.write(data)
                assert temp.stat().st_size==a['size']
                with temp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a['lfs']['oid']
                temp.replace(path)
            with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==a['lfs']['oid']
            print('ok',path.name,a['size'],a['lfs']['oid'],flush=True);return
        except Exception as e:
            print(path.name,type(e).__name__,str(e)[:66],flush=True);time.sleep(2)
    raise RuntimeError(path.name)
if __name__=='__main__':
    todo=get(('Junwei-Xi/DDA-COCO','8c9330a3b374bcac46a8045a0e3c09ebcf7868fb','DDA-COCO.zip',''))
    todo+=get(('osunlp/MagicBrush','6c254560879df7851233ea0fd2ae2a62764d0ef2','data/dev-','/data'))
    with cf.ThreadPoolExecutor(3) as ex:list(ex.map(load,todo))
