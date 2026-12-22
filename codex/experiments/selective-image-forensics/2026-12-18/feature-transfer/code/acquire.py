from extract import *
import json,collections
def decode(data):
    with Image.open(io.BytesIO(data)) as im:
        if min(im.size)<512:return None
        x=(im.width-512)//2;y=(im.height-512)//2
        return im.convert('RGB').crop((x,y,x+512,y+512)).tobytes(),im.width,im.height,im.format

def dump(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)

def files(s,tag):
    if tag in ('extra','hold','seal'):
        import pyarrow.parquet as pq
        for f in sorted(s.glob(('cf' if tag=='extra' else tag)+'???.parquet')):
            for batch in pq.ParquetFile(f).iter_batches(16):
                for r in batch.to_pylist():
                    if str(r['nsfw_flag']).lower()!='false':continue
                    label=int(r['label'])
                    yield f.name+'/'+r['image_name'],(r['model_name'] if label else r['real_source']),label,r['image_data']
    if tag=='wild':
        import pyarrow.parquet as pq
        for k in range(2):
            p=pq.ParquetFile(s/f'wild{k}.parquet')
            for batch in p.iter_batches(64):
                for r in batch.to_pylist():
                    yield r['id'],r['source'],int(r['label']),r['image']['bytes']
    elif tag=='tellif':
        info=json.loads((s/'ai_vs_real_image_semantically_similar.json').read_text())
        names=[t['rfilename'] for t in info['siblings'] if t['rfilename'].startswith('eval/')]
        for i,name in enumerate(names):
            p=s/'tellif'/str(i)
            yield name,name.split('/')[2],int(name.split('/')[1]=='fake'),p.read_bytes() if p.exists() else None
def run(s,tag):
    prior=read(s.parent/'manifest.csv')
    seen={r['id'] for r in prior}
    others=s/'wild.csv'
    if tag!='wild':
        seen.update(t['id'] for t in read(others))
    if tag in ('extra','hold','seal'):
        seen.update(t['id'] for t in read(s/'tellif.csv'))
    if tag in ['hold','seal']:
        seen.update(t['id'] for t in read(s/'extra.csv'))
    if tag=='seal':
        seen.update(t['id'] for t in read(s/'hold.csv'))
    rows=[];counts=collections.Counter()
    with (s/(tag+'.rgb')).open('wb') as f:
        for name,source,label,data in files(s,tag):
            counts[f'original_{label}']+=1
            if data is None:
                counts[f'missing_{label}']+=1;continue
            try:im=decode(data)
            except Exception:
                counts[f'decode_{label}']+=1;continue
            if not im:counts[f'small_{label}']+=1;continue
            buf,w,h,fmt=im;k=sha(buf)
            if tag=='seal' and fmt!='JPEG':counts[f'otherfmt_{label}']+=1;continue
            if k in seen:counts[f'dup_{label}']+=1;continue
            seen.add(k)
            rows.append(dict(tag=tag,id=k,source=source,label=label,w=w,h=h,fmt=fmt,filehash=sha(data),
                             locator_hash=sha(name.encode())))
            counts[f'kept_{label}']+=1
            f.write(buf)
    dump(s/(tag+'.csv'),rows)
    (s/(tag+'-counts.json')).write_text(json.dumps(counts,indent=2))
    print(tag,counts,collections.Counter((r['label'],r['fmt']) for r in rows),flush=True)
if __name__=='__main__':
    sys.path.append(sys.argv[3])
    run(Path(sys.argv[1]),sys.argv[2])
