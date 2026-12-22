"""Fresh matched scenes, same recipes as R with distinct processing seeds."""
from make8 import prev,rgb,chain,read,dump,zipfile,io,Image,Path,sha,json,get_sampling,sys,STEP
from concurrent.futures import ProcessPoolExecutor
NAMES=['stable-diffusion-3.5-large','sdxl-vae','stable-diffusion-2-1']
def one(t):
    buf,seed=t;return chain(buf,seed)
def build(s):
    old=s.parent/'phase8'
    block=[r for k in 'pq' for r in read(old/f'{k}.csv')]+read(s.parent/'phase9/r.csv')
    seen=prev(s)|{r['id'] for r in block};banned={int(r['scene']) for r in block}
    o=zipfile.ZipFile(old/'val2017.zip');g=zipfile.ZipFile(old/'DDA-COCO.zip')
    names=set(g.namelist())
    order=sorted([v for v in o.namelist() if v.endswith('.jpg')],key=lambda v:sha(('t10:'+v).encode()))
    rows=[]
    with (s/'t-views.rgb').open('wb') as dst:
        for file in order:
            scene=int(Path(file).stem)
            if scene in banned:continue
            paths=[f'DDA-COCO/{n}/{file}' for n in NAMES]
            if not all(p in names for p in paths):continue
            ims=[Image.open(io.BytesIO(b)) for b in [o.read(file)]+[g.read(p) for p in paths]]
            im=ims[0]
            if not all(z.mode=='RGB' and z.size==im.size and z.format=='JPEG' and z.quantization==im.quantization and get_sampling(z)==get_sampling(im) for z in ims):continue
            pics=[rgb(z) for z in ims];ids=set(map(sha,pics))
            if len(ids)!=4 or ids&seen:continue
            seen.update(ids);pair=len(rows)//4
            for name,buf in zip(['real']+NAMES,pics):
                rows.append(dict(id=sha(buf),scene=scene,pair=pair,y=int(name!='real'),src=name,width=im.width,height=im.height,
                            qt=sha(json.dumps(im.quantization,sort_keys=True).encode()),sample=get_sampling(im)))
                dst.write(buf)
            if pair==359:break
    print('scenes',len(rows)//4,flush=True);assert len(rows)>=800
    dump(s/'t.csv',rows)
    meta=[];hashes=[]
    with (s/'t-views.rgb').open('r+b') as dst,ProcessPoolExecutor(4) as pool:
        for off in range(0,len(rows),64):
            dst.seek(off*STEP);cases=rows[off:off+64]
            data=[(dst.read(STEP),10030000+r['pair']) for r in cases]
            for i,(b,c,info) in enumerate(pool.map(one,data,chunksize=2),off):
                r=rows[i];assert sha(data[i-off][0])==r['id']
                for j,x in enumerate([b,c],1):
                    dst.seek((len(rows)*j+i)*STEP);dst.write(x)
                meta.append(dict(id=r['id'],**info));hashes.append(dict(id=r['id'],native=r['id'],recode=sha(b),webp=sha(c)))
            if off%320==0:print('batch',off,flush=True)
    dump(s/'t-chain.csv',meta);dump(s/'t-hashes.csv',hashes)
if __name__=='__main__':build(Path(sys.argv[1]))
