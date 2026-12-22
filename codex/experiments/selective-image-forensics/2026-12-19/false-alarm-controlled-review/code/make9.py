from make8 import prev,rgb,chain,read,dump,zipfile,io,Image,Path,sha,json,get_sampling,sys,STEP
NAMES=['stable-diffusion-3.5-large','sd-vae-ft-mse','stable-diffusion-2-1']
def build(s):
    old=s.parent/'phase8'
    block=[r for k in 'pq' for r in read(old/f'{k}.csv')]
    seen=prev(s)|{r['id'] for r in block};banned={int(r['scene']) for r in block}
    o=zipfile.ZipFile(old/'val2017.zip');g=zipfile.ZipFile(old/'DDA-COCO.zip')
    listing=set(g.namelist())
    order=sorted([v for v in o.namelist() if v.endswith('.jpg')],key=lambda v:sha(('r9scene:'+v).encode()))
    rows=[];skips=0
    with (s/'r-views.rgb').open('wb') as dst:
        for file in order:
            scene=int(Path(file).stem)
            if scene in banned:continue
            paths=[f'DDA-COCO/{n}/{file}' for n in NAMES]
            if not all(p in listing for p in paths):continue
            ims=[Image.open(io.BytesIO(b)) for b in [o.read(file)]+[g.read(p) for p in paths]]
            im=ims[0]
            if not all(z.mode=='RGB' and z.size==im.size and z.format=='JPEG' and z.quantization==im.quantization and get_sampling(z)==get_sampling(im) for z in ims):continue
            pics=[rgb(z) for z in ims];ids=set(map(sha,pics))
            if len(ids)!=4 or ids&seen:skips+=1;continue
            seen.update(ids);pair=len(set(r['pair'] for r in rows))
            role='pilot' if pair<300 else 'cal' if pair<800 else 'test'
            for name,buf in zip(['real']+NAMES,pics):
                if name!='real' and role!='test':continue
                rows.append(dict(id=sha(buf),scene=scene,pair=pair,role=role,y=int(name!='real'),src=name,width=im.width,height=im.height,
                            qt=sha(json.dumps(im.quantization,sort_keys=True).encode()),sample=get_sampling(im)))
                dst.write(buf)
            if pair%200==199:print('scenes',pair+1,flush=True)
            if pair==1199:break
    print('sample',len(rows),'duplicate hits',skips,flush=True)
    assert len(rows)==2400
    dump(s/'r.csv',rows)
    meta=[];hashes=[]
    with (s/'r-views.rgb').open('r+b') as dst:
        for i,r in enumerate(rows):
            dst.seek(i*STEP);a=dst.read(STEP);assert sha(a)==r['id']
            b,c,info=chain(a,9100000+r['pair'])
            for j,x in enumerate([b,c],1):
                dst.seek((len(rows)*j+i)*STEP);dst.write(x)
            meta.append(dict(id=r['id'],**info));hashes.append(dict(id=r['id'],native=r['id'],recode=sha(b),webp=sha(c)))
            if i%400==399:print('processed',i+1,flush=True)
    dump(s/'r-chain.csv',meta);dump(s/'r-hashes.csv',hashes)
if __name__=='__main__':build(Path(sys.argv[1]))
