from paired import *
from PIL.JpegImagePlugin import get_sampling
import zipfile
def prev(s):
    return history(s)|{r['id'] for phase,tags in [(6,'jkl'),(7,'mno')] for tag in tags for r in read(s.parent/f'phase{phase}/{tag}.csv')}
def chain(a,seed):
    b,info=draw(a,seed)
    im=Image.frombytes('RGB',(512,512),a).resize((384,384),Image.Resampling.LANCZOS)
    im=im.filter(ImageFilter.UnsharpMask(radius=1.2,percent=75,threshold=3))
    f=io.BytesIO();im.save(f,'WEBP',quality=72,method=3)
    c=Image.open(f).convert('RGB').resize((512,512),Image.Resampling.BICUBIC).tobytes()
    return b,c,info
def build(s,k,scenes,amount):
    scenes.sort(key=lambda a:sha(('order8'+k+str(a[0])).encode()))
    assert len(scenes)>=amount
    chosen=scenes[:amount]
    cases=[];cache={};masks=[];hashes=[];meta=[]
    for pair,(sid,images,extra,mask) in enumerate(chosen):
        for name,x in images.items():
            key=sha(x)
            assert key not in cache
            cache[key]=x
            cases.append(dict(id=key,scene=sid,pair=pair,y=int(name!='real'),src=name,**extra))
        if mask is not None:masks.append(mask)
    cases.sort(key=lambda r:sha(('order8'+r['id']).encode()))
    if masks:np.save(s/f'{k}-mask.npy',np.stack(masks).astype('f'))
    with (s/f'{k}-views.rgb').open('wb') as dst:
        for i,row in enumerate(cases):
            a=cache[row['id']]
            b,c,info=chain(a,8100000+ord(k)*1000+row['pair'])
            for j,v in enumerate([a,b,c]):
                dst.seek((len(cases)*j+i)*STEP);dst.write(v)
            hashes.append(dict(id=row['id'],native=sha(a),recode=sha(b),webp=sha(c)))
            meta.append(dict(id=row['id'],**info))
    dump(s/f'{k}.csv',cases);dump(s/f'{k}-chain.csv',meta);dump(s/f'{k}-hashes.csv',hashes)
    print('done',k,len(cases),flush=True)
def rgb(im):return im.convert('RGB').resize((512,512),Image.Resampling.BICUBIC).tobytes()
def magic(s):
    import pyarrow.parquet as pq
    seen=prev(s);scenes=[]
    for j,file in enumerate(sorted(s.glob('dev-*.parquet'))):
        i=0
        for batch in pq.ParquetFile(file).iter_batches(8):
            for record in batch.to_pylist():
                i+=1
                if record['turn_index']!=1:continue
                sid=int(record['img_id'])
                a,m,b=[Image.open(io.BytesIO(record[h]['bytes'])) for h in ('source_img','mask_img','target_img')]
                if a.size!=(500,500) or b.size!=(1024,1024) or m.mode!='RGBA' or m.size!=b.size:continue
                # Both arms end with identical 500 -> 512 interpolation. No masks used for classification.
                aa=rgb(a);bb=rgb(b.resize((500,500),Image.Resampling.LANCZOS))
                if sha(aa) in seen or sha(bb) in seen or aa==bb:continue
                seen.update([sha(aa),sha(bb)])
                mask=1.-np.asarray(m.getchannel('A').resize((512,512),Image.Resampling.BOX),float)/255
                area=mask.mean()
                if area<=0 or area>=1:continue
                coverage=mask.reshape(8,64,8,64).mean((1,3)).reshape(-1)
                diff=abs(np.frombuffer(aa,'u1').reshape(512,512,3).astype('f')-np.frombuffer(bb,'u1').reshape(512,512,3)).mean(2)
                extra=dict(part=j,row=i,area=area,inside=(mask*diff).sum()/mask.sum(),outside=((1-mask)*diff).sum()/(1-mask).sum())
                scenes.append((sid,dict(real=aa,edit=bb),extra,coverage))
    print('magic',len(scenes),len(set(x[0] for x in scenes)),flush=True)
    assert len(set(x[0] for x in scenes))==len(scenes)
    build(s,'q',scenes,240)
def recon(s):
    names=['sd-vae-ft-ema','sdxl-vae','stable-diffusion-3.5-large']
    blocked={int(r['scene']) for r in read(s/'q.csv')};seen=prev(s)|{r['id'] for r in read(s/'q.csv')}
    rows=[];counter=collections.Counter()
    with zipfile.ZipFile(s/'val2017.zip') as orig,zipfile.ZipFile(s/'DDA-COCO.zip') as gen:
        files=set(gen.namelist())
        for path in sorted([k for k in orig.namelist() if k.endswith('.jpg')],key=lambda k:sha(('order8p'+str(int(Path(k).stem))).encode())):
            sid=int(Path(path).stem)
            if sid in blocked:continue
            paths=[f'DDA-COCO/{g}/{path}' for g in names]
            if not all(q in files for q in paths):continue
            im=[Image.open(io.BytesIO(z)) for z in [orig.read(path)]+[gen.read(q) for q in paths]]
            if not all(z.size==im[0].size and z.mode=='RGB' and z.format=='JPEG' for z in im):continue
            if not all(z.quantization==im[0].quantization and get_sampling(z)==get_sampling(im[0]) for z in im):continue
            pics=dict(zip(['real']+names,[rgb(z) for z in im]));codes={sha(v) for v in pics.values()}
            if codes&seen or len(codes)<4:continue
            seen.update(codes);qhash=sha(json.dumps(im[0].quantization,sort_keys=True).encode())
            extra=dict(width=im[0].width,height=im[0].height,qt=qhash,sample=get_sampling(im[0]))
            rows.append((sid,pics,extra,None))
            if len(rows)>=240:break
    print('recon',len(rows),flush=True);build(s,'p',rows,240)
if __name__=='__main__':
    sys.path.extend(sys.argv[3:])
    {'p':recon,'q':magic}[sys.argv[2]](Path(sys.argv[1]))
