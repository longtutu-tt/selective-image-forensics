"""Use exactly the same input for every detector and every reviewer."""
from acquire import *
from PIL import ImageFilter,ImageEnhance
from select_data import STEP
OPS=['native','jpeg95','jpeg75','jpeg50','webp75','resize','crop','blur','sharpen','chain']
def process(buf,op):
    if op=='native':return buf
    im=Image.frombytes('RGB',(512,512),buf)
    def codec(x,q,kind='JPEG'):
        f=io.BytesIO()
        if kind=='JPEG':x.save(f,kind,quality=q,subsampling=2)
        else:x.save(f,kind,quality=q,method=3)
        return Image.open(f).convert('RGB')
    if op.startswith('jpeg'):im=codec(im,int(op[4:]))
    elif op=='webp75':im=codec(im,75,'WEBP')
    elif op=='resize':im=im.resize((320,320),Image.Resampling.LANCZOS).resize((512,512),Image.Resampling.BICUBIC)
    elif op=='crop':im=im.crop((18,42,466,490)).resize((512,512),Image.Resampling.BICUBIC)
    elif op=='blur':im=im.filter(ImageFilter.GaussianBlur(.8))
    elif op=='sharpen':im=im.filter(ImageFilter.UnsharpMask(radius=1.2,percent=120,threshold=3))
    elif op=='chain':
        im=codec(im,90).resize((384,384),Image.Resampling.LANCZOS)
        im=ImageEnhance.Contrast(im).enhance(1.08)
        im=codec(im,70).resize((512,512),Image.Resampling.BICUBIC)
        im=codec(im,80)
    else:raise ValueError(op)
    return im.tobytes()

def one(task):
    s,tag,i,row=task
    if tag=='real':
        buf=(s.parent/'phase2/train'/row['id']).read_bytes()
    else:
        with (s/(tag+'.rgb')).open('rb') as f:
            f.seek(i*STEP);buf=f.read(STEP)
    assert sha(buf)==row['id']
    zz=[];h=[]
    for j,op in enumerate(OPS):
        x=process(buf,op)
        zz.append(features(x));h.append(sha(x))
        if tag!='real':
            with (s/(tag+'-views.rgb')).open('r+b',buffering=0) as o:
                o.seek((j*int(row['n'])+i)*STEP)
                o.write(x)
    return np.stack(zz),h
def create(s,tag):
    if tag=='real':
        rows=[dict(id=r['id'],src=r['dataset']) for r in read(s.parent/'phase2/cal-rows.csv')]
        assert len(rows)==1000
        dump(s/'real.csv',rows)
    else:
        rows=read(s/(tag+'.csv'))
        with (s/(tag+'-views.rgb')).open('wb') as f:f.truncate(len(rows)*len(OPS)*STEP)
    t=time.time();z=[];hashes=[]
    with ProcessPoolExecutor(6) as pool:
        for i,(a,h) in enumerate(pool.map(one,((s,tag,i,dict(r,n=len(rows))) for i,r in enumerate(rows)),chunksize=3)):
            z.append(a);hashes.append(dict(id=rows[i]['id'],**dict(zip(OPS,h))))
            if i%200==199:print(tag,len(z),round(time.time()-t,1),flush=True)
    z=np.stack(z);assert np.isfinite(z).all()
    if tag=='real':assert np.allclose(z[:,:3],np.load(s.parent/'phase2/cal-z.npy')[:,:3],atol=1e-6)
    np.save(s/(tag+'-z.npy'),z)
    dump(s/(tag+'-hashes.csv'),hashes)
    print(tag,z.shape,round(time.time()-t,1),flush=True)
if __name__=='__main__':
    for tag in sys.argv[2:]:create(Path(sys.argv[1]),tag)
