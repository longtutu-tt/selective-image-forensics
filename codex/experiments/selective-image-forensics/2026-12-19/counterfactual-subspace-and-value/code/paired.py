"""Independent RGB IDs. One real and one fake assigned exactly the same nuisance draw."""
from dataset import *
from PIL import ImageEnhance

def draw(a,seed):
    from PIL.Image import Resampling as R
    rng=np.random.default_rng(seed)
    def transcode(im,q,fmt):
        f=io.BytesIO()
        if fmt=='JPEG':im.save(f,fmt,quality=q,subsampling=2)
        else:im.save(f,fmt,quality=q,method=3)
        return Image.open(f).convert('RGB')
    im=Image.frombytes('RGB',(512,512),a)
    side=int(rng.integers(220,489));c=float(rng.uniform(.83,1.18));b=float(rng.uniform(.80,1.20))
    q1=int(rng.integers(55,94));q2=int(rng.integers(38,88))
    kind='WEBP' if rng.random()<.35 else 'JPEG'
    perm=list(rng.permutation(['resize','color','jpeg']))
    kernel=[R.BICUBIC,R.BILINEAR,R.LANCZOS][int(rng.integers(0,3))]
    for step in perm:
        if step=='resize':im=im.resize((side,side),kernel)
        if step=='color':im=ImageEnhance.Brightness(ImageEnhance.Color(im).enhance(c)).enhance(b)
        if step=='jpeg':im=transcode(im,q1,'JPEG')
    im=transcode(im,q2,kind).resize((512,512),R.BICUBIC)
    return process(im.tobytes(),'jpeg75'),dict(seed=seed,side=side,saturation=c,brightness=b,q1=q1,q2=q2,codec=kind,kernel=kernel.name,order='-'.join(perm))
