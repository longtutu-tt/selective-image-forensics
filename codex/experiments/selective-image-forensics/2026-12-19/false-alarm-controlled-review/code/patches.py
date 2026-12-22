"""Local evidence, 16 patches at fixed coordinates. No input metadata used."""
import io,numpy as np
from PIL import Image
from micro import BLOCKS
from extract import features
def local(buf):
    a=np.frombuffer(buf,'u1').reshape(8,64,8,64,3).transpose(0,2,1,3,4)[BLOCKS//8,BLOCKS%8]
    tile=a.reshape(2,8,64,64,3).transpose(0,2,1,3,4).reshape(128,512,3)
    stats=features(tile.tobytes())
    img=Image.fromarray(tile).convert('L')
    def readout(im):
        return np.asarray(im).reshape(2,64,8,64).transpose(0,2,1,3).reshape(16,64,64)[:,2:-2,2:-2].astype('f',order='C')
    def mean(x):return x.mean((1,2))
    def rms(x):return np.sqrt(mean(x*x)+.01)
    def corr(x,y):return mean(x*y)/(rms(x)*rms(y))
    def hp(x):return x[:,1:-1,1:-1]-.25*(x[:,2:,1:-1]+x[:,:-2,1:-1]+x[:,1:-1,2:]+x[:,1:-1,:-2])
    src=readout(img);hi=hp(src)
    z=[];res=[]
    for quality in (92,68):
        f=io.BytesIO();img.save(f,'JPEG',quality=quality)
        with Image.open(f) as im:r=src-readout(im)
        res.append(r)
        h=hp(r);rh=rms(r)
        z.extend([np.log(rh),np.log(rms(h)/rh),corr(h,hi),
                  .5*(corr(r[:,:,1:],r[:,:,:-1])+corr(r[:,1:],r[:,:-1])),
                  np.log((mean(abs(r))+.03)/rh)])
    z.extend([corr(*res),np.log(rms(res[0]-res[1]))])
    return np.c_[stats,np.stack(z,axis=1)].astype('f')
def desc(x):
    return np.concatenate([x.mean(-2),np.median(x,axis=-2),x.std(-2)],axis=-1).astype(float)
def raw39(x):return desc(x[...,:13])
def spatial():
    pos=np.column_stack([BLOCKS//8,BLOCKS%8])
    d=((pos[:,None]-pos[None])**2).sum(-1)
    w=np.exp(-d/(2*2.0**2));np.fill_diagonal(w,0.)
    return w/w.sum(1,keepdims=True)
def errfeat(x):
    # split variables: content/processing proxies and held-out residuals
    return x[...,[0,1,2,3,7,8]],x[...,[4,5,6,9,10,11,12]],x[...,13:]
