"""Lightweight residual evidence from the current RGB only. No model on transformed inputs."""
import io
from pathlib import Path
from PIL import Image
import numpy as np
from micro import BLOCKS,logit,pixels_descriptor
D=['drct','bfree','resnetnd','dda']
def tiles(buf):
    # All crops have the original JPEG phase. Measure only interior to avoid seams.
    x=np.frombuffer(buf,'u1').reshape(8,64,8,64,3).transpose(0,2,1,3,4)
    u=x[BLOCKS//8,BLOCKS%8].reshape(4,4,64,64,3)
    return np.ascontiguousarray(u.transpose(0,2,1,3,4).reshape(256,256,3))
def residual(buf):
    a=tiles(buf);im=Image.fromarray(a)
    def unpack(arr):return arr.reshape(4,64,4,64,3).transpose(0,2,1,3,4).reshape(16,64,64,3).transpose(3,0,1,2).astype('f',order='C')
    def lum(z):return z[0]*.299+z[1]*.587+z[2]*.114
    def avg(x):return x.mean((1,2))
    def rms(x):return np.sqrt(avg(x*x)+.0001)
    def log(x):return np.log(.05+x)
    def corr(x,y):return avg(x*y)/(.03+rms(x)*rms(y))
    def hp(x):return x[:,1:-1,1:-1]-.25*(x[:,2:,1:-1]+x[:,:-2,1:-1]+x[:,1:-1,2:]+x[:,1:-1,:-2])
    raw=unpack(a);h0=hp(lum(raw))[:,1:-1,1:-1];rr=[];vec=[]
    for q in (95,75,50):
        stream=io.BytesIO()
        im.save(stream,'JPEG',quality=q,subsampling=2)
        with Image.open(stream) as alt:delta=raw-unpack(np.asarray(alt))
        x=lum(delta)[:,2:-2,2:-2]
        u=(delta[0]-delta[1])[:,2:-2,2:-2];v=(delta[2]-delta[1])[:,2:-2,2:-2]
        h=hp(x);sx=np.abs(np.diff(x,axis=2));sy=np.abs(np.diff(x,axis=1))
        grid=.5*(avg(sx[:,:,5::8])+avg(sy[:,5::8,:]))
        zz=np.stack([log(rms(x)),log(rms(h)),log(rms(u)+rms(v)),corr(u,v),
             corr(x[:,1:],x[:,:-1]),corr(x[:,:,1:],x[:,:,:-1]),
             corr(x,h0),log(grid)-log(.5*(avg(sx)+avg(sy))),
             log(rms(x))-log(avg(abs(x))),log(rms(x))-log(rms(h0)),
             avg(abs(x)<.6),corr(h[:,1:],h[:,:-1])],1)
        vec.extend([zz.mean(0),zz.std(0)])
        rr.append(x)
    for i,j in [(1,0),(2,1),(2,0)]:
        z=np.stack([corr(rr[i],rr[j]),log(rms(rr[i]-rr[j])),log(rms(rr[i]))-log(rms(rr[j]))],1)
        vec.extend([z.mean(0),z.std(0)])
    return np.concatenate(vec)
def infer_side(x,par):
    return np.clip((x-par['center'])/par['scale'],-5,5)@par['weights']+par['bias']
def fuse(first,aux,gate):
    l=logit(np.asarray(first,float))
    return l+np.clip(gate[0]+gate[1]*np.tanh(aux)+gate[2]*np.tanh(aux)*np.exp(-np.abs(l)),-.8,.8)
def run_side(buffers,first,d,folder=None):
    if folder is None:folder=Path(__file__).parent
    par=dict(np.load(Path(folder)/'residual.npz',allow_pickle=False))
    a=np.asarray(first,float)
    if a.ndim!=1 or len(buffers)!=len(a) or not np.all((a>=0)&(a<=1)):raise ValueError('Expected P(fake) and 512 RGB bytes')
    ii=np.argsort(abs(logit(a)),kind='stable')[:len(a)//10]
    pred=a>=.5
    if len(ii):
        z=np.stack([residual(buffers[i]) for i in ii])
        pred[ii]=fuse(a[ii],infer_side(z,par),par['gates'][D.index(d)])>=0
    return pred,ii
