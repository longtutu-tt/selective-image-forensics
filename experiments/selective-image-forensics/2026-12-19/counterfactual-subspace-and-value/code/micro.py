"""Compact posterior and reverse projection. No neural network or file metadata."""
import numpy as np
from pathlib import Path
BLOCKS=np.array([0,3,5,7,17,18,20,22,33,35,36,39,48,50,53,55])
def describe(a):
    a=np.asarray(a,dtype=np.float32)[...,BLOCKS,:]
    return np.concatenate([a.mean(-2),np.median(a,axis=-2),a.std(-2)],axis=-1).astype(float)
def pixels_descriptor(rgb):
    from extract import features
    # Repack only the selected 64x64 tiles. No statistics cross tile edges.
    a=np.frombuffer(rgb,np.uint8).reshape(8,64,8,64,3)
    b=a.transpose(0,2,1,3,4)[BLOCKS//8,BLOCKS%8]
    z=features(b.reshape(2,8,64,64,3).transpose(0,2,1,3,4).tobytes())
    return np.r_[z.mean(0),np.median(z,axis=0),z.std(0)].astype(float)
def sigmoid(a):
    return 1/(1+np.exp(-np.clip(a,-50,50)))
def logit(p):
    a=np.clip(p,1e-6,1-1e-6)
    return np.log(a/(1-a))
def encode(raw,m):
    return np.clip((raw-m['loc'])/m['scale'],-7.,7.)
def soft(x,m):
    a=(x@m['postw']+m['postb'])*m['temp']
    a=np.exp(a-a.max(-1,keepdims=True))
    return a/a.sum(-1,keepdims=True)
def restore(x,pr,m):
    # Conditional means are contracted with the posterior in this fixed 39-D space.
    mean=x-pr@m['shift']
    design=np.c_[x,np.ones(len(x))]
    parts=np.einsum('ni,kij->nkj',design,m['maps'],optimize=True)
    inv=(parts*pr[:,:,None]).sum(1)
    # Ambiguous processing: variance of condition-specific inverse predictions plus
    # conditional held-in residuals. Retain more of the observed coordinate when uncertain.
    noise=(pr[:,:,None]*(m['noise'][None,:,:]+(parts-inv[:,None,:])**2)).sum(1)
    conf=np.clip(1./(1+noise),0,1)
    trusted=conf*inv+(1-conf)*x
    ent=-(pr*np.log(pr+1e-12)).sum(1)/np.log(pr.shape[1])
    return mean,inv,trusted,conf,ent
def readmodel(f=None):
    return dict(np.load(Path(__file__).with_name('compact.npz') if f is None else f,allow_pickle=False))
def pixel_restore(buf,pr,filters):
    from PIL import Image,ImageFilter
    im=Image.frombytes('RGB',(512,512),buf)
    a=np.asarray(im,dtype='f')
    w=pr@filters
    residual=np.zeros_like(a)
    for c,radius in zip(w,[.65,1.25,2.4]):
        residual+=np.float32(c)*(a-np.asarray(im.filter(ImageFilter.GaussianBlur(radius)),dtype='f'))
    return np.rint(a+np.clip(residual,-12.,12.)).clip(0,255).astype('uint8').tobytes()
