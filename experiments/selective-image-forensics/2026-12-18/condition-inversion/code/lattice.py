"""Blind last-resize audit. Assumes an axis-aligned 512x512 image. No network."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.linalg import solveh_banded
from functools import lru_cache
@lru_cache(maxsize=128)
def basis(s,k):
    x=(np.arange(512)+.5)*s/512-.5
    j=np.floor(x).astype(int)[:,None]+np.arange(-1,3)
    t=np.abs(x[:,None]-j)
    if k=='linear':w=np.maximum(0.,1-t)
    else:w=np.where(t<1,1.5*t**3-2.5*t**2+1,-.5*t**3+2.5*t**2-4*t+2)
    w[(j<0)|(j>=s)]=0
    w/=w.sum(1,keepdims=True)
    a=csr_matrix((w.ravel(),(np.repeat(np.arange(512),4),j.clip(0,s-1).ravel())),shape=(512,s))
    g=a.T@a
    b=np.stack([np.pad(g.diagonal(i),(0,i)) for i in range(4)])
    b[0]+=1e-7
    return a,b
def unroll(x,s,k):
    a,b=basis(s,k)
    return solveh_banded(b,a.T@x,lower=True,check_finite=False)
def estimate(rgb):
    a=np.frombuffer(rgb,np.uint8).reshape(512,512,3)
    x=np.concatenate([a[:,5::12,1],a[6::12,:,1].T],axis=1).astype(float)
    d=np.abs(np.diff(x,axis=0))
    ratio=(d[::2].mean()+.01)/(d[1::2].mean()+.01)
    g=np.abs(np.diff(x,2,axis=0))
    f=(g/(.5+g.mean(0))).mean(1)
    ft=np.fft.rfft(np.pad(f-f.mean(),1))*np.exp(-1j*np.pi*np.arange(257)/512)
    q=np.arange(24,256)
    strength=np.abs(ft.real)-.55*np.abs(ft.imag)
    cand=[(256,99.)] if ratio<.83 else []
    for top in q[np.argsort(-strength[q])]:
        s=int(512-top if ft[top].real>0 else top)
        if 200<=s<=488:cand.append((s,strength[top]))
        if len(cand)==5:break
    err=[]
    for s,mag in cand:
        for k in ['cubic','linear']:
            mat,_=basis(s,k)
            r=mat@unroll(x,s,k)-x
            e=np.sqrt(np.mean(np.minimum(r*r,16.))*512/(512-s))
            err.append((e+.0005*s-.0008*mag,e,k,s))
        if min(err)[1]<.385 and mag>=36:break
    _,e,k,s=min(err)
    if e>(.8 if s==256 and ratio<.83 else .46):return 512,'none',e
    return s,k,e
def project(rgb,s,k):
    x=np.frombuffer(rgb,np.uint8).reshape(512,512,3)
    if s==512:return x
    y=unroll(x.reshape(512,-1),s,k).reshape(s,512,3).transpose(1,0,2)
    y=unroll(y.reshape(512,-1),s,k).reshape(s,s,3).transpose(1,0,2)
    return np.clip(np.rint(y),0,255).astype('uint8')
def pad(x):
    b=(512-len(x))//2;c=512-len(x)-b
    return np.pad(x,((b,c),(b,c),(0,0)),mode='reflect').tobytes()
def invert(rgb):
    s,k,e=estimate(rgb)
    return pad(project(rgb,s,k)),s,k,e
