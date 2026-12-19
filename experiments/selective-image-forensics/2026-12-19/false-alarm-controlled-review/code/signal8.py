"""Project a frozen real-only conditional readout onto successively richer proxies."""
import numpy as np
from condition import moments,std,infer,raw39,design,quad,rerank
from micro import BLOCKS
from patches import local
from pathlib import Path
from peer import check,shortlist
C=[0,1,2,3,7,8,26,27,28,29,33,34]
H=[j+off for off in [0,13,26] for j in [4,5,6,9,10,11,12]]
def texture(x,m):
    u=std(raw39(x)[:,C],m['mu'],m['sd'])
    return np.c_[u,u*u]@m['beta']+m['bias']
def regress(x,target):
    mu,sd=moments(x)
    z=std(x,mu,sd);z=np.c_[z,z*z]
    center=z.mean(0);z-=center
    b=np.linalg.solve(z.T@z+.05*len(z)*np.eye(z.shape[1]),z.T@target)
    return dict(mu=mu,sd=sd,beta=b,bias=target.mean()-center@b)
def component(x,m):
    u=std(raw39(x)[:,H],m['mu'],m['sd'])
    return np.c_[u,u*u]@m['beta']+m['bias']
def project(train,cal,cond,tex):
    target=infer(train,cond,'lower')-texture(train,tex)
    m=regress(raw39(train)[:,H],target)
    r=infer(cal,cond,'lower')-texture(cal,tex)-component(cal,m)
    m.update(med=np.median(r),spread=r.std().clip(1e-6))
    return m
def evidence(x,cond,tex,m):
    u=infer(x,cond,'lower')
    c=texture(x,tex);d=component(x,m)
    return dict(lower=u,texture=c,processing=d,combined=c+d,left=(u-c-d-m['med'])/m['spread'])
def patch_score(x,p):
    z=std(np.asarray(x,float),p['loc'],p['sd'])
    h=std(design(z,p['method']),p['xmu'],p['xsd'])
    err=z[...,13:]-h@p['coef']-p['bias']
    return -np.log(quad(err/p['scale'],p['iv'])+1e-5)
def readpar(file):
    with np.load(file,allow_pickle=False) as p:return dict(p)
def review(buffers,p,method='lower',directory=None):
    p=check(p);ii=shortlist(p);out=p>=.5
    if len(p)!=len(buffers):raise ValueError('length')
    if not len(ii):return out,ii,np.array([])
    a=Path(directory or Path(__file__).parent)
    x=np.stack([local(buffers[i]) for i in ii])
    par=[readpar(a/f'{t}.npz') for t in ['conditional','texture','projection']]
    z=evidence(x,*par)[method]
    out[ii]=rerank(p[ii],z)
    return out,ii,z
