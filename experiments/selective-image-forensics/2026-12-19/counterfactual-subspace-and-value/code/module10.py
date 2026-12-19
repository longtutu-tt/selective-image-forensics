"""Deployment and common score definitions. No test-time labels or additional networks in A."""
from pathlib import Path
import numpy as np
from peer import D,check,logit
from patches import local,raw39
from micro import pixels_descriptor
from condition import std,design,infer
V=['native','recode','webp']
A=['remove6','remove0','remove3','remove9','random6','keep6','lower','r39']
B=['value','score','near','zero','random','unit','full']
def threshold(z,alpha=.05):
    k=int(np.ceil((len(z)+1)*(1-alpha)))
    return float(np.sort(z)[k-1]) if k<=len(z) else np.inf
def scale(x):
    a,b=np.quantile(x,[.75,.95],axis=0)
    return np.stack([b,(b-a).clip(.05)])
def norm(x,sc):return (x-sc[0])/sc[1]
def loadfile(path):
    with np.load(path,allow_pickle=False) as d:return dict(d)
def errors(x,cond):
    z=std(np.asarray(x,float),cond['loc'],cond['sd'])
    h=std(design(z,cond['method']),cond['xmu'],cond['xsd'])
    return (z[...,13:]-h@cond['coef']-cond['bias'])/cond['scale']
def white(x,par,cond):
    return (errors(x,cond)-par['center'])@par['white']
def projection(md,par):
    if md=='random6':return par['random']
    if md=='keep6':return par['eig'][:,:6]
    return par['eig'][:,int(md[6:]):]
def energy(w):
    q=np.mean(w*w,axis=2)
    return -np.log(.5*q.mean(1)+.5*np.sort(q,axis=1)[:,-4:].mean(1)+1e-6)
def axis_scores(x,par,cond,r39,names=A):
    w=white(x,par,cond)
    out={}
    for md in names:
        if md=='lower':out[md]=infer(x,cond,'lower')
        elif md=='r39':out[md]=infer(x,r39,'lower')
        else:out[md]=energy(w@projection(md,par))
    return out
def adjust(x,params):return .5*np.tanh((x-params[0])/params[1])
def rawmargin(p,h,cfg):
    a,b=cfg['platt'][h]
    return a*logit(p)+b
def uscore(p,h,cfg):return norm(rawmargin(p,h,cfg),cfg['base'][:,h])
def combined(p,q,h,cfg):
    j=int(cfg['peer'][h])
    s=rawmargin(p,h,cfg)+.5*np.clip(rawmargin(q,j,cfg),-6,6)
    return norm(s,cfg['fuse'][:,h])
def basis(u,x,cfg,rich):
    z=u.clip(-6,6)
    knots=np.array([-4,-2,-1,-.5,-.2,0,.2,.5,1,2,4])
    core=np.c_[z,np.sign(z),abs(z),np.tanh(2*z),np.exp(-abs(z[:,None]-knots[None,:])/.45)]
    if not rich:return core
    xx=norm(x,cfg['stats']).clip(-3,3)
    return np.c_[core,xx,xx*np.sign(z[:,None])]
def priority(md,p,x,h,cfg):
    u=uscore(p,h,cfg)
    if md=='near' or md in A:return -abs(u)
    if md=='zero':return -abs(rawmargin(p,h,cfg))
    if md=='full':return np.zeros(len(p))
    if md=='random':return np.random.default_rng(10100+h+len(p)).random(len(p))
    t=basis(u,x,cfg,md!='score')
    return t@cfg['coef_'+md][h]+cfg['bias_'+md][h]
def pick(z,pct):
    if not 0<=pct<=100:raise ValueError('expected percentage in [0,100]')
    return np.argsort(-z,kind='stable')[:len(z)*pct//100]
def review(p,det,method='value',view='recode',pct=10,safe=False,buffers=None,callback=None,directory=None):
    """Return final labels and request indices. pct is 5,10 or 20. full requests 100%."""
    if det not in D or method not in A+B+['base'] or view not in V or pct not in [5,10,20]:raise ValueError('mode')
    p=check(p)
    if p.ndim!=1:raise ValueError('expected 1D scores')
    folder=Path(directory or Path(__file__).parent)
    cfg=loadfile(folder/(view+'.npz'));h=D.index(det)
    u=uscore(p,h,cfg)
    key=('safe_' if safe else 'cut_')+method+'_'+str(100 if method=='full' else pct)
    if method=='base':return u>cfg[key][h],np.empty(0,int)
    if len(p)==0:return np.empty(0,bool),np.empty(0,int)
    if method in A+['value','unit'] and (buffers is None or len(buffers)!=len(p)):raise ValueError('RGB length')
    x=np.stack([pixels_descriptor(b) for b in buffers]) if method in ['value','unit'] else None
    ix=pick(priority(method,p,x,h,cfg),100 if method=='full' else pct)
    if len(ix):
        if method in A:
            a=loadfile(folder/'subspace.npz');c=loadfile(folder/'conditional.npz');r=loadfile(folder/'r39.npz')
            xx=np.stack([local(buffers[j]) for j in ix])
            z=axis_scores(xx,a,c,r,[method])[method]
            u[ix]+=adjust(z,cfg['loc_'+method])
        else:
            if callback is None:raise ValueError('peer callback required')
            q=check(callback(D[int(cfg['peer'][h])],ix))
            if q.shape!=ix.shape:raise ValueError('unaligned peer scores')
            u[ix]=combined(p[ix],q,h,cfg)
    return u>cfg[key][h],ix
