"""A bounded second opinion with independent order-statistic calibration."""
import numpy as np
from peer import D,logit,check
from micro import pixels_descriptor
from patches import local
from side9 import par,raw,standard
from pathlib import Path
import route,switch8,json
A=['lower','texture','r39','contrast']
B=['strong','switch','dynamic','overlap','random']
def cut(score,alpha):
    n=len(score);k=int(np.ceil((n+1)*(1-alpha)))
    if k>n:return np.inf
    return float(np.sort(score)[k-1])
def bounds(u,h,threshold,cap=.1,order='high'):
    """All cases have intervals [u-h,u+h]. Unqueried cases take lower endpoint."""
    if not 0<=cap<=1 or h<0:raise ValueError('invalid budget or width')
    out=u-h>threshold
    eligible=np.flatnonzero((~out)&(u+h>threshold))
    key=-u if order=='high' else abs(u-threshold)
    ix=eligible[np.argsort(key[eligible],kind='stable')[:int(len(u)*cap)]]
    return out,ix,len(eligible)
def sizes(pilot):
    l=logit(pilot)
    q75,q95=np.quantile(l,[.75,.95],axis=0)
    return np.stack([q95,(q95-q75).clip(.25)])
def normalize(t,m):return (logit(t)-m[0])/m[1]
def overlap(p,x,det,scale,ref,acc):
    # Pilot includes only genuine examples. Estimate the local peer upper-tail score.
    h=D.index(det);mu=ref[:,4:].mean(0);sd=ref[:,4:].std(0).clip(1.e-5)
    def enc(a,b):
        return np.c_[a.clip(-4,4),((b-mu)/sd).clip(-3,3)/np.sqrt(39)]
    y=enc(ref[:,h],ref[:,4:]);z=enc(normalize(p,scale[:,h]),x)
    dist=(z*z).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*z@y.T
    nbr=np.argsort(dist,axis=1,kind='stable')[:,:40]
    risk=(ref[nbr,:4]>0).mean(1)
    score=acc[None,:]-risk;score[:,h]=-10
    return np.array(D)[score.argmax(1)]
def choose(md,det,p,X,scale,ref,acc,default,f):
    h=D.index(det)
    if md in ['strong','plattmix']:return np.repeat(default,len(p))
    if md=='switch':return switch8.pick(p,X,switch8.get(f/'switch.npz',det))[0]
    if md=='dynamic':return route.prefer(p,X,det,switch8.get(f/'route.npz',det))[0]
    if md=='overlap':return overlap(p,X,det,scale,ref,acc)
    raise ValueError(md)
def params(directory,view):
    with np.load(Path(directory)/(view+'.npz'),allow_pickle=False) as data:return dict(data)
def review(p,det,method,view='recode',alpha=5,budget=.10,buffers=None,callback=None,directory=None,order='high',blind=None):
    """p is the primary P(fake). alpha is a percent in {1,5,10}. Calls only selected peers."""
    p=check(p)
    if p.ndim!=1 or det not in D or method not in A+B[:-1]+['base','plattmix'] or alpha not in (1,5,10) or view not in ['native','recode','webp'] or order not in ['near','high']:raise ValueError('invalid setting')
    if not 0<=budget<=1:raise ValueError('budget')
    root=Path(directory or Path(__file__).parent)
    cfg=params(root,view);f=root/'frozen'
    h=D.index(det);scale=cfg['scale'];u=normalize(p,scale[:,h]);width=.5
    old=method=='plattmix'
    if old:
        a,b=cfg['platt'][h];u=a*logit(p)+b;width=3.
    threshold=cfg[f'cut_{alpha}_{method}'][h]
    if blind is not None:
        if view!='recode' or alpha!=5 or blind not in ['mixed','jpeg','envelope','tolerance'] or method not in ['base','strong','contrast','switch','overlap','plattmix']:raise ValueError('unknown blind policy')
        threshold=params(root,'blind')['cut_5_'+method+'_'+blind][h]
    if method=='base':return u>threshold,np.array([],int),np.array([],str)
    out,ix,_=bounds(u,width,threshold,budget,order)
    if not len(ix):return out,ix,np.array([],str)
    if method in A+['switch','dynamic','overlap'] and (buffers is None or len(buffers)!=len(p)):raise ValueError('aligned RGB buffers required')
    if method in A:
        x=np.stack([local(buffers[i]) for i in ix])
        v=raw(x,par(f),cfg['beta'])[method]
        out[ix]=u[ix]+.5*np.tanh(standard(v,cfg['loc_'+method]))>threshold
        return out,ix,np.array([],str)
    if callback is None:raise ValueError('missing peer callback')
    X=np.stack([pixels_descriptor(buffers[i]) for i in ix]) if method not in ['strong','plattmix'] else None
    picked=choose(method,det,p[ix],X,scale,cfg.get('ref'),cfg['acc'],str(cfg['default'][h]),f)
    for name in np.unique(picked):
        j=D.index(name);ids=ix[picked==name]
        q=check(callback(str(name),ids))
        if q.shape!=ids.shape or j==h:raise ValueError('peer scores')
        if old:
            a,b=cfg['platt'][j];mod=.5*np.clip(a*logit(q)+b,-6,6)
        else:mod=.5*np.tanh(normalize(q,scale[:,j]))
        out[ids]=u[ids]+mod>threshold
    return out,ix,picked
