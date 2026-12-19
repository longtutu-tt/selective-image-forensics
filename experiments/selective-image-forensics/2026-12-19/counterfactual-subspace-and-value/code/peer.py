"""Standalone picker for aligned P(fake) columns. No weights, no GPU or fitting."""
import numpy as np
D=['drct','bfree','resnetnd','dda']
def logit(p):
    a=np.clip(p,1e-6,1-1e-6)
    return np.log(a/(1-a))
def check(p):
    p=np.asarray(p,float)
    if not np.all((0<=p)&(p<=1)):raise ValueError('expected finite probabilities')
    return p
def fuse(p,q):
    return logit(check(p))+.5*np.clip(logit(check(q)),-6,6)>=0
def shortlist(p):
    a=check(p)
    if a.ndim!=1:raise ValueError('expected one column')
    return np.argsort(abs(logit(a)),kind='stable')[:len(a)//10]
def review(p,peer_score):
    """peer_score is a callable taking selected indices and returning only their probabilities."""
    p=check(p);sel=shortlist(p);out=p>=.5
    if len(sel):
        q=check(peer_score(sel))
        if q.shape!=sel.shape:raise ValueError('unaligned peer scores')
        out[sel]=fuse(p[sel],q)
    return out,sel
def choose(prob,y,names=D):
    x=check(prob);y=np.asarray(y)
    if x.shape!=(len(y),len(names)) or not len(x) or not np.all((y==0)|(y==1)) or len(set(names))!=len(names) or len(names)<2:raise ValueError('expected aligned scores, names and binary labels')
    rows=[];mapping={};strong={}
    for i,d in enumerate(names):
        p=x[:,i];b=(p>=.5)==y
        rank=np.argsort(np.argsort(abs(logit(p)),kind='stable'))
        w=np.exp(-rank/(.1*len(p)));w/=w.sum()
        rr=[]
        for j,t in enumerate(names):
            if d==t:continue
            q=x[:,j];r=fuse(p,q)==y
            rr.append(dict(det=d,peer=t,n=len(y),peer_acc=100*((q>=.5)==y).mean(),
                fix=100*w@(r&~b),harm=100*w@(~r&b),utility=100*w@(r.astype(float)-b),
                effective=1/(w@w)))
        mapping[d]=min(rr,key=lambda r:(-r['utility'],r['peer']))['peer']
        strong[d]=min(rr,key=lambda r:(-r['peer_acc'],r['peer']))['peer']
        rows.extend(rr)
    return mapping,strong,rows
