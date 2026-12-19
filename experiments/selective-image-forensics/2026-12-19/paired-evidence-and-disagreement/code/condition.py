"""One-class conditional residual tests. At inference every image is scored independently."""
from patches import *
from peer import check,logit,shortlist
from pathlib import Path
def design(z,method):
    c,d,r=errfeat(z);w=spatial()
    items=[c,c*c]
    if method not in ['no_d','content']:
        items+=[d,(w@d),d*d]
    if method not in ['no_n','content']:
        neigh=w@r
        items+=[neigh,neigh*neigh,neigh*c[...,:1]]
    if method=='blank':return np.ones(z.shape[:2]+(1,))
    return np.concatenate(items,-1)
def moments(x):
    return x.mean(0),x.std(0).clip(1e-6)
def std(x,mu,sd):
    return ((x-mu)/sd).clip(-6.,6.)
def precision(x):
    co=x.T@x/len(x);return np.linalg.inv(.85*co+.15*np.eye(len(co)))
def quad(r,m):return ((r@m)*r).mean(-1)
def raw_anomaly(x,p):
    if p['method']=='r39':
        t=std(raw39(x),p['loc'],p['sd'])
        return np.log(quad(t,p['iv'])+1.e-5)
    z=std(np.asarray(x,float),p['loc'],p['sd'])
    h=std(design(z,p['method']),p['xmu'],p['xsd'])
    err=z[...,13:]-h@p['coef']-p['bias']
    q=quad(err/p['scale'],p['iv'])
    return np.log(.5*q.mean(1)+.5*np.sort(q,1)[:,-4:].mean(1)+1e-5)
def infer(x,p,side='both'):
    u=(raw_anomaly(x,p)-p['med'])/p['mad']
    if side=='upper':return u
    if side=='lower':return -u
    return (abs(u)-p['center'])/p['spread']
def fit(x,cal,method='conditional'):
    x=np.asarray(x,float)
    if method=='r39':
        t=raw39(x);loc,sd=moments(t);iv=precision(std(t,loc,sd))
        p=dict(method=method,loc=loc,sd=sd,iv=iv)
    else:
        loc,sd=moments(x.reshape(-1,25))
        z=std(x,loc,sd);r=z[...,13:].reshape(-1,12)
        u=design(z,method).reshape(len(r),-1);mu,scale=moments(u)
        h=std(u,mu,scale);hm=h.mean(0);h-=hm
        a=np.linalg.solve(h.T@h+.05*len(h)*np.eye(h.shape[1]),h.T@r)
        b=r.mean(0)-hm@a
        diff=r-(h+hm)@a-b;rs=diff.std(0).clip(1.e-6)
        p=dict(method=method,loc=loc,sd=sd,xmu=mu,xsd=scale,coef=a,bias=b,scale=rs,iv=precision(diff/rs))
    score=raw_anomaly(cal,p);med=np.median(score);mad=1.4826*np.median(abs(score-med))+1e-8
    u=abs(score-med)/mad
    p.update(med=med,mad=mad,center=np.median(u),spread=np.std(u)+1e-8)
    return p
def rerank(p,z):
    p=np.asarray(p);b=p>=.5
    order=np.argsort(-(logit(p)+.5*np.tanh(z)),kind='stable')
    out=np.zeros_like(b);out[order[:b.sum()]]=True
    return out
def review(buffers,p,mode='fixed',path=None,side='both'):
    if side not in ('both','lower','upper'):raise ValueError('side')
    p=check(p)
    if len(buffers)!=len(p) or mode not in ['fixed','single','free']:raise ValueError('invalid mode or buffer count')
    ii=shortlist(p) if mode!='single' else np.flatnonzero(abs(logit(p))<=.5)
    out=p>=.5
    if len(ii)==0:return out,ii,np.empty(0)
    with np.load(path or Path(__file__).with_name('conditional.npz')) as f:
        par=dict(f);par['method']=str(par['method'])
    z=infer(np.stack([local(buffers[i]) for i in ii]),par,side)
    out[ii]=rerank(p[ii],z) if mode=='fixed' else logit(p[ii])+.5*np.tanh(z)>=0
    return out,ii,z
