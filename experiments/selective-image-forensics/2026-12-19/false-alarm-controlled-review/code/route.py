"""Per-image choice. Only selected peer scores are requested by review()."""
from peer import *
from micro import pixels_descriptor
from pathlib import Path
def features(p,x,mu,sd,only=False):
    l=logit(p);f=np.c_[np.tanh(l),np.tanh(abs(l)),np.sign(l),l.clip(-4,4)/4]
    if only:return f
    v=((x-mu)/sd).clip(-4,4)
    return np.c_[f,v,v*np.sign(l[:,None])]
def fit_one(P,y,X,d,only=False):
    i=D.index(d);p=P[:,i];ys=np.asarray(y);n=len(p)
    order=np.argsort(np.argsort(abs(logit(p)),kind='stable'))
    w=np.exp(-order/(.2*n));w/=w.sum()
    mu=X.mean(0);sd=X.std(0).clip(1e-6)
    z=features(p,X,mu,sd,only)
    h0=w@z;h=z-h0
    cand=sorted(set(D)-{d})
    targets=np.stack([(fuse(p,P[:,D.index(t)])==ys).astype(float)-((p>=.5)==ys) for t in cand],axis=1)
    W=np.linalg.solve(h.T@(w[:,None]*h)+.5*np.eye(h.shape[1]),h.T@(w[:,None]*targets))
    return dict(mu=mu,sd=sd,coef=W,bias=w@targets-h0@W)
def prefer(p,x,d,par,only=False):
    z=features(p,x,par['mu'],par['sd'],only)
    score=z@par['coef']+par['bias']
    names=np.array(sorted(set(D)-{d}));return names[score.argmax(1)],score.max(1),score
def review(buffers,p,d,get_scores,path=None,positive_only=False,agree_path=None,fallback=None):
    """get_scores(name, indices) returns P(fake) in requested order."""
    p=check(p);out=p>=.5;ii=shortlist(p)
    if d not in D or len(p)!=len(buffers):raise ValueError('invalid detector or inputs')
    if not len(ii):return out,ii,np.empty(0,dtype=str),np.empty(0)
    with np.load(path or Path(__file__).with_name('route.npz')) as f:
        par={k[len(d)+1:]:v for k,v in f.items() if k.startswith(d+'_')}
    x=np.stack([pixels_descriptor(buffers[i]) for i in ii])
    choices,gain,_=prefer(p[ii],x,d,par)
    if agree_path is not None:
        if positive_only or fallback not in set(D)-{d}:raise ValueError('valid fallback required for consensus')
        with np.load(agree_path) as f:
            other={k[len(d)+1:]:v for k,v in f.items() if k.startswith(d+'_')}
        alt,_,_=prefer(p[ii],x,d,other)
        disagree=alt!=choices
        choices[disagree]=fallback;gain[disagree]=np.nan
    if positive_only:choices[gain<=0]=''
    for name in np.unique(choices):
        if not name:continue
        ids=ii[choices==name];q=check(get_scores(str(name),ids))
        if q.shape!=ids.shape:raise ValueError('peer score length')
        out[ids]=fuse(p[ids],q)
    return out,ii,choices,gain
