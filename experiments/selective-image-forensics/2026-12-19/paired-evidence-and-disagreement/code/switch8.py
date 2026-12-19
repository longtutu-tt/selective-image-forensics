"""Select a single frozen peer before requesting any peer output."""
from peer import D,check,shortlist,fuse,logit,choose
from route import features
from micro import pixels_descriptor
from pathlib import Path
import numpy as np
def logistic(z,y):
    # MAP with shrinkage, two pseudo-observations of each class at mean features.
    # If no disagreement occurred there is no evidence to prefer a challenger.
    x=np.c_[np.ones(len(z)),z];b=np.zeros(x.shape[1])
    pen=np.full(len(b),32.);pen[0]=0.
    x=np.vstack([x,np.tile(np.eye(1,len(b)),(4,1))]);y=np.r_[y,0,0,1,1]
    for _ in range(50):
        p=1/(1+np.exp(-np.clip(x@b,-30,30)))
        h=x.T@((p*(1-p))[:,None]*x)+np.diag(pen+1e-9)
        step=np.linalg.solve(h,x.T@(p-y)+pen*b);b-=step
        if np.max(abs(step))<1.e-8:break
    return b
def fit(P,y,X,d,base):
    p=P[:,D.index(d)];default=fuse(p,P[:,D.index(base)])
    mu=X.mean(0);sd=X.std(0).clip(1e-6)
    z=features(p,X,mu,sd)
    names=sorted(set(D)-{d,base});W=[];nums=[]
    for j in names:
        pred=fuse(p,P[:,D.index(j)])
        dis=pred!=default
        win=pred[dis]==y[dis]
        W.append([logistic(z,dis),logistic(z[dis],win)])
        nums.append([len(y),int(dis.sum()),int(win.sum())])
    return dict(mu=mu,sd=sd,base=np.array(base),names=np.array(names),W=np.array(W),counts=np.array(nums))
def pick(p,x,par):
    z=np.c_[np.ones(len(p)),features(p,x,par['mu'],par['sd'])]
    probs=1/(1+np.exp(-np.clip(np.einsum('ni,jki->njk',z,par['W']),-30,30)))
    q,v=probs[:,:,0],probs[:,:,1]
    g=q*(2*v-1)
    names=np.where(g.max(1)>0,par['names'][g.argmax(1)],str(par['base']))
    return names,g,q,v
def get(file,d):
    with np.load(file,allow_pickle=False) as a:
        return {k[len(d)+1:]:a[k] for k in a.files if k.startswith(d+'_')}
def review(buffers,p,d,get_scores,path=None):
    p=check(p);ii=shortlist(p);out=p>=.5
    if d not in D or len(buffers)!=len(p):raise ValueError('inputs')
    if not len(ii):return out,ii,np.array([],dtype=str)
    par=get(path or Path(__file__).with_name('switch.npz'),d)
    x=np.stack([pixels_descriptor(buffers[i]) for i in ii])
    chosen=pick(p[ii],x,par)[0]
    for peer in np.unique(chosen):
        ids=ii[chosen==peer]
        q=check(get_scores(str(peer),ids))
        if q.shape!=ids.shape:raise ValueError('peer response length')
        out[ids]=fuse(p[ids],q)
    return out,ii,chosen
