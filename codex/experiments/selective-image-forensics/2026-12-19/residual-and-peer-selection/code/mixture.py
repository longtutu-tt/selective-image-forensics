"""Exploratory mixture of per-generator log likelihood ratios."""
from fit import *
def regress(a):
    arr=[np.load(a/f'{k}.npy') for k in dev];raw=np.vstack(arr)
    y=[pd.read_csv(a/f'{k}.csv').y.to_numpy() for k in dev]
    w=np.concatenate([.5/np.bincount(z)[z] for z in y])/len(y)
    y=np.concatenate(y);mu=w@raw.mean(1)
    sd=np.sqrt(w@((raw-mu)**2).mean(1)).clip(1.e-5)
    x=((raw-mu)/sd).clip(-5,5)
    delta=(x-x.mean(1,keepdims=True))[y==0].reshape(-1,249)
    rw=np.repeat(2*w[y==0]/3,3);u=delta[:,:39]
    op=np.linalg.solve(u.T@(rw[:,None]*u)+.1*np.eye(39),u.T@(rw[:,None]*delta[:,39:]))
    mat=np.eye(249);mat[:39,39:]=-op
    return mu,sd,mat[:,39:]
def fit_mix(a):
    mu,sd,m=regress(a);lab=pd.read_csv(a/'j.csv');gens=sorted(lab.src[lab.y==1].unique())
    x=np.load(a/'j.npy')[:,2];xs=((x-mu)/sd).clip(-5,5);models={}
    for key,w in [('mix',m),('unadjusted',np.eye(249)[:,39:]),('raw_mix',np.eye(249)[:,:39]),
                  ('multi_mix',np.eye(249)[:,39:129]),('phase_mix',np.eye(249)[:,129:]),('pooled',m)]:
        z=xs@w;w=w/z.std(0).clip(1e-5);z=xs@w
        center=z[lab.y==0].mean(0)
        mean=np.stack([z[lab.src==g].mean(0) for g in gens]) if key!='pooled' else z[lab.y==1].mean(0,keepdims=True)
        co=np.cov(z.T,ddof=0)+.3*np.eye(z.shape[1]);beta=np.linalg.solve(co,(mean-center).T)
        models[key]=dict(center=mu,scale=sd,weight=w@beta,bias=-.5*((mean+center)*beta.T).sum(1))
    return models,gens
def merge(t):
    return np.logaddexp.reduce(t,axis=-1)-np.log(t.shape[-1])
def infer(x,par):
    return merge(score(x,par))
