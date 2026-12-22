"""Real-only difference projection and offline re-scoring."""
import numpy as np
from signal8 import texture,readpar
from condition import infer,raw39
from pathlib import Path
def par(f):
    allm=readpar(f/'a-models.npz')
    return (readpar(f/'conditional.npz'),readpar(f/'texture.npz'),{k[5:]:v for k,v in allm.items() if k.startswith('r39__')})
def project(real,null,params):
    # Regression through the origin on Q no-edit changes. No edited targets.
    c=params[0];x=raw39(real);sd=x.std(0).clip(1e-6)
    u=(raw39(null)-x)/sd
    y=infer(null,c,'lower')-infer(real,c,'lower')
    lam=.05*np.trace(u.T@u)/u.shape[1]
    b=np.linalg.solve(u.T@u+max(lam,1e-8)*np.eye(u.shape[1]),u.T@y)/sd
    return b
def raw(x,params,beta):
    c,t,r=params
    z=infer(x,c,'lower')
    return dict(lower=z,texture=texture(x,t),r39=infer(x,r,'lower'),contrast=z-raw39(x)@beta)
def loc(z):
    v=np.median(z);return np.array([v,max(1.4826*np.median(np.abs(z-v)),1.e-5)])
def standard(z,m):
    return (z-m[0])/m[1]
