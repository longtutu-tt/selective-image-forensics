"""Real-only reviewer. Inference uses NumPy and Pillow. No detector-specific parameters."""
import json,hashlib
import numpy as np
from pathlib import Path
from PIL import Image
import sparse
def load_real(path=None):
    f=Path(path) if path is not None else Path(__file__).with_name('real.json')
    return json.loads(f.read_text(encoding='utf8'))
def distances(vec,params):
    # Last axis indexes the 10 possible processing conditions on real photos.
    center=np.asarray(params['centers']);scale=np.asarray(params['scales'])
    x=np.clip((np.asarray(vec)[...,None,:]-center)/scale,-10,10)
    err=np.sqrt(np.maximum(0,np.einsum('...vi,vij,...vj->...v',x,np.asarray(params['precision']),x)))
    return (err-np.array(params['offset']))/np.array(params['spread'])
def percentile(x):
    if len(x)==0:return np.array([],dtype=float)
    a=np.argsort(x,kind='stable');v=x[a]
    ranks=np.empty(len(a),float)
    left=np.searchsorted(v,v,'left')
    right=np.searchsorted(v,v,'right')
    ranks[a]=(left+right)/(2*len(a))
    return ranks
def candidates(p,budget=.3):
    p=np.asarray(p,dtype=float)
    if p.ndim!=1 or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not 0<=budget<=1:raise ValueError('invalid score or budget')
    return np.argsort(abs(p-.5),kind='stable')[:int(np.floor(len(p)*budget+.5))]
def decide(p,ids,evidence,weight=.5):
    p=np.asarray(p,dtype=float)
    q=(p>=.5).astype(int)
    k=int(q[ids].sum())
    if k==0 or k==len(ids):return q
    if len(evidence)!=len(ids) or not np.isfinite(evidence).all():raise ValueError('invalid local evidence')
    s=percentile(p[ids])+weight*percentile(np.asarray(evidence))
    order=np.lexsort((ids,-q[ids],-s))
    q[ids]=0;q[ids[order[:k]]]=1
    return q
def center(path):
    with Image.open(path) as im:
        if min(im.size)<512:raise ValueError('Use the same 512 RGB crop as in the detector pipeline')
        x=(im.width-512)//2;y=(im.height-512)//2
        return im.convert('RGB').crop((x,y,x+512,y+512)).tobytes()
def apply(paths,scores,params=None,budget=.3,reader=center):
    params=load_real() if params is None else params
    p=np.asarray(scores,dtype=float)
    if len(paths)!=len(p):raise ValueError('mismatched input lengths')
    keep=candidates(p,budget);ai=int(sum(p[keep]>=.5))
    base=(p>=.5).astype(int)
    if ai==0 or ai==len(keep):return base,keep
    features=np.stack([sparse.vector(reader(paths[i]),params)[1] for i in keep])
    evidence=distances(features,params).min(-1)
    q=decide(p,keep,evidence)
    return q,keep
