"""Only one detector at inference. No dependence on peer scores."""
import numpy as np
from micro import encode,restore,soft,logit,pixels_descriptor
from pathlib import Path
DETS=['drct','bfree','resnetnd','dda']
GROUPS={'detail':[0,1,2,7,12],'chroma':[3,11],'spatial':[4,5,6,8],'grid':[9,10]}
KEYS=['keep','flip','inverse','observed']+[name+str(r) for name in GROUPS for r in [50,100]]+['all50','all100']
def select(p):
    return np.argsort(abs(logit(np.asarray(p,float))),kind='stable')[:len(p)//10]
def design(p,z,side,fit,prior):
    """Inputs available before any second forward pass."""
    l=logit(p);b=l>=0
    sign=np.where(b,1.,-1.);x=encode(z,prior);pr=soft(x,prior)
    _,iv,_,trust,entropy=restore(x,pr,prior)
    w=prior['head_native'];raw=x@w[:-1]+w[-1]
    diff=(iv-x)*w[:-1];delta=[];f=[]
    for grp in GROUPS.values():
        mask=np.isin(np.arange(39)%13,grp)
        g=diff[:,mask].sum(1)
        delta.extend([.5*g,g])
        f.extend([(x[:,mask]@w[:-1][mask])*sign,g*sign,np.abs(iv[:,mask]-x[:,mask]).mean(1),trust[:,mask].mean(1)])
    total=diff.sum(1)
    values=raw[:,None]+np.stack([np.zeros(len(p))]+delta+[.5*total,total],1)
    local=(l[:,None]+.5*values.clip(-2,2))>=0
    u=np.abs(l).clip(0,5);ok=side!=512
    reduced=np.c_[u,np.tanh(u),sign,sign*np.tanh(u),ok,side/512,fit.clip(0,2),ok*sign]
    rich=np.c_[reduced,raw*sign,total*sign,entropy,pr,np.stack(f,axis=1)]
    return {'compact':reduced,'rich':rich,'margin':reduced[:,:4]},local
def predict(x,w):
    return np.clip(x@w[:-1]+w[-1],-1,1)
def decide(p,z,side,fit,prior,w,strategy='adaptive'):
    vectors,local=design(p,z,side,fit,prior)
    b=p>=.5
    model_name={'no_patch':'compact','margin':'margin'}.get(strategy,'rich')
    gains=predict(vectors[model_name],w)
    gains[side==512,1]=-2
    gains[:,2:]=np.where(local==b[:,None],-2,gains[:,2:])
    if strategy=='local':gains[:,:2]=-2
    if strategy in ['no_patch','margin','no_comp','no_comp_full']:gains[:,2:]=-2
    for special in GROUPS:
        if strategy=='minus_'+special:
            j=KEYS.index(special+'50')-1;gains[:,j:j+2]=-2
    if strategy=='observed_only':gains[:,3:]=-2
    if strategy=='all_or_none':gains[:,3:-2]=-2
    if strategy=='fixed_local':
        gains[:,:2]=-2;gains[:,3:]=-2
    winner=gains.argmax(1);best=gains.max(1)
    action=np.where(best>.02,winner+1,0)
    return action,best,local
def load(d,folder=None):
    folder=Path(folder) if folder else Path(__file__).parent
    prior=dict(np.load(folder/'prior.npz',allow_pickle=False))
    gates=dict(np.load(folder/'gates.npz',allow_pickle=False))
    return prior,gates[d+'_rich']
def run(buffers,first,detector,d,folder=None,local_only=False):
    from lattice import estimate,project,pad
    p=np.asarray(first,dtype=float)
    if p.ndim!=1 or len(p)!=len(buffers) or not np.all((0<=p)&(p<=1)):raise ValueError('P(fake) expected')
    prior,w=load(d,folder)
    result=p>=.5;ii=select(p);trace=[]
    if not len(ii):return result,trace
    z=np.stack([pixels_descriptor(buffers[i]) for i in ii])
    checks=[estimate(buffers[i]) for i in ii]
    side=np.array([v[0] for v in checks]);fit=np.array([v[2] for v in checks])
    action,best,local=decide(p[ii],z,side,fit,prior,w,'local' if local_only else 'adaptive')
    ids=[];alt=[]
    for j,i in enumerate(ii):
        code=action[j];raw=buffers[i]
        trace.append((int(i),KEYS[code],float(best[j])))
        if code==0:continue
        if code>=3:result[i]=local[j,code-3];continue
        if code==1:v=np.frombuffer(raw,np.uint8).reshape(512,512,3)[:,::-1].tobytes()
        else:v=pad(project(raw,side[j],checks[j][1]))
        ids.append(i);alt.append(v)
    if ids:
        q=np.asarray(detector(alt),float)
        if q.shape!=(len(ids),) or not np.all((q>=0)&(q<=1)):raise ValueError('bad scores')
        result[ids]=logit(p[ids])+logit(q)>=0
    return result,trace
