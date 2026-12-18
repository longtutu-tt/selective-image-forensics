"""Numpy-only forensic heads. Label 1 means generated, input p is P(fake)."""
from micro import *
DNAME=['drct','bfree','resnetnd','dda']
def linear(x,w):return x@w[:-1]+w[-1]
def inputs(z,m):
    x=encode(z,m);pr=soft(x,m)
    mu,iv,tr,cf,e=restore(x,pr,m)
    return {'x':x,'pr':pr,'mean':mu,'iv':iv,'tr':tr,'cf':cf,'entropy':e,'joint':np.c_[x,iv,tr-x,pr,e],
            'postonly':np.c_[x,pr,e],'invonly':np.c_[x,iv]}
def local(q,m):
    return np.stack([linear(q[k],m['head_native']) for k in ('x','mean','iv','tr')]+[linear(q['x'],m['head_aug'])]+[linear(q[k],m['head_'+k]) for k in ('joint','postonly','invonly')],1)
def gateinp(kind,ell,h,q,offset):
    a=np.clip(ell,-8,8);b=np.sign(ell+1e-12)
    raw=np.clip(h[:,4],-5,5)
    v=np.c_[a,np.tanh(a),abs(a),b]
    if kind=='scalar':return v
    if kind=='plain':return np.c_[v,raw,np.tanh(raw)]
    j=np.clip(h[:,5],-5,5);gain=np.clip(h[:,2]-h[:,0],-3,3)
    r=q['cf'].mean(1);e=q['entropy']
    u=np.abs(q['iv']-q['x']).mean(1)
    if kind=='postonly':
        j=h[:,6].clip(-5,5);gain=0*gain;r=0*r+.8;u=0*u
    if kind=='invonly':
        j=h[:,7].clip(-5,5);r=0*r+.8;e=0*e;offset=0*offset;q=dict(q,pr=q['pr']*0)
    return np.c_[v,raw,np.tanh(raw),j,np.tanh(j),gain,offset,r,e,u,
                 j*(r-.8),e*j,e*a,u*a,u*j,b*gain,b*offset,q['pr'],q['pr']*j[:,None],q['pr']*a[:,None]]
def scoutinp(ell,probe):
    a=ell.clip(-8,8);b=np.where(ell>=0,1.,-1.)
    return np.c_[a,np.abs(a),np.tanh(a),b,probe,probe*b[:,None]]
def ranking(key,rate):
    return np.argsort(key,kind='stable')[:int(len(key)*rate+1e-10)]
def routed(ell,gain,scope=.3,cap=.1,order=None):
    n=len(ell);ii=ranking(abs(ell),scope)
    if order is not None:ii=ii[np.argsort(-order[ii],kind='stable')[:int(n*cap)]]
    else:ii=ii[np.argsort(-gain[ii],kind='stable')[:int(n*cap)]]
    flip=np.zeros(n,bool);flip[ii]=gain[ii]>0
    return (ell>=0)^flip
def evaluate(z,first,d,m,probe=None):
    i=DNAME.index(d);ell=logit(np.asarray(first,dtype=float));b=ell>=0
    q=inputs(z,m);h=local(q,m)
    off=q['pr']@m['bias'][i]
    out=dict(base=b,see=ell-off>=0,hard=ell-m['bias'][i,q['pr'].argmax(1)]>=0,
             bounded=ell+.5*h[:,5].clip(-1,1)>=0)
    for method in ('scalar','plain','postonly','invonly','joint'):
        post=linear(gateinp(method,ell,h,q,off),m['gate_'+method][i])
        gain=np.where(b,-1.,1.)*(2*sigmoid(post)-1)
        out[method]=routed(ell,gain)
        out[method+'_10']=routed(ell,gain,.1)
    out['all']=post>=0
    out['g30']=routed(ell,gain,.3,.3)
    out['k']=b.copy();ii=ranking(abs(ell),.3);out['k'][ii]=False
    out['k'][ii[np.argsort(-post[ii],kind='stable')[:b[ii].sum()]]]=True
    if probe is not None:
        o=linear(scoutinp(ell,probe),m['scout'][i])
        out['scout']=routed(ell,gain,.2,1/15,o)
    return out,gain,post,h,q
def score_one(rgb,model,first=None,detector=None):
    """Standalone classifier if first is omitted, exact early exit otherwise."""
    if first is not None:
        ell=float(logit(float(first)))
        if abs(ell)>.5:return {'fake':ell>=0,'used_tiles':0}
    z=pixels_descriptor(rgb)[None];q=inputs(z,model);h=local(q,model)[0,5]
    return {'fake':bool(h>=0 if first is None else ell+.5*np.clip(h,-1,1)>=0),
            'local_logit':float(h),'used_tiles':16,'posterior':q['pr'][0].tolist()}
def batch(buffers,first,d,m,strategy='joint'):
    """Scores are available before extraction. Preserves input ordering for ties."""
    a=np.asarray(first,float);e=logit(a);b=e>=0
    assert len(a)==len(buffers) and np.all(np.isfinite(a)) and np.all((a>=0)&(a<=1))
    assert strategy in ('joint','joint_10','plain','plain_10','scalar','scalar_10','k')
    ix=ranking(abs(e),.1 if strategy.endswith('_10') else .3)
    if not len(ix):return b
    z=np.stack([pixels_descriptor(buffers[i]) for i in ix])
    i=DNAME.index(d);q=inputs(z,m);h=local(q,m);off=q['pr']@m['bias'][i]
    kind='joint' if strategy=='k' else strategy.split('_')[0]
    post=linear(gateinp(kind,e[ix],h,q,off),m['gate_'+kind][i])
    if strategy=='k':
        count=b[ix].sum();b[ix]=False;b[ix[np.argsort(-post,kind='stable')[:count]]]=True
    else:
        g=np.where(b[ix],-1.,1.)*(2*sigmoid(post)-1)
        a=np.argsort(-g,kind='stable')[:len(b)//10]
        b[ix[a]]^=g[a]>0
    return b
