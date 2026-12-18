"""Public entry points. Use 512x512 RGB bytes and P(fake) from a frozen detector."""
from review import *
def debias(rgb,p,d,model):
    z=pixels_descriptor(rgb)[None];q=soft(encode(z,model),model)[0]
    bias=float(q@model['bias'][DNAME.index(d)])
    return dict(fake=bool(logit(float(p))>=bias),offset=bias,posterior=q.tolist())
def rerun(buffers,first,detector,mode='inverse',budget=.1):
    """detector is a user callback: list of RGB byte buffers -> P(fake) 1D array."""
    from lattice import invert
    assert mode in ('flip','inverse','effective','fallback')
    assert 0<=budget<=1
    a=np.asarray(first,float);assert a.ndim==1 and np.all((a>=0)&(a<=1)) and len(a)==len(buffers)
    v=logit(a);out=v>=0;ii=ranking(abs(v),budget);query=[];ids=[];trace=[]
    for i in ii:
        raw=buffers[i];side=512;kind='none';error=None
        if mode!='flip':
            alt,side,kind,error=invert(raw)
            if side==512 and mode=='effective':continue
        if mode=='flip' or (side==512 and mode=='fallback'):
            alt=np.frombuffer(raw,np.uint8).reshape(512,512,3)[:,::-1].tobytes()
        query.append(alt);ids.append(i);trace.append((int(i),side,kind,error))
    if ids:
        b=np.asarray(detector(query),float)
        if b.shape!=(len(ids),) or not np.all((b>=0)&(b<=1)):raise ValueError('Expected 1-D fake probabilities')
        out[ids]=(v[ids]+logit(b))>=0
    return out,trace
