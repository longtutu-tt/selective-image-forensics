"""Runtime for the residual route. No second detector. Inputs must be 512x512 RGB bytes."""
from probe import descriptor,logit,np,Path
from micro import pixels_descriptor
def score(x,par):
    return np.clip((np.asarray(x)-par['center'])/par['scale'],-5,5)@par['weight']+par['bias']
def rerank(p,z):
    a=np.asarray(p,float);k=int((a>=.5).sum())
    rank=np.argsort(-(logit(a)+.5*np.tanh(z)),kind='stable')
    out=np.zeros(len(a),bool);out[rank[:k]]=True
    return out
def review(buffers,p,mode='fixed',path=None):
    a=np.asarray(p,float)
    if a.ndim!=1 or len(buffers)!=len(a) or not np.all((a>=0)&(a<=1)):raise ValueError('expected aligned P(fake)')
    if mode not in ('fixed','free','single'):raise ValueError('mode')
    s=logit(a)
    ii=np.where(abs(s)<=.5)[0] if mode=='single' else np.argsort(abs(s),kind='stable')[:len(a)//10]
    q=a>=.5
    if not len(ii):return q,ii,np.empty(0)
    with np.load(path or Path(__file__).with_name('light.npz')) as par:
        extract=pixels_descriptor if len(par['center'])==39 else descriptor
        z=score(np.stack([extract(buffers[i]) for i in ii]),par)
        if z.ndim==2:z=np.logaddexp.reduce(z,axis=-1)-np.log(z.shape[-1])
    q[ii]=rerank(a[ii],z) if mode=='fixed' else s[ii]+.5*np.tanh(z)>=0
    return q,ii,z
