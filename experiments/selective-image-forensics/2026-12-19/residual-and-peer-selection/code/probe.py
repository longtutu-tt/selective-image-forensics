"""Paired grid probes. Pixel-aligned readout in the interior of each patch."""
from sidecar import *
def phase(buf):
    a=tiles(buf); gray=np.asarray(Image.fromarray(a).convert("L"))
    def unpack(x):
        return x.reshape(4,64,4,64).transpose(0,2,1,3).reshape(16,64,64)
    raw=unpack(gray)
    shifted=np.roll(raw,(4,4),(1,2)).reshape(4,4,64,64).transpose(0,2,1,3).reshape(256,256)
    full=Image.fromarray(np.vstack([gray,shifted]))
    def center(x):return x[:,12:52,12:52].astype('f',order='C')
    def mean(x):return x.mean((1,2))
    def rms(x):return np.sqrt(mean(x*x)+.02)
    def cor(x,y):return mean(x*y)/(rms(x)*rms(y))
    def pair(x):
        return .5*(cor(x[:,1:],x[:,:-1])+cor(x[:,:,1:],x[:,:,:-1]))
    def high(x):return x[:,1:-1,1:-1]-.25*(x[:,2:,1:-1]+x[:,:-2,1:-1]+x[:,1:-1,2:]+x[:,1:-1,:-2])
    def lg(x):return np.log(.05+x)
    g=center(raw);h=high(g);levels=lg(rms(h));ss=[];r=[]
    for q in (95,75,50):
        b=io.BytesIO();full.save(b,'JPEG',quality=q)
        with Image.open(b) as im:out=np.asarray(im)
        u=g-center(unpack(out[:256]));v=g-center(np.roll(unpack(out[256:]),(-4,-4),(1,2)))
        du=high(u);dv=high(v);d=u-v;w=.5*(u+v)
        z=np.stack([lg(rms(u))-lg(rms(v)),lg(rms(d))-lg(rms(w)),cor(u,v),
            cor(du,dv),pair(u)-pair(v),pair(d),pair(w),
            cor(du,h)-cor(dv,h),cor(du+dv,h),cor(du-dv,h),
            lg(rms(d))-levels,lg(rms(w))-levels],1)
        ss.append(z);r.append((d,w))
    for i,j in ((0,1),(1,2)):
        ss.append(np.stack([cor(a,b) for a,b in zip(r[i],r[j])],1))
    z=np.concatenate(ss,axis=1)
    order=levels.argsort()
    return np.r_[z.mean(0),z.std(0),z[order[8:]].mean(0)-z[order[:8]].mean(0)]
def descriptor(buf):
    return np.r_[pixels_descriptor(buf),residual(buf),phase(buf)]
