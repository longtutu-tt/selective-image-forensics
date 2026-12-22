from train4 import *
from plugin import *
from lattice import invert
from period import phase
def bench(s):
    r=s/'results';m=readmodel(r/'compact.npz')
    a=np.memmap(s/'ext-views.rgb',mode='r',dtype='u1',shape=(2,600,STEP))
    buf=[b.tobytes() for b in a[1,:120]]
    q=soft(encode(pixels_descriptor(buf[0]),m),m)
    out=[]
    for k,fn in [('tiles16',pixels_descriptor),('inverse',invert),('period',phase),('standalone',lambda b:score_one(b,m)),
        ('posterior_bias',lambda b:debias(b,.44,'bfree',m)),('filter_only',lambda b:pixel_restore(b,q,m['filters']))]:
        fn(buf[0]);samples=[]
        for b in buf:
            t=time.perf_counter();fn(b);samples.append(1e3*(time.perf_counter()-t))
        out.append(dict(name=k,n=len(samples),mean=np.mean(samples),median=np.median(samples),p90=np.quantile(samples,.9)))
    rows,z,probe=data4(s,'ext')
    a=np.memmap(s/'ext-views.rgb',mode='r',dtype='u1',shape=(2,600,STEP))
    buf=[b.tobytes() for b in a[1]]
    z1=np.stack([pixels_descriptor(b) for b in buf])
    assert np.array_equal(z1,z[:,1])
    n=0
    for d in MODELS:
        p=evidence(s,'ext',d,rows)[:,1]
        v=evaluate(z[:,1],p,d,m,probe[:,1])[0]
        for method in ['joint','joint_10','k','plain']:
            pred=batch(buf,p,d,m,method)
            assert np.array_equal(v[method],pred);n+=len(pred)
        for j in range(600):
            assert v['bounded'][j]==score_one(buf[j],m,p[j])['fake'];n+=1
    print('verified',n);dump(r/'speed.csv',out);print(out)
if __name__=='__main__':bench(Path(sys.argv[1]))
