"""CPU review only, cached callback. Excludes decoding, first detector and peer inference."""
from verify10 import *
def bench(s):
    export(s)
    t,X,P=load(s,'t');a=np.memmap(s/'t-views.rgb',dtype='u1',mode='r').reshape(3,len(t),-1)
    rows=[]
    for fam,ix in group(t,'t'):
        data=[a[1,i].tobytes() for i in ix]
        for h,d in enumerate(D):
            def cb(name,ids):return P[ix[ids],1,D.index(name)]
            for md in ['base','near','score','value','remove6']:
                ts=time.perf_counter()
                z,ask=review(P[ix,1,h],d,md,buffers=data,callback=cb,directory=s/'plugin')
                dt=time.perf_counter()-ts
                rows.append(dict(det=d,family=fam,method=md,n=len(z),n_ask=len(ask),elapsed=dt,ms=1000*dt/len(z)))
    pd.DataFrame(rows).to_csv(s/'timing.csv',index=False)
    print(pd.DataFrame(rows).groupby('method').ms.agg(['mean','median']).round(4))
if __name__=='__main__':bench(Path(sys.argv[1]))
