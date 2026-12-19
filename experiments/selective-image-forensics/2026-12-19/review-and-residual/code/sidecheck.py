from sidecar import *
import sys,time,pandas as pd
s=Path(sys.argv[1]);r=s/'results';a=pd.read_csv(r/'side-cases.csv.gz')
out=[]
for t in ['h','i']:
    n=len(pd.read_csv(s/f'{t}.csv'));views=a[a.tag==t].view.unique()
    inp=np.memmap(s/f'{t}-views.rgb',mode='r',dtype='u1',shape=(len(views),n,512*512*3))
    for j,v in enumerate(views):
        buffers=[b.tobytes() for b in inp[j]]
        for d in D:
            q=a[(a.tag==t)&(a.view==v)&(a.det==d)]
            begin=time.perf_counter();pred,ii=run_side(buffers,q['first'].to_numpy(),d,r)
            ms=(time.perf_counter()-begin)*1e3
            assert np.array_equal(pred,q.aligned) and np.array_equal(np.sort(ii),np.flatnonzero(q.selected))
            out.append(dict(tag=t,det=d,view=v,checked=n,selected=len(ii),ms=ms,ms_amortized=ms/n,ms_selected=ms/len(ii)))
df=pd.DataFrame(out);df.to_csv(r/'side-check.csv',index=False)
print(df[['checked','selected']].sum(),df[['ms_selected','ms_amortized']].median())
