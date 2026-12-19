"""Independent row-level accounting and runtime checks on saved outputs."""
from pathlib import Path
import numpy as np,pandas as pd,sys,time,json
from peer import D,review as companion,choose
from light import review
from probe import descriptor
def verify(s):
    a=s/'bank';o=s/'results';total=0;n=0
    for file in ('','l-'):
        cases=pd.read_csv(o/f'{file}cases.csv.gz')
        tab=pd.read_csv(o/f'{file}metrics.csv')
        if file:
            cases['view']=tab['view']='recode';cases['tag']=tab['tag']='l'
        for (key,v,d),t in cases.groupby(['tag','view','det']):
            z=tab[(tab.tag==key)&(tab.view==v)&(tab.det==d)]
            first=(t.p.to_numpy()>=.5);y=t.y.to_numpy()
            assert np.array_equal(t.base,first)
            assert t.selected.sum()==len(t)//10
            for entry in z.itertuples():
                pred=t[entry.method].to_numpy()
                err=np.abs(y-pred);prev=first!=y
                fp=err[y==0].sum();fn=err[y==1].sum()
                fixed=(1-err)[prev].sum();lost=err[~prev].sum()
                assert np.allclose([fp,fn,fixed,lost,100*(1-err.mean()),100*(fixed-lost)/len(y),pred.sum(),100*fp/(y==0).sum(),100*fn/y.sum()],
                  [entry.fp,entry.fn,entry.fix,entry.harm,entry.acc,entry.gain,entry.nfake,entry.fpr,entry.fnr])
                total+=1
            n+=len(t)
    print('metrics',total,'decisions',n)
    cal=pd.read_csv(a/'calibration.csv').iloc[:256]
    ma,_,_=choose(cal[D],cal.y);assert ma==json.loads((o/'pairs.json').read_text())['256']
    print('picker verified')
def runtime(s):
    a=s/'bank';o=s/'results';times=[];cal=pd.read_csv(a/'calibration.csv').iloc[:256]
    v=cal[D].to_numpy();yy=cal.y.to_numpy()
    t0=time.perf_counter()
    for _ in range(100):ma,_,_=choose(v,yy)
    pre_ms=(time.perf_counter()-t0)*10
    for tag in 'jkl':
        tab=pd.read_csv(o/('l-cases.csv.gz' if tag=='l' else 'cases.csv.gz'))
        if tag=='l':tab['view']='recode'
        else:tab=tab[tab.tag==tag]
        for j,view in enumerate(tab.view.unique()):
            group=tab[tab.view==view];n=len(group)//4
            blobs=np.memmap(s/f'{tag}-views.rgb',mode='r',dtype='u1').reshape(-1,n,512*512*3)[j]
            t0=time.perf_counter()
            for d in D:
                z=group[group.det==d];p=z.p.to_numpy()
                q=group[group.det==ma[d]].p.to_numpy()
                pred,idx=companion(p,lambda ii:q[ii])
                assert np.array_equal(pred,z.chosen)
                for model,m in ([('light','main'),('mixture','mix')] if tag=='l' else [('light','main')]):
                    for mode,col in [('fixed',m),('single',m+'_single' if tag=='l' else 'single'),('free',m+'_free' if tag=='l' else 'free')]:
                        if mode=='free':continue
                        start=time.perf_counter()
                        res,ids,aux=review(blobs,p,mode,o/f'{model}.npz')
                        elapsed=(time.perf_counter()-start)*1000
                        assert np.array_equal(res,z[col])
                        if mode=='fixed':
                            assert np.array_equal(ids,idx)
                            free=p>=.5;free[ids]=np.log(np.clip(p[ids],1e-6,1-1e-6)/(1-np.clip(p[ids],1e-6,1-1e-6)))+.5*np.tanh(aux)>=0
                            assert np.array_equal(free,z[m+'_free' if tag=='l' else 'free'])
                        times.append(dict(tag=tag,view=view,det=d,model=model,mode=mode,n=n,count=len(ids),elapsed=elapsed,ms_input=elapsed/n,ms_case=elapsed/max(1,len(ids)),picker_ms=pre_ms))
            print(tag,view,round(time.perf_counter()-t0,2),flush=True)
    pd.DataFrame(times).to_csv(o/'runtime.csv',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1]);verify(s)
    if 'rgb' in sys.argv:runtime(s)
