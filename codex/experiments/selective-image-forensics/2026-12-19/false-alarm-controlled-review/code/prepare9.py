import numpy as np,pandas as pd,shutil,sys,json
from pathlib import Path
from peer import D
from side9 import par,project,raw
V=['native','recode','webp']
K=['bicubic','bilinear','lanczos']
def external(s):
    src=s.parent/'phase8'
    dst=s/'frozen';dst.mkdir(exist_ok=True)
    for which,names in [('frozen',['a-models.npz','conditional.npz','texture.npz','map.json','route.npz','public256.csv']),('results',['switch.npz'])]:
        for n in names:shutil.copyfile(src/which/n,dst/n)
    for k in ['n','q']:
        a=s.parent/('phase7' if k=='n' else 'phase8')/'bank'
        for v in ['.npy','.csv','-hashes.csv','-chain.csv']+['-'+d+'.csv' for d in D]:
            shutil.copyfile(a/(k+v),s/'bank'/(k+v))
def project9(s,o):
    o.mkdir(exist_ok=True,parents=True)
    a=s/'bank';f=s/'frozen';models=par(f)
    tt=pd.read_csv(a/'q.csv');q=np.load(a/'q.npy')
    i,j=[tt[tt.y==v].sort_values('pair').index.to_numpy() for v in [0,1]]
    assert np.array_equal(tt.id.iloc[i],pd.read_csv(a/'sham.csv').id)
    sham=np.load(a/'sham.npy');ref=q[i];edit=q[j]
    beta=project(ref.reshape(-1,16,25),sham[:,0].reshape(-1,16,25),models)
    np.save(o/'slope.npy',beta)
    out=[]
    for v,view in enumerate(V):
        x=raw(ref[:,v],models,beta);y=raw(edit[:,v],models,beta)
        for h,k in enumerate(K):
            z=raw(sham[:,h,v],models,beta)
            for method in x:
                out.append(pd.DataFrame(dict(view=view,kernel=k,method=method,pair=range(240),origin=x[method],sham=z[method],edit=y[method])))
    scores=pd.concat(out,ignore_index=True);scores.to_csv(o/'sham-scores.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    g=np.random.default_rng(9951);W=g.multinomial(240,np.ones(240)/240,5000)/240;rows=[]
    for (v,k,m),z in scores.groupby(['view','kernel','method']):
        for b,r in [('edit','origin'),('sham','origin'),('edit','sham')]:
            dif=(z[b]-z[r]).to_numpy();rate=(dif>0)+.5*(dif==0)
            lo,hi=np.quantile(100*W@rate,[.025,.975])
            rows.append(dict(view=v,kernel=k,method=m,comp=b+'-'+r,rate=100*rate.mean(),lo=lo,hi=hi,mean=dif.mean(),median=np.median(dif)))
    pd.DataFrame(rows).to_csv(o/'sham.csv',index=False)
if __name__=='__main__':
    s=Path(sys.argv[1]);external(s);project9(s,s/'results')
