"""Stratified bootstrap that recomputes the hard-set quota and reranks inside each draw."""
import numpy as np,csv,sys
from pathlib import Path
def read(f):
    with f.open(encoding='utf8') as stream:return list(csv.DictReader(stream))
def run(root,tags):
    rows=[]
    for tag in tags:
        allcases=read(root/(tag+'-cases.csv'))
        out=read(root/(tag+'-swap-cases.csv'))
        for d in ['bfree','drct']:
            z=[r for r in allcases if r['detector']==d]
            def col(k):return np.array([int(r[k]) for r in z])
            y=col('y');h=col('hard')==1;b=col('base');old=col('plain_pooled')
            m=np.array([float(r['decision_margin']) for r in z])
            order=np.lexsort((np.arange(len(z)),-b,-m))
            where=np.empty(len(z),int);where[order]=np.arange(len(z))
            rng=np.random.default_rng(20261218)
            t0=np.where(y==0)[0];t1=np.where(y==1)[0]
            n0=len(t0);n1=len(t1)
            scale=.5*(1/n0+1/n1)
            def outcome(i):
                j=i[h[i]]
                k=int(b[j].sum())
                q=j[np.argpartition(where[j],k-1)[:k]] if k else []
                gain=int(y[q].sum()-y[j][b[j]==1].sum())
                f=int(np.sum((old[i]!=y[i])&(y[i]==0))-np.sum((b[i]!=y[i])&(y[i]==0)))
                g=int(np.sum((old[i]!=y[i])&(y[i]==1))-np.sum((b[i]!=y[i])&(y[i]==1)))
                return 2*gain,scale*gain,2*gain+f+g,scale*gain+.5*(f/n0+g/n1)
            obs=outcome(np.arange(len(z)))
            a=np.array([int(r['swap']) for r in out if r['detector']==d])
            assert obs[0]==sum(y!=b)-sum(y!=a)
            boot=np.array([outcome(np.concatenate([rng.choice(t0,n0),rng.choice(t1,n1)])) for _ in range(5000)])
            lo,hi=np.quantile(boot,[.025,.975],axis=0)
            for j,base in [(0,'base'),(2,'plain')]:
                rows.append(dict(dataset=tag,detector=d,baseline=base,method='swap',delta=obs[j],lo=lo[j],hi=hi[j],ba_diff=obs[j+1],ba_lo=lo[j+1],ba_hi=hi[j+1]))
            print(tag,d,obs[0],lo[0],hi[0],flush=True)
    with (root/'rerank-ci.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2:] or ['oldB','wild','extra','tellif','hold','holdjpg','seal'])
