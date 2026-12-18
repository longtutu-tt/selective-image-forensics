"""Experimental batch fallback, no test labels are accessed by the algorithm."""
from routing import *
def review(p,run_peer,budget=.10,local=None):
    p=np.asarray(p,dtype=float)
    if not len(p) or not np.isfinite(p).all() or (p<0).any() or (p>1).any() or not 0<budget<=1:raise ValueError('invalid batch')
    n=len(p);m=int(n*budget+.5)
    q=(p>=.5).astype(int)
    if not m:return q,np.array([],int),'empty',None
    order=np.argsort(p,kind='stable')
    check=min(int(q.sum()),n-int(q.sum()))<.10*n
    idx=order[((np.arange(m)+.5)*n/m).astype(int)] if check else candidates(p,budget)
    a=np.asarray(run_peer(idx),dtype=float)
    if a.shape!=(m,) or (a<0).any() or (a>1).any() or not np.isfinite(a).all():raise ValueError('invalid peer scores')
    if not check:
        q[idx]=(logit(p[idx])+.5*np.clip(logit(a),-6,6)>=0)
        return q,idx,'confidence',None
    binary=(a>=.5);k=int(sum(binary));auc=None
    if min(k,m-k)>=2:
        v=p[idx];auc=float(((v[binary,None]>v[~binary])+.5*(v[binary,None]==v[~binary])).mean())
        if auc>=.65:
            count=int(n*k/m+.5)
            q[:]=0
            if local is None:
                rank=np.argsort(-p,kind='stable')
                q[rank[:count]]=1
            else:
                rank=np.argsort(-p,kind='stable')
                q[rank[:count]]=1
                cut=min(n-1,count)
                sel=np.argsort(abs(logit(p)-logit(p[rank[cut]])),kind='stable')[:int(n*.30+.5)]
                q=assign(q,sel,logit(p[sel])+2*(percentile(local[sel])-.5))
            return q,idx,'threshold',auc
    q[idx]=binary.astype(int)
    return q,idx,'sample_only',auc

def run_rescue(s,tag,detectors):
    from explore import parse,OPS,SEED,dump,altmetric
    rows,y,loc,scores=parse(s,tag,detectors)
    n=len(y);allids=np.arange(n)
    perm=np.random.default_rng(SEED).permutation(n)
    ratios={'full':allids}
    count=min(sum(y==0),sum(y==1))//9
    for k in [1,5,9]:
        selectids=np.r_[perm[y[perm]==0][:count*(10-k)],perm[y[perm]==1][:count*k]]
        ratios[str(k*10)]=np.sort(selectids)
    results=[];cases=[]
    for j,op in enumerate(OPS+['mixed']):
        which=np.full(n,j) if j<10 else perm%10
        a={k:v[which,allids] for k,v in scores.items()}
        for d,p in a.items():
            peer='bfree' if d=='dda' else 'dda'
            if peer not in a:continue
            for mode,subset in ratios.items():
                yr=y[subset];b=(p[subset]>=.5).astype(int);aux=a[peer][subset]
                for budget in ([5,10,20] if mode=='full' else [10]):
                    q,idx,action,auc=review(p[subset],lambda ix:aux[ix],budget/100)
                    usual=vote(p[subset],candidates(p[subset],budget/100),aux)
                    methods=dict(rescue=q,confidence=usual)
                    if mode=='full' and budget==10:
                        for key in ['real','pair']:
                            ev=loc[key][which,allids][subset]
                            methods[key]=review(p[subset],lambda ix:aux[ix],budget/100,ev)[0]
                        if op!='mixed':
                            cases.extend(dict(id=rows[i]['id'],view=op,det=d,sampled=int(i in idx),
                                         **{k:t[i] for k,t in methods.items()}) for i in subset)
                    for k,u in methods.items():
                        results.append(dict(tag=tag,view=op,det=d,peer=peer,ai_pct=mode,budget=budget,
                            route=action if k!='confidence' else 'confidence',method=k,auc=auc if k!='confidence' else None,
                            base_fp=int(sum((yr==0)&(b==1))),base_fn=int(sum((yr==1)&(b==0))),**altmetric(yr,b,u,0,len(idx))))
    dest=s/'results'
    dump(dest/(tag+'-rescue.csv'),results);dump(dest/(tag+'-rescue-cases.csv'),cases)
    for d in detectors:
        t=[r for r in results if r['det']==d and r['budget']==10 and r['ai_pct']=='full' and r['method']=='rescue' and r['view']!='mixed']
        if t:print(tag,d,round(float(np.mean([r['gain_pp'] for r in t])),2),[r['route'][:1] for r in t])
if __name__=='__main__':
    import sys
    from compare import DETS
    for t in sys.argv[2:]:run_rescue(Path(sys.argv[1]),t,DETS)
