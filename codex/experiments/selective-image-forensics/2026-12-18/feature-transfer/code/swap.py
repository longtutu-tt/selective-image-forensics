"""Label-free, batch-only inference and retrospective analysis."""
import numpy as np
def exchange(first,reviewed,ranking,groups=None):
    first=np.asarray(first,int);reviewed=np.asarray(reviewed,bool);ranking=np.asarray(ranking,float)
    if groups is None:groups=np.zeros(len(first),int)
    groups=np.asarray(groups)
    if not (first.shape==reviewed.shape==ranking.shape==groups.shape and first.ndim==1):raise ValueError('array shape')
    if not np.isin(first,[0,1]).all() or not np.isfinite(ranking[reviewed]).all():raise ValueError('invalid input')
    q=first.copy()
    for g in np.unique(groups[reviewed]):
        m=np.flatnonzero(reviewed&(groups==g))
        k=int(first[m].sum())
        ix=m[np.lexsort((m,-first[m],-ranking[m]))]
        q[m]=0
        q[ix[:k]]=1
    assert q.sum()==first.sum() and not np.any(q[~reviewed]!=first[~reviewed])
    return q

def apply_batch(params,scores,buffers,groups=None):
    import sparse
    b=[];h=[];r=[]
    for s,buf in zip(scores,buffers,strict=True):
        z=sparse.review(params,s,buf)
        b.append(z['base']);h.append(z['reviewed']);r.append(z.get('head_score',0))
    return exchange(b,h,r,groups)

def run(s,tag):
    from test_heads import dataset,read,stats,compare,dump,json,SEED,lp,DETS,OLD
    out=s/'results';rows=read(out/(tag+'-cases.csv'))
    vec,meta=dataset(s,tag)
    if tag=='oldB':fmt=np.array(['unknown']*len(meta))
    else:fmt=np.array([r['fmt'] for r in meta])
    data=[];pairs=[];cases=[];perf=[]
    par=json.loads((out/'frozen.json').read_text());five=json.loads((out/'control.json').read_text())
    for d in DETS:
        z=[r for r in rows if r['detector']==d];n=len(z)
        assert [r['id'] for r in meta]==[r['id'] for r in z]
        def col(k):return np.array([int(r[k]) for r in z])
        y=col('y');b=col('base');hard=col('hard')==1
        p=np.array([float(r['score']) for r in z])
        score=np.array([float(r['decision_margin']) for r in z])
        v=vec['target'];loc=v@np.array(par[d]['plain_pooled']['w'])[1:]
        f=five[d]['five']['w'];small=lp(p)*f[0]+v@np.array(f[1:12])
        perm=np.random.default_rng(SEED).permutation(n)
        pr=dict(base=b,plain=col('plain_pooled'),swap=exchange(b,hard,score),local=exchange(b,hard,loc),
                five=exchange(b,hard,small),fmt=exchange(b,hard,score,fmt),
                seq128=exchange(b,hard,score,np.arange(n)//128),rand128=exchange(b,hard,score,perm//128),
                rand32=exchange(b,hard,score,perm//32))
        for k,q in pr.items():
            m=stats(y,b,q,hard)
            if k!='plain':assert m['fp']-sum((y==0)&(b==1))==m['fn']-sum((y==1)&(b==0))
            data.append(dict(dataset=tag,detector=d,method=k,**m))
            if k in ['swap','rand128','rand32','seq128','fmt']:
                print(tag,d,k,m['changes'],m['net'],round(m['ba']*100,2))
        for k,q in pr.items():
            if k!='base':
                for j in (['base','plain'] if k!='plain' else ['base']):
                    pairs.append(dict(dataset=tag,detector=d,baseline=j,method=k,**compare(y,pr[j],q)))
        for i,r in enumerate(z):
            cases.append(dict(detector=d,id=r['id'],**{k:t[i] for k,t in pr.items()}))
        for src in sorted(set(r['source'] for r in z)):
            m=np.array([r['source']==src for r in z])
            for k,q in pr.items():
                perf.append(dict(dataset=tag,source=src,detector=d,method=k,**stats(y[m],b[m],q[m],hard[m])))
    for key,vals in [('cases',cases),('pairs',pairs),('metrics',data),('sources',perf)]:dump(out/(tag+'-swap-'+key+'.csv'),vals)
if __name__=='__main__':
    import sys
    from pathlib import Path
    for tag in sys.argv[2:]:run(Path(sys.argv[1]),tag)
