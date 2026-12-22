"""Cross-source and processing summaries. All values in percentage points, equal cell weights."""
from compare import *
def avg(rows,k):return float(np.mean([float(a[k]) for a in rows]))
def runextras(s):
    out=s/'results';mix=[];res=[];peer=[];slices=[];perf=[];directions=[]
    for tag in TAGS:
        for su in ['mixed','flex-mixed','route-mixed','rescue']:
            for r in read(out/f'{tag}-{su}.csv'):
                if su=='rescue':res.append(r);continue
                if su=='route-mixed':
                    if r['method'] not in ['single','confidence_10','real_10','anchor_10','pair_10','random_10']:continue
                    r['scheme']='balanced_mix';r['batchsize']='128' if r['view']=='mixed128' else 'full'
                if int(r['batchsize'])>=300 if r['batchsize']!='full' else False:r['batchsize']='full'
                mix.append(r)
        for r in read(out/f'{tag}-metrics.csv'):
            if r['method'] in MAIN:perf.append(r)
        for r in read(out/f'{tag}-ranktest.csv'):
            directions.append(r)
    peer=read(out/'peer-matrix.csv')
    for name,tags in [('ABC',TAGS[:3]),('BC',TAGS[1:3])]+[(k,[k]) for k in TAGS]:
        for data,label,keys in [(peer,'pairs',['first','peer']),(mix,'mixed',['scheme','batchsize','method']),
                        (perf,'budget',['budget','method']),(res,'rescue',['ai_pct','budget','method'])]:
            groups=collections.defaultdict(list)
            for r in data:
                if r['tag'] not in tags or (label=='rescue' and r['view']=='mixed'):continue
                groups['|'.join(r[k] for k in keys)].append(r)
            for key,v in groups.items():
                a=np.asarray([float(r['gain_pp']) for r in v])
                slices.append(dict(group=name,table=label,setting=key,cells=len(v),gain_pp=a.mean(),pos=sum(a>1e-7),zero=sum(abs(a)<=1e-7),neg=sum(a< -1e-7),
                           worst=a.min(),acc=avg(v,'acc'),ba=avg(v,'ba'),extras_pct=100*avg([dict(k=float(r.get('nextra','0'))/int(r['n'])) for r in v],'k')))
    dump(out/'additional.csv',slices)
    by=[]
    for tag in TAGS:
        for m in MAIN:
            r=[i for i in directions if i['tag']==tag and i['method']==m]
            tot=lambda k:sum(int(i[k]) for i in r)
            n=tot('pairs')
            if n:by.append(dict(tag=tag,method=m,n=n,first=tot('first')/n,local=tot('local')/n,ties=tot('ties')))
    dump(out/'pair-summary.csv',by)
    # Resampled disparities for the single, fully pointwise gate. Cluster all views within each image.
    records=[];contrasts=[];rng=np.random.default_rng(SEED)
    for tag in TAGS:
        y=np.array([int(r['y']) for r in read(s/f'{tag}.csv')])
        preds=np.stack([np.array([float(r['p']) for r in read(s/f'{tag}-{d}.csv')]).reshape(10,len(y)) for d in DETS])
        err=(preds>=.5)!=y
        err=err.astype(float)
        def effect(p,u):
            from flex import logit
            flag=(p>=.1)&(p<=.9)
            q=np.where(flag,logit(p)+.5*np.clip(logit(u),-6,6)>=0,p>=.5)
            return q,flag
        result,extra=effect(preds,preds[[2,2,0,2]])
        t=err-(result!=y).astype(float)
        for op in range(10):
            for i,d in enumerate(DETS):
                r=next(r for r in read(out/f'{tag}-route-metrics.csv') if r['det']==d and r['method']=='single' and r['view']==OPS[op])
                assert int(r['net'])==int(t[i,op].sum()) and int(r['nextra'])==int(extra[i,op].sum())
        for mode in ['FPR','FNR','gain','queries','compared_to_full']:
            mask=y==0 if mode=='FPR' else y==1 if mode=='FNR' else y>=0
            f=extra.astype(float) if mode=='queries' else ((preds+preds[[2,2,0,2]]>=1)!=y).astype(float)-(result!=y) if mode=='compared_to_full' else t
            v=f[:,:,mask].mean((0,1))*100
            draws=np.array([rng.choice(v[y[mask]==label],(2000,sum(y[mask]==label))).mean(1) for label in np.unique(y[mask])]).mean(0)
            contrasts.append(dict(group=tag,metric=mode,value=v.mean(),lo=np.quantile(draws,.025),hi=np.quantile(draws,.975)))
            if tag in TAGS[:3]:records.append((mode,draws,v.mean()))
    for mode in sorted(set(k for k,_,_ in records)):
        z=np.mean([a for k,a,v in records if k==mode],axis=0)
        contrasts.append(dict(group='ABC',metric=mode,value=np.mean([v for k,a,v in records if k==mode]),lo=np.quantile(z,.025),hi=np.quantile(z,.975)))
    dump(out/'single-effects.csv',contrasts)
if __name__=='__main__':runextras(Path(sys.argv[1]))
