"""Exploratory checks decided after reviewing the fixed main experiment."""
from study import *
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
def cap(scores,keep,n):
    # Allow at most n false positives in a specified real calibration set, without splitting ties.
    vals=np.sort(scores[keep])[::-1]
    if n==0:return np.nextafter(vals[0],np.inf)
    if n>=len(vals):return vals[-1]
    return np.nextafter(vals[n],np.inf) if vals[n-1]==vals[n] else (vals[n-1]+vals[n])/2
def train_lr(x,y,sub,query):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500,tol=1.e-7))
    model.fit(x[sub],y[sub])
    return model.predict_proba(x[query])[:,1]
def check(root,out):
    rows=read(root/'manifest.csv')
    g,y,a,ref,bl=metadata(rows)
    b=(~a)&(g!='synthbuster')
    cal=a&~ref
    fs=dict(np.load(root/'pooled.npz'))
    for r,z in zip(rows[a.sum():],read(root/'drct-b.csv')):
        assert r['id']==z['id']
        r['drct']=z['center']
    caps=[];routes=[];comparison=[];by_source=[];abst=[];routes_sum=[]
    for det in ['bfree','drct']:
        p=np.array([float(t[det]) for t in rows])
        base=(p>=.5).astype(int)
        h=abs(p-.5)<=cut(p,a)
        ix=np.flatnonzero(b)
        results,use=fit_heads(fs,p,cal&h,~ref,y,SEED)
        clean=cal.copy();clean[use]=False
        # Compare at constant false positive counts in development and in a retrospective ROC reading.
        for src in ['primary']+PRIMARY:
            test=b if src=='primary' else b&(g==src)
            for mode,cm in [('development',clean),('test_ROC_only',test)]:
                idx=cm&h&(y==0)
                budget=int(sum(idx&(p>=.5)))
                for k,q in results.items():
                    t=cap(q,idx,budget)
                    pred=np.where(h,q>=t,base)
                    caps.append(dict(detector=det,set=src,threshold_from=mode,method=k,
                                threshold=t,reference_n=idx.sum(),reference_fp=budget,
                                **aggregate(pred,test,y,base,h)))
        for g0 in PRIMARY:
            real=(g==g0)&cal&(y==0)
            hard_test=(g==g0)&b&h
            for key in ('direct_target','stable_target','error_target','signed_target'):
                r=fs[key]
                for condition in ['all_real','sent_real']:
                    sel=real if condition=='all_real' else real&h
                    pv=pvalues(r,sel)
                    lo=pvalues(-r,sel)
                    for tail,ps in [('high',pv),('low',lo),('both',2*np.minimum(lo,pv))]:
                        n0=hard_test&(y==0); n1=hard_test&(y==1)
                        by_source.append(dict(detector=det,source=g0,stat=key,cal=condition,tail=tail,
                              real_cal=sel.sum(),real_test=n0.sum(),fake_test=n1.sum(),
                              flagged_real=sum(n0&(ps<=.05)),flagged_fake=sum(n1&(ps<=.05))))
        for name,mask in [('all_real',cal&(y==0)),('hard_real',cal&h&(y==0))]:
            pv=pvalues(fs['stable_target'],mask)
            conflict=b&h&((pv<=.05)!=(p>=.5))
            alt=np.zeros(len(y),bool)
            alt[ix[np.argsort(abs(p[ix]-.5))[:conflict.sum()]]]=True
            for policy,reject in [('conflict',conflict),('near_threshold',alt)]:
                keep=b&~reject
                abst.append(dict(detector=det,cal=name,policy=policy,retained=keep.sum(),
                      coverage=keep.sum()/b.sum(),error=sum(keep&(base!=y)),risk=np.mean(base[keep]!=y[keep]),
                      rejected_real=sum(reject&(y==0)),rejected_fake=sum(reject&(y==1))))
        # 128 labels sampled across all scores, cross-fitted gain estimates and frozen routing on B.
        lp=logit(p)
        router=np.stack([lp,abs(lp),p,abs(p-.5)],axis=1)
        k=round(.2*len(ix))
        for trial in range(30):
            seed=SEED+trial
            train=np.random.default_rng(seed).choice(np.flatnonzero(cal),128,replace=False)
            for key,cols in [('recal',[lp]),('patch',[lp,fs['stable_target']]),('direct',[lp,fs['direct_target']])]:
                x=np.stack(cols,axis=1)
                est=np.zeros(len(train))
                for tr,va in KFold(n_splits=4,shuffle=True,random_state=seed).split(train):
                    est[va]=train_lr(x,y,train[tr],train[va])
                target=(base[train]!=y[train]).astype(float)-((est>=.5)!=y[train]).astype(float)
                reg=make_pipeline(StandardScaler(),Ridge(alpha=10.))
                reg.fit(router[train],target)
                priority=reg.predict(router[ix])
                q=train_lr(x,y,train,ix)
                for policy,order in [('gain',np.argsort(-priority,kind='stable')),
                                    ('nearest',np.argsort(abs(p[ix]-.5),kind='stable')),
                                    ('random',np.random.default_rng(seed+900).permutation(len(ix))),
                                    ('all',np.arange(len(ix)))]:
                    op=order if policy=='all' else order[:k]
                    sent=np.zeros(len(p),bool);sent[ix[op]]=True
                    new=base.copy();new[ix[op]]=q[op]>=.5
                    routes.append(dict(detector=det,review=key,gate=policy,seed=seed,
                                  **aggregate(new,b,y,base,sent)))
        # descriptive comparison of the raw error with the first score.
        for s in PRIMARY:
            for typ,sel in [('all',b),('hard',b&h),('easy',b&~h)]:
                ind=sel&(g==s)
                for stat in ['error_target','stable_target','direct_target']:
                    x=fs[stat]
                    comparison.append(dict(detector=det,source=s,scope=typ,stat=stat,
                        real_n=sum(ind&(y==0)),real_median=np.median(x[ind&(y==0)]),
                        fake_n=sum(ind&(y==1)),fake_median=np.median(x[ind&(y==1)]),
                        auc=auc(y[ind],x[ind])))
    for det in ['bfree','drct']:
        for k in ['recal','patch','direct']:
            for policy in ['gain','nearest','random','all']:
                v=[r for r in routes if r['detector']==det and r['review']==k and r['gate']==policy]
                nets=np.array([r['net'] for r in v])
                routes_sum.append(dict(detector=det,review=k,gate=policy,k=v[0]['sent'],median=np.median(nets),
                    q25=np.quantile(nets,.25),q75=np.quantile(nets,.75),positive=sum(nets>0),
                    median_fp=np.median([r['fp'] for r in v]),median_fn=np.median([r['fn'] for r in v])))
    for title,t in [('fixed_fp',caps),('source_reference',by_source),('routing',routes),('routing_summary',routes_sum),
                    ('error_breakdown',comparison),('matched_rejection',abst)]:save(out/(title+'.csv'),t)

if __name__=='__main__':check(Path(sys.argv[1]),Path(sys.argv[2]))
