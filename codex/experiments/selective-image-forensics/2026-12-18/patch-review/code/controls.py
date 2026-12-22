"""Exploratory low-cost controls at a development-set false-positive budget."""
from diagnostics import *
def run(root,out):
    rows=read(root/'manifest.csv')
    g,y,a,r,bl=metadata(rows)
    for row,d in zip(rows[a.sum():],read(root/'drct-b.csv')):
        assert row['id']==d['id'];row['drct']=d['center']
    raw=np.load(root/'tiles.npz')['z']
    table=[];preds=[]
    for hold in ['pooled']+PRIMARY:
        fs=dict(np.load(root/(hold+'.npz')))
        ref=r&(g!=hold)&(y==0)
        loc,scale=medscale(raw[ref].reshape(-1,13))
        st=np.clip((raw-loc)/scale,-8,8)
        # Preserve feature identity. Compare 11 matched dimensions and their contextual residuals.
        compare=defaultdict(list)
        for start in range(0,len(raw),128):
            batch=st[start:start+128]
            _,diff,ps=context(batch)
            ids=np.argsort(-diff,axis=1,kind='stable')[:,:16]
            z=batch[:,:,2:]
            rerr=np.abs(z-ps[-1])
            for name,col in [('raw11',z),('recon11',rerr)]:
                compare[name].append(np.median(col,axis=1))
                compare[name+'_16'].append(np.median(np.take_along_axis(col,ids[:,:,None],axis=1),axis=1))
        parts={k:np.concatenate(v) for k,v in compare.items()}
        parts['raw11_and_recon11']=np.column_stack([parts['raw11'],parts['recon11']])
        for det in ['bfree','drct']:
            p=np.array([float(t[det]) for t in rows]);base=(p>=.5).astype(int)
            train=a&(g!=hold)
            h=abs(p-.5)<=cut(p,train)
            b=~a&(g!='synthbuster')
            test=b if hold=='pooled' else b&(g==hold)
            use=np.random.default_rng(SEED).choice(np.flatnonzero(train&~r&h),128,replace=False)
            eligible=train&~r&h&(y==0)
            eligible[use]=False
            scenes=set(bl[use][g[use]=='synthbuster'])
            eligible&=~((g=='synthbuster')&np.isin(bl,list(scenes)))
            budget=int(sum(eligible&(p>=.5)))
            idx=np.flatnonzero(test&h)
            lp=logit(p)
            allz=np.median(raw,axis=1)
            for name,col in [*parts.items(),('gradient',allz[:,0]),('residual',allz[:,2]),
                             ('global_medians',allz),('direct_all',fs['direct_all']),
                             ('direct_random',fs['direct_random']),('direct',fs['direct_target']),
                             ('patch',fs['stable_target']),('signed',fs['signed_target']),
                             ('raw_error',fs['error_target']),('both',np.c_[fs['direct_target'],fs['stable_target']])]:
                x=np.column_stack([lp,col])
                head=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500,tol=1.e-7))
                head.fit(x[use],y[use])
                score=p.copy()
                score[~r]=head.predict_proba(x[~r])[:,1]
                t=cap(score,eligible,budget)
                pred=np.where(h,score>=t,base)
                ss=PRIMARY if hold=='pooled' else [hold]
                macro=np.mean([auc(y[idx][g[idx]==s],score[idx][g[idx]==s]) for s in ss])
                for source in (['primary']+PRIMARY if hold=='pooled' else [hold]):
                    mask=test if source=='primary' else test&(g==source)
                    table.append(dict(hold=hold,detector=det,head=name,set=source,
                               local_coeff=head[-1].coef_[0,1] if x.shape[1]==2 else '',threshold=t,
                               auc_hard=macro if source=='primary' else auc(y[mask&h],score[mask&h]),
                               **aggregate(pred,mask,y,base,h)))
                if hold=='pooled':
                    for j in idx:preds.append(dict(detector=det,id=rows[j]['id'],head=name,score=score[j],threshold=t,decision=pred[j]))
    save(out/'fp_controls.csv',table);save(out/'fp_controls_cases.csv',preds)

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
