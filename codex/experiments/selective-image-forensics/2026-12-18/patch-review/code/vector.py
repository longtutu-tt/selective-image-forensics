"""Matched few-shot controls. Exports a compact model and cross-checks its predictions."""
from diagnostics import *
from plugin import review
def run(root,out):
    rows=read(root/'manifest.csv')
    g,y,a,r,bl=metadata(rows)
    for row,d in zip(rows[a.sum():],read(root/'drct-b.csv')):
        assert row['id']==d['id'];row['drct']=d['center']
    raw=np.load(root/'tiles.npz')['z']
    table=[];interval=[];plugin_cases=[]
    idx=random_indices(rows)
    ref=r&(y==0);b=(~a)&(g!='synthbuster')
    loc,scale=medscale(raw[ref].reshape(-1,13))
    st=np.clip((raw-loc)/scale,-8,8)
    compare=defaultdict(list)
    for start in range(0,len(raw),128):
        batch=st[start:start+128]; _,diff,ps=context(batch)
        ids=np.argsort(-diff,axis=1,kind='stable')[:,:16]
        z=batch[:,:,2:]
        for name,col in [('raw11',z),('recon11',abs(z-ps[-1]))]:
            compare[name].append(np.median(col,axis=1))
            compare[name+'_16'].append(np.median(np.take_along_axis(col,ids[:,:,None],axis=1),axis=1))
            compare[name+'_random'].append(np.median(np.take_along_axis(col,idx[start:start+128,:,None],axis=1),axis=1))
    parts={k:np.concatenate(v) for k,v in compare.items()}
    parts['raw11_and_recon11']=np.column_stack([parts['raw11'],parts['recon11']])
    for det in ['bfree','drct']:
        p=np.array([float(t[det]) for t in rows]);base=(p>=.5).astype(int)
        margin=cut(p,a);h=abs(p-.5)<=margin
        test=np.flatnonzero(b&h)
        w=np.zeros((5000,len(test)),np.int16)
        rng=np.random.default_rng(SEED)
        for name in PRIMARY:
            for lab in (0,1):
                whole=np.flatnonzero(b&(g==name)&(y==lab))
                place=(g[test]==name)&(y[test]==lab)
                w[:,place]=weights(bl[whole],5000,rng)[:,h[whole]]
        for seed in range(SEED,SEED+30):
            use=np.random.default_rng(seed).choice(np.flatnonzero(a&~r&h),128,replace=False)
            eligible=a&~r&h&(y==0);eligible[use]=False
            scenes=set(bl[use][g[use]=='synthbuster'])
            eligible&=~((g=='synthbuster')&np.isin(bl,list(scenes)))
            budget=int(sum(eligible&(p>=.5)))
            preds={'base':base}
            for name,col in parts.items():
                x=np.column_stack([logit(p),col])
                head=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=500,tol=1.e-7))
                head.fit(x[use],y[use])
                score=head.predict_proba(x)[:,1]
                t=cap(score,eligible,budget)
                preds[name]=pred=np.where(h,score>=t,base)
                vals=[auc(y[b&h&(g==s)],score[b&h&(g==s)]) for s in PRIMARY]
                table.append(dict(detector=det,head=name,seed=seed,macro=np.mean(vals),
                             budget=budget,n_cal=eligible.sum(),threshold=t,**aggregate(pred,b,y,base,h)))
                if seed==SEED and name=='raw11_16':
                    params=dict(name=det,seed=SEED,margin=margin,loc=loc.tolist(),scale=scale.tolist(),
                        mean=head[0].mean_.tolist(),std=head[0].scale_.tolist(),coef=head[-1].coef_[0].tolist(),
                        bias=head[-1].intercept_[0],threshold=t)
                    (out/(det+'.json')).write_text(json.dumps(params,indent=2),encoding='utf8')
                    for j in np.flatnonzero(~a):
                        v=review(params,p[j],raw[j])
                        assert v['decision']==pred[j] and (not h[j] or abs(v['head_score']-score[j])<1e-6)
                        plugin_cases.append(dict(detector=det,id=rows[j]['id'],set=g[j],label=y[j],first=p[j],
                            reviewed=int(h[j]),head_score=v.get('head_score',''),decision=v['decision']))
            if seed==SEED:
                for k,refname in [(k,'base') for k in parts]+[('raw11_16','raw11_random'),('raw11_16','raw11'),
                    ('raw11_16','recon11_16'),('recon11_16','recon11_random'),('raw11_and_recon11','raw11')]:
                    delta=(preds[refname][test]!=y[test]).astype(int)-(preds[k][test]!=y[test]).astype(int)
                    ci(interval,det,'net',k+'-vs-'+refname,delta.sum(),w@delta)
    save(out/'vector_repeats.csv',table);save(out/'vector_intervals.csv',interval);save(out/'plugin_cases.csv',plugin_cases)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
