"""Secondary analyses for fixed false positives and the weakly supervised patch selection."""
from diagnostics import *
def run(root,out):
    rows=read(root/'manifest.csv')
    g,y,a,r,blocks=metadata(rows)
    b=(~a)&(g!='synthbuster')
    for row,d in zip(rows[a.sum():],read(root/'drct-b.csv')):
        assert row['id']==d['id'];row['drct']=d['center']
    fs=dict(np.load(root/'pooled.npz'))
    weak=read(out/'weak_per_image.csv')
    confidence=[];records=[];detail=[];pairing=[]
    for det in ['bfree','drct']:
        p=np.array([float(t[det]) for t in rows]);base=(p>=.5).astype(int)
        h=abs(p-.5)<=cut(p,a)
        idx=np.flatnonzero(b&h)
        w=np.zeros((5000,len(idx)),np.int16)
        rng=np.random.default_rng(SEED)
        for name in PRIMARY:
            for j in range(2):
                all_ids=np.flatnonzero(b&(g==name)&(y==j))
                mask=(g[idx]==name)&(y[idx]==j)
                w[:,mask]=weights(blocks[all_ids],5000,rng)[:,h[all_ids]]
        def paired(k,first,next):
            delta=(first[idx]!=y[idx]).astype(int)-(next[idx]!=y[idx]).astype(int)
            ci(confidence,det,'net',k,delta.sum(),w@delta)
        wk={}
        for k in ['recal_none','random_trust','uncertain_trust','uncertain_distance','suspect_trust','random_soft','uncertain_soft']:
            v=[x for x in weak if x['detector']==det and x['policy']+'_'+x['weight']==k]
            assert [r['id'] for r in v]==[rows[i]['id'] for i in idx]
            wk[k]=base.copy()
            wk[k][idx]=np.array([float(r['prob']) for r in v])>=.5
        for ka,kb in [('uncertain_trust','random_trust'),('uncertain_soft','random_soft'),
                      ('uncertain_trust','uncertain_distance'),('uncertain_trust','recal_none')]:
            paired('weak_'+ka+'-vs-'+kb,wk[kb],wk[ka])
        for seed in range(SEED,SEED+30):
            cal=a&~r
            results,used=fit_heads(fs,p,cal&h,~r,y,seed)
            eligible=cal&h&(y==0);eligible[used]=False
            budget=int(sum(eligible&(p>=.5)))
            classify={}
            for k in ['recal','plus_patch','plus_direct','plus_both']:
                t=cap(results[k],eligible,budget)
                pred=np.where(h,results[k]>=t,base)
                classify[k]=pred
                records.append(dict(detector=det,seed=seed,method=k,t=t,**aggregate(pred,b,y,base,h)))
                if seed==SEED:
                    paired('devFP_'+k+'-vs-base',base,pred)
                    for name in PRIMARY:
                        m=b&(g==name)
                        detail.append(dict(detector=det,dataset=name,method=k,**aggregate(pred,m,y,base,h)))
            if seed==SEED:
                paired('devFP_combined-vs-direct',classify['plus_direct'],classify['plus_both'])
                paired('devFP_direct-vs-patch',classify['plus_patch'],classify['plus_direct'])
        routes=read(out/'routing.csv')
        for key in ['recal','patch','direct']:
            def nets(gate):return np.array([int(t['net']) for t in routes if t['detector']==det and t['review']==key and t['gate']==gate])
            delta=nets('gain')-nets('nearest')
            pairing.append(dict(detector=det,head=key,better=sum(delta>0),worse=sum(delta<0),median=np.median(delta)))
    save(out/'fp_sensitivity.csv',records)
    save(out/'fp_primary_by_source.csv',detail)
    save(out/'secondary_intervals.csv',confidence)
    save(out/'router_pairs.csv',pairing)
    for det in ['bfree','drct']:
        for k in ['recal','plus_patch','plus_direct','plus_both']:
            z=[v for v in records if v['detector']==det and v['method']==k]
            print(det,k,*[np.percentile([t[c] for t in z],[25,50,75]) for c in ['net','fp','fn']])

if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
