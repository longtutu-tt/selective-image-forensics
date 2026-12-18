from study import *
def target_only(z,model,random_idx,mode):
    loc,scale,edges,self_edges,direct,info=model
    a=np.clip((z-loc)/scale,-8,8)
    ctx=a[nb,:2]
    med=np.nanmedian(np.where(near[:,:,None]>0,ctx,np.nan),axis=1)
    diff=np.abs(a[:,:2]-med).sum(1)
    ids=np.argsort(-diff,kind='stable')[:16] if mode!='random' else random_idx
    if mode=='direct':
        ref=direct[np.searchsorted(self_edges,a[ids,0])]
        return np.median((np.abs((a[ids,2:]-ref[:,0])/ref[:,1])).mean(-1))
    bins=np.searchsorted(edges,med[ids,0])
    w=dist_w[ids]*(1/(1+np.abs(ctx[ids,:,0]-med[ids,0,None])))
    pred=np.einsum('ijk,ij->ik',a[nb[ids],2:],w/w.sum(1,keepdims=True))
    e=np.abs(a[ids,2:]-pred).mean(-1)
    cal=info['stable'][bins]
    return np.median(np.abs((e-cal[:,0])/cal[:,1]))
def run(root,old,out):
    rows=read(root/'manifest.csv')
    g,y,a,ref,blocks=metadata(rows)
    z=np.load(root/'tiles.npz')['z']
    indices=random_indices(rows)
    bank=fit(z[ref&(y==0)])
    values=dict(np.load(root/'pooled.npz'))
    rng=np.random.default_rng(SEED)
    sample=np.concatenate([rng.choice(np.flatnonzero((~a)&(g==name)&(y==lab)),32,replace=False)
                           for name in PRIMARY for lab in (0,1)])
    rng.shuffle(sample)
    paths={p.stem:p for p in (old/'bfree-frozen-replication-20261212/tiles').glob('*/*.rgb')}
    results=[]
    for j,i in enumerate(np.r_[sample[:12],sample]):
        raw=paths[rows[i]['id']].read_bytes()
        tic=time.perf_counter_ns()
        loc=features(raw)
        end=time.perf_counter_ns()
        assert np.allclose(loc,z[i],atol=1.e-6)
        t=dict(id=rows[i]['id'],ms_features=(end-tic)/1.e6)
        for mode in rng.permutation(['target','random','direct','all']):
            tic=time.perf_counter_ns()
            if mode=='all':
                result=transform(loc[None],bank,indices[i:i+1])['stable_all'][0]
            else:result=target_only(loc,bank,indices[i],mode)
            duration=(time.perf_counter_ns()-tic)/1.e6
            expected=values['direct_target' if mode=='direct' else 'stable_'+mode][i]
            assert np.isclose(result,expected,atol=.00001),(i,mode,result,expected)
            t['ms_'+mode]=duration
        if j>=12:results.append(t)
    save(out/'timing.csv',results)
    for method in ['features','target','random','direct','all']:
        times=np.array([t['ms_'+method] for t in results])
        total=times if method=='features' else times+np.array([t['ms_features'] for t in results])
        print(method,'mean/median/P95',np.round([total.mean(),*np.percentile(total,[50,95])],4),'head mean',times.mean())

if __name__=='__main__':run(*(Path(x) for x in sys.argv[1:4]))
