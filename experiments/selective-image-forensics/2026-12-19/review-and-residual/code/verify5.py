from learn import *
from measure import assess
from aggregate import summary
def check(s):
    root=s/'results';dd=pd.read_csv(root/'decisions.csv.gz')
    sm=pd.read_csv(root/'counts.csv')
    trace=pd.read_csv(root/'chosen.csv.gz')
    assert len(dd)==86960 and dd.id.nunique()==3750 and len(trace)==8696
    assert dd['selected'].sum()==len(trace)
    assert not dd.duplicated(['tag','view','det','id']).any()
    assert (trace.groupby(['tag','det','view']).size().to_numpy()>0).all()
    assert np.array_equal(dd['base'],dd['first']>=.5)
    assert np.array_equal(dd['base'],dd.repeat)
    assert len(dd.query("tag=='h' and selected==1"))==576
    df=dd.copy();df['eligible']=df.eligible.astype(bool)
    expected=np.where(df.eligible,logit(df['first'])+.5*np.clip(logit(df.peer_score),-6,6)>=0,df.base)
    assert np.array_equal(expected,df.single)
    ncheck=0
    for (t,v,d),a in df.groupby(['tag','view','det']):
        v0=sm[(sm.tag==t)&(sm.det==d)&(sm.view==v)]
        m=v0.method.to_list()
        z=a[m].to_numpy();y=a.y.to_numpy()[:,None]
        right=z==y;ok=a.base.to_numpy()[:,None]==y
        assert np.all((right&~ok).sum(0)==v0.fix.to_numpy())
        assert np.all((~right&ok).sum(0)==v0.harm.to_numpy())
        assert np.all(((z==1)&(y==0)).sum(0)==v0.fp.to_numpy())
        assert np.all(((z==0)&(y==1)).sum(0)==v0.fn.to_numpy())
        assert np.allclose(right.mean(0)*100,v0.acc.to_numpy())
        ncheck+=len(m)
        if a.eligible.any():
            u=a[a.eligible]
            # direct Cartesian product of all eligible logits verifies permutation mean
            pred=logit(u['first'].to_numpy())[:,None]+.5*np.clip(logit(u.peer_score.to_numpy()),-6,6)[None,:]>=0
            assert np.allclose((pred==u.y.to_numpy()[:,None]).mean(1),u.shuffled)
        assert (a.loc[a.selected==0,'adaptive']==a.loc[a.selected==0,'base']).all()
    totals=pd.read_csv(root/'summary.csv');diff=pd.read_csv(root/'contrast.csv')
    idx=totals.set_index(['group','view','det','method']).acc
    for r in diff.itertuples():
        key=r.group,r.view,r.det
        assert abs(idx[key+(r.method,)]-idx[key+(r.ref,)]-r.delta)<1.e-6
    for g,t in [('ABC',TAGS[:3]),('EFG',TAGS[4:7]),('H',['h'])]:
        q=sm[sm.tag.isin(t)].groupby(['tag','method']).acc.mean().groupby('method').mean()
        for met,val in q.items():assert abs(idx[g,'all','all',met]-val)<1.e-6
    print('verified',len(dd),'decisions',len(trace),'candidates',ncheck,'method rows',len(diff),'contrasts')
if __name__=='__main__':
    s=Path(sys.argv[1])
    if 'replay' in sys.argv:
        old=dict(np.load(s/'results/gates.npz'));w=fit(s)
        print('max parameter change',max(abs(old[k]-v).max() for k,v in w.items()))
        assess(s,TAGS);summary(s)
    check(s)
