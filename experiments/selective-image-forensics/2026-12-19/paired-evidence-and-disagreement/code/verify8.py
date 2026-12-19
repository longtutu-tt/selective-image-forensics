"""Rebuild the numeric archive and independently audit paired comparisons."""
from pathlib import Path
import sys,tempfile,hashlib,numpy as np,pandas as pd
from run8 import run
from summarize8 import summarize
from peer import D
import switch8,signal8
def verify(s):
    o=s/'results'
    with tempfile.TemporaryDirectory() as folder:
        f=Path(folder);run(s,f);summarize(f)
        for x in f.iterdir():
            y=o/x.name
            if x.suffix=='.npz':
                with np.load(x) as a,np.load(y) as b:
                    assert set(a.files)==set(b.files)
                    for col in a.files:
                        if a[col].dtype.kind in 'US':assert np.array_equal(a[col],b[col])
                        else:np.testing.assert_allclose(a[col],b[col],atol=1e-8,rtol=1e-6)
            else:pd.testing.assert_frame_equal(pd.read_csv(x),pd.read_csv(y),check_exact=False,atol=1e-8,rtol=1e-6)
        print('Replay files',len(list(f.iterdir())))
    c=pd.read_csv(o/'cases.csv.gz');m=pd.read_csv(o/'metrics.csv')
    keys=['tag','view','family','det'];by=c.groupby(keys)
    assert len(c)==17280+5760 and len(by)==48
    for row in m.itertuples():
        z=by.get_group(tuple(getattr(row,key) for key in keys))
        y=z.y.to_numpy();b=z.p.to_numpy()>=.5;v=z[row.method].to_numpy()
        assert len(z)==480 and y.sum()==240 and np.array_equal(b,z.base)
        assert (v!=b).sum()==row.fix+row.harm
        assert sum((v==1)&(y==0))==row.fp and sum((v==0)&(y==1))==row.fn
        assert abs(row.gain-(sum(v==y)-sum(b==y))*100/480)<1e-8
        if row.method not in ('single','platt','calstrong'):
            assert (z.loc[z.review==0,row.method]==z.loc[z.review==0,'base']).all()
    intervals=pd.read_csv(o/'intervals.csv')
    rows=intervals[intervals.stat=='accuracy_pp']
    for a in rows.itertuples():
        t=m[(m.tag==a.tag)&(m.view==a.view)]
        if a.scope=='no_dda_first':t=t[t.det!='dda']
        elif a.scope!='all':t=t[t.family==a.scope]
        assert abs(a.value-(t.loc[t.method==a.method,'acc'].mean()-t.loc[t.method==a.ref,'acc'].mean()))<1e-7
    for k in 'pq':
        t=pd.read_csv(s/f'bank/{k}.csv')
        assert len(t)==t.id.nunique() and t.scene.nunique()==240
        hh=pd.read_csv(s/f'bank/{k}-hashes.csv');assert np.array_equal(t.id,hh.native)
        for det in D:
            score=pd.read_csv(s/f'bank/{k}-{det}.csv')
            assert np.array_equal(np.tile(t.id,3),score.id)
    print('Independent checks:',len(m),'metrics,',len(rows),'interval centers,',len(c),'decisions')
def verify_rgb(s):
    import time
    c=pd.read_csv(s/'results/cases.csv.gz');n=0;t0=time.monotonic()
    for k in 'pq':
        t=pd.read_csv(s/f'bank/{k}.csv')
        images=np.memmap(s/f'{k}-views.rgb',dtype='uint8',mode='r').reshape(3,len(t),-1)
        ids=t.set_index('id').index
        for (view,family,d),g in c[c.tag==k].groupby(['view','family','det']):
            v=['native','recode','webp'].index(view);ii=ids.get_indexer(g.id)
            assert min(ii)>=0
            data=[images[v,i] for i in ii];p=g.p.to_numpy()
            calls=[]
            def cb(j,ix):
                assert j!=d
                calls.extend(ix)
                assert np.array_equal(g.choice.to_numpy()[ix],np.repeat(j,len(ix)))
                return pd.read_csv(s/f'bank/{k}-{j}.csv').p.to_numpy().reshape(3,-1)[v,ii[ix]]
            a,sel,cho=switch8.review(data,p,d,cb,s/'results/switch.npz')
            assert sorted(calls)==sorted(sel) and len(set(calls))==48 and np.array_equal(a,g.switch)
            for method in ['lower','left']:
                a,idx,z=signal8.review(data,p,method,s/'pluginA')
                assert np.array_equal(idx,sel) and np.array_equal(a,g[method])
            n+=len(g)
    print('RGB A and B plugin/call checks',n,round(time.monotonic()-t0,1),'s')
if __name__=='__main__':
    s=Path(sys.argv[1]);verify(s)
    if '--rgb' in sys.argv:verify_rgb(s)
