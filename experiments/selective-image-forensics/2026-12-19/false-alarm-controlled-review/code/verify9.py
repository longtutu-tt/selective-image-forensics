from evaluate9 import *
from summary9 import summary
from stress9 import stress
from resplit9 import resplit
from local9 import local
from tempfile import TemporaryDirectory
def replay(s):
    o=s/'results'
    with TemporaryDirectory() as tmp:
        a=Path(tmp);run(s,a);summary(a);stress(s,a);resplit(s,a);local(s,a)
        for f in a.iterdir():
            t=o/f.name
            if f.suffix=='.npy':np.testing.assert_allclose(np.load(t),np.load(f),rtol=1.e-6,atol=1.e-8)
            elif f.suffix=='.npz':
                with np.load(f,allow_pickle=False) as p,np.load(t,allow_pickle=False) as q:
                    assert set(p.files)==set(q.files)
                    for k in p.files:
                        if p[k].dtype.kind in 'US':assert np.array_equal(p[k],q[k])
                        else:np.testing.assert_allclose(p[k],q[k],rtol=1.e-6,atol=1.e-8)
            else:pd.testing.assert_frame_equal(pd.read_csv(t),pd.read_csv(f),check_exact=False,rtol=1.e-6,atol=1.e-8)
        print('Rebuilt outputs',len(list(a.iterdir())),flush=True)
def checkresults(s):
    o=s/'results';m=pd.read_csv(o/'metrics.csv');c=pd.read_csv(o/'cases.csv.gz');cal=pd.read_csv(o/'calibration.csv')
    assert len(c)==3*3*4*800*len(ALL)
    assert (cal.fp<=np.floor(cal.alpha*5)).all()
    assert (m.calls<=10+1.e-8).all() and (m.fpr<=m.full_fpr+1.e-8).all() and (m.tpr<=m.full_tpr+1.e-8).all()
    assert (m.eqcap_fpr<=m.alpha+1e-8).all() and (m.eq_fpr<=m.alpha+1e-8).all()
    assert np.allclose(m[m.method=='base'].calls,0)
    fields=['view','family','det','method']
    mt=m.query("mode=='matched' and alpha==5").set_index(fields);n=0
    for key,g in c.groupby(fields):
        row=mt.loc[key]
        assert len(g)==800 and g.pair.nunique()==400 and g.id.is_unique and g.y.sum()==400
        width=0 if key[-1]=='base' else 3 if key[-1]=='plattmix' else .5
        z=np.where(g.ask==1,g.score,g.u-width)
        assert np.all(abs(g.score-g.u)<=width+1e-8)
        assert np.array_equal(z>row.threshold,g.pred)
        assert np.all(g.pred<=g.full)
        assert np.array_equal(g.score>row.threshold,g.full)
        assert np.isclose(g.ask.sum()/8,row.calls)
        if key[-1] in B+['plattmix']:
            assert np.array_equal(g.ask,g.peer>=0)
            assert not (g.peer==D.index(key[2])).any()
        for y,nm in [(0,'fpr'),(1,'tpr')]:
            for name in ['','full_','near_','eq_','eqcap_']:
                col=name.rstrip('_') or 'pred';assert np.isclose(100*g[g.y==y][col].mean(),row[name+nm])
        n+=1
    summary0=pd.read_csv(o/'summary.csv').query("mode=='matched' and alpha==5").set_index(['view','method'])
    iv=pd.read_csv(o/'intervals.csv');iv=iv[(iv.scope=='all')&(iv.metric!='pair')]
    for a in iv.itertuples():
        stat=a.metric.removeprefix('pred_')
        def lookup(name):return 0 if name=='zero' else summary0.loc[(a.view,name),stat]
        assert np.isclose(a.mean,lookup(a.method)-lookup(a.ref))
    print('Independent audit:',len(m),'policies,',n,'primary groups,',len(c),'decisions,',len(iv),'interval means',flush=True)
def rgb(s):
    import time
    t,X,P=load(s,'r');data=np.memmap(s/'r-views.rgb',dtype='uint8',mode='r',shape=(3,len(t),512*512*3))
    c=pd.read_csv(s/'results/cases.csv.gz');start=time.monotonic();count=0;calls=0
    for (family,det,md),q in c[(c.view=='recode')&(c.method!='random')].groupby(['family','det','method']):
        h=D.index(det);ix=t.set_index('id').index.get_indexer(q.id)
        assert min(ix)>=0
        ask=[]
        def cb(name,indices):
            j=D.index(name)
            assert (q.peer.to_numpy()[indices]==j).all() and j!=h
            ask.extend(indices)
            return P[ix[indices],1,j]
        out,ii,pick=review(P[ix,1,h],det,md,buffers=[data[1,i] for i in ix],callback=cb,directory=s/'plugin')
        assert np.array_equal(out,q.pred) and sorted(ii)==np.flatnonzero(q.ask).tolist()
        if md in B+['plattmix']:assert sorted(ask)==sorted(ii) and len(ask)==len(set(ask))
        else:assert not ask
        calls+=len(ask);count+=len(out)
    print('RGB plugin decisions',count,'peer requests',calls,'seconds',round(time.monotonic()-start,1))
if __name__=='__main__':
    s=Path(sys.argv[1])
    if '--only-rgb' not in sys.argv:replay(s);checkresults(s)
    if '--only-rgb' in sys.argv:rgb(s)
