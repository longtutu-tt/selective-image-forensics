from summarize10 import *
from extra10 import randomspace,cross
from tie10 import correct
from alignment10 import analyze
from permutation10 import shuffle
from tempfile import TemporaryDirectory
import time
def replay(s):
    with TemporaryDirectory() as temp:
        o=Path(temp);train(s,o);measure(s,o);main(o);randomspace(s,o);cross(s,o);correct(o);analyze(s,o);shuffle(s,o)
        for f in o.iterdir():
            orig=s/'results'/f.name
            if f.suffix=='.npz':
                p=loadfile(f);q=loadfile(orig);assert set(p)==set(q)
                for name,x in p.items():
                    if x.dtype.kind in 'US':assert np.array_equal(x,q[name])
                    else:np.testing.assert_allclose(x,q[name],rtol=1e-6,atol=1e-7)
            else:pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(orig),check_exact=False,atol=1.e-7,rtol=1e-6)
        print('recomputed',len(list(o.iterdir())),'files',flush=True)
def checktables(s):
    o=s/'results';c=pd.read_csv(o/'cases.csv.gz');m=pd.read_csv(o/'metrics.csv')
    fields=['view','family','det','method']
    by=m[(m.tag=='t')&(m.budget.isin([10,100]))].set_index(fields)
    assert len(c)==290*2*4*3*3*16 and len(by)==36*16
    agg=0
    for key,g in c.groupby(fields):
        a=by.loc[key]
        assert len(g)==580 and g.id.is_unique and sum(g.y)==290
        assert g.ask.sum()==a.n_ask and g.ask.sum()==(0 if key[-1]=='base' else 580 if key[-1]=='full' else 58)
        for name,t in [('actual',a.threshold),('safe',a.safe_cut),('eq',a.eq_cut)]:
            assert np.array_equal(g.score.to_numpy()>t,g[name])
            assert np.isclose(g.loc[g.y==0,name].sum()/2.9,a[name+'_fpr'])
            assert np.isclose(g.loc[g.y==1,name].sum()/2.9,a[name+'_tpr'])
            agg+=2
    assert (m.eq_fpr<=5.00000001).all()
    assert (m.actual_fpr>=m.safe_fpr-1e-9).all() and (m.actual_tpr>=m.safe_tpr-1e-9).all()
    assert (m[m.method!='base'].n_ask==m[m.method!='base'].eval('n*budget/100').astype(int)).all()
    q=pd.read_csv(o/'thresholds.csv');assert (q.fp<=25).all() and (q.safe_fp<=q.fp).all()
    iv=pd.read_csv(o/'intervals.csv');base=pd.read_csv(o/'summary.csv')
    base=base[(base.tag=='t')&base.budget.isin([10,100])].set_index(['view','method'])
    for row in iv[iv.stat!='pair'].itertuples():
        val=base.loc[(row.view,row.method),row.stat]
        if row.ref!='zero_ref':val-=base.loc[(row.view,row.ref),row.stat]
        assert abs(val-row.value)<1e-7
    print('tables',len(m),'primary decisions',len(c),'rates',agg,'CI centers',len(iv[iv.stat!='pair']),flush=True)
def rgb(s):
    ts=time.monotonic()
    t,X,P=load(s,'t');c=pd.read_csv(s/'results/cases.csv.gz')
    rgb=np.memmap(s/'t-views.rgb',dtype='u1',mode='r').reshape(3,len(t),-1)
    n=0;num=0
    for (v,fam,d),g in c[c.view=='recode'].groupby(['view','family','det']):
        j=V.index(v);h=D.index(d)
        for md,q in g.groupby('method'):
            ix=t.set_index('id').index.get_indexer(q.id)
            assert min(ix)>=0
            calls=[]
            def cb(name,idx):
                calls.extend(idx)
                assert name!=d
                return P[ix[idx],j,D.index(name)]
            a,ask=review(P[ix,j,h],d,md,view=v,buffers=[rgb[j,i] for i in ix],callback=cb,directory=s/'plugin')
            assert sorted(ask)==np.flatnonzero(q.ask).tolist(),(md,v,d)
            assert np.array_equal(a,q.actual),(md,v,d)
            if md in B:assert sorted(calls)==sorted(ask) and len(set(calls))==len(ask)
            else:assert not calls
            n+=len(q);num+=len(calls)
    print('tested RGB',n,'callback indices',num,'seconds',round(time.monotonic()-ts,2),flush=True)
def export(s):
    a=s/'plugin';a.mkdir(exist_ok=True)
    for nm in ['module10','peer','condition','patches','extract','micro']:
        shutil.copyfile(Path(__file__).parent/(nm+'.py'),a/(nm+'.py'))
    for x in (s/'results').glob('*.npz'):shutil.copyfile(x,a/x.name)
    shutil.copyfile(s/'frozen/conditional.npz',a/'conditional.npz')
if __name__=='__main__':
    s=Path(sys.argv[1])
    if '--rgb' in sys.argv:export(s);rgb(s)
    else:replay(s);checktables(s)
