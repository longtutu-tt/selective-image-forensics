"""Checks independent from summary generation. Refit the four real models/comparators and verify the adapter."""
from compare import *
import rankfit
from evidence import fit
from real_review import load_real
from routing import review_single,apply_budget
from flex import apply_local
from real_review import apply
def refit(s):
    root=s/'results'
    bank=dict(np.load(root/'real-vectors.npz'))
    main=load_real(root/'real-target.json')
    score=[]
    for mode,vec in bank.items():
        q=fit(vec,{k:main[k] for k in ['loc','scale','mode']})
        h=load_real(root/('real-'+mode+'.json'))
        err=max(np.max(abs(np.array(q[k])-np.array(h[k]))) for k in ['loc','scale','centers','scales','precision','offset','spread'])
        score.append(float(err))
    h=json.loads((root/'rank.json').read_text())
    model=rankfit.train(root)
    for k in model:score.append(max(abs(np.array(model[k])-h[k])))
    assert max(score)<1e-5
    print('refit',len(score),max(score))
def measurements(s):
    dest=s/'results';report=[]
    for tag in TAGS:
        rows=read(s/(tag+'.csv'));n=len(rows)
        main=read(dest/(tag+'-cases.csv'));extra=read(dest/(tag+'-flex-cases.csv'))
        route=read(dest/(tag+'-route-cases.csv'))
        routekeys=json.loads((dest/'route-order.json').read_text())
        for j,op in [(0,'native'),(9,'chain')]:
            d=DETS[TAGS.index(tag)]
            a=[t for t in main if t['det']==d and t['view']==op]
            b=[t for t in extra if t['det']==d and t['view']==op]
            c=[t for t in route if t['det']==d and t['view']==op]
            assert [r['id'] for r in rows]==[r['id'] for r in a]==[r['id'] for r in b]==[r['id'] for r in c]
            p=np.array([float(t['p']) for t in a]);peer='bfree' if d=='dda' else 'dda'
            peer_score=np.array([float(t['p']) for t in main if t['det']==peer and t['view']==op])
            raw=np.memmap(s/(tag+'-views.rgb'),mode='r',dtype=np.uint8,shape=(10,n,STEP))
            def buf(i):return raw[j,i].tobytes()
            vals={}
            vals['real']=apply(range(n),p,reader=buf)[0]
            for k in ['cap_pair','anchor']:vals[k]=apply_local(range(n),p,mode=k,reader=buf)[0]
            for k in ['confidence','anchor','real']:
                vals[k+'_10']=apply_budget(range(n),p,lambda idx:peer_score[idx],method=k,reader=buf)[0]
            vals['single']=np.array([review_single(pi,lambda:qi)['decision'] for pi,qi in zip(p,peer_score)])
            for key,q in vals.items():
                if key in ['anchor','cap_pair']:ref=[int(r[key]) for r in b]
                elif key=='real':ref=[int(r[key]) for r in a]
                else:ref=[int(r['decisions'][routekeys.index(key)]) for r in c]
                diff=int(sum(q!=ref))
                report.append(dict(tag=tag,op=op,det=d,method=key,n=n,mismatch=diff))
                assert not diff,(key,tag,op,d,diff)
            print('adapter',tag,d,op,n,flush=True)
    dump(dest/'implementation.csv',report)
def stream(s):
    out=s/'results'
    rows=read(s/'stream.csv')
    n=len(rows)
    assert set(r['id'] for r in rows).isdisjoint({v['id'] for t in TAGS+['real','dev'] for v in read(s/f'{t}.csv')})
    metrics=read(out/'stream-metrics.csv');a=read(out/'stream-cases.csv')
    cases=collections.defaultdict(list)
    for r in a:cases[r['det'],r['view']].append(r)
    for r in metrics:
        d=r['det'];v=r['view'];k=r['method']
        z=cases[d,v];assert len(z)==n and [t['id'] for t in z]==[t['id'] for t in rows]
        y=np.array([int(t['y']) for t in rows])
        b=np.array([float(t['score'])>=.5 for t in z]);q=np.array([int(t[k]) for t in z])
        assert sum((q!=y)&(y==0))==int(r['fp']) and sum((q!=y)&(y==1))==int(r['fn'])
        assert sum(b!=y)-sum(q!=y)==int(r['net'])
        if k=='single':
            peer=cases[r['peer'],v]
            pred=[review_single(float(t['score']),lambda:float(u['score']))['decision'] for t,u in zip(z,peer)]
            assert np.array_equal(pred,q)
    print('unseen processing',len(metrics),'verified')
if __name__=='__main__':
    s=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
    refit(s)
    if '--rgb' in sys.argv:measurements(s)
    if (s/'results/stream-metrics.csv').exists():stream(s)
