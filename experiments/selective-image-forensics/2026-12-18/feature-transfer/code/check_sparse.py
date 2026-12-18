from build import *
import plugin,sparse
from paired import STEP
def save(s):
    tiny=json.loads((s/'results/control.json').read_text())
    cfg={}
    for d,p in OLD.items():
        c=np.array(p['coef'])/p['std']
        b=p['bias']-c@p['mean']
        common={k:p[k] for k in ['loc','scale','margin']}
        small=tiny[d]['five']
        cfg[d]=dict(full=dict(**common,mode='full',w=c.tolist(),b=b,threshold=p['threshold']),
            five=dict(**common,mode='five',w=np.array(small['w'])[[0,2,3,4,5,10]].tolist(),b=small['b'],threshold=small['threshold']))
    Path(__file__).with_name('sparse.json').write_text(json.dumps(cfg,indent=2),encoding='utf8',newline='\n')
def audit(item):
    path,i,z,p1,p2=item
    with path.open('rb') as f:
        f.seek(i*STEP);buf=f.read(STEP)
    base=OLD['bfree']
    v,ids=plugin.representation(z,base)
    for p,expect in [(p1,v),(p2,v[[1,2,3,4,9]])]:
        ix,x=sparse.vector(buf,p)
        assert np.array_equal(ix,ids) and np.array_equal(x,expect)
    return i
def main(s):
    save(s)
    report=[];lat=[]
    p={(d,m):sparse.params(d,m) for d in DETS for m in ['full','five']}
    for tag in ['hold','holdjpg','wild','extra','tellif','seal']:
        out=s/'results';raw=s/(tag+'.rgb')
        rows=read(out/(tag+'-cases.csv'))
        sm=read(out/(tag+'-control-cases.csv'))
        z=np.load(s/(tag+'-z.npy'))[:,0]
        assert len(rows)==len(sm)==2*len(z)
        hard=[i for i in range(len(z)) if rows[i]['hard']=='1' or rows[len(z)+i]['hard']=='1']
        with ProcessPoolExecutor(4) as ex:
            assert list(ex.map(audit,[(raw,i,z[i],p['bfree','full'],p['bfree','five']) for i in hard],chunksize=12))==hard
        pred=0
        with raw.open('rb') as f:
            for i,r in enumerate(rows):
                j=i%len(z);d=r['detector'];score=float(r['score'])
                a=plugin.review(OLD[d],score,z[j])
                assert a['decision']==int(r['plain_pooled'])
                assert sm[i]['id']==r['id'] and sm[i]['detector']==d
                for m,k,q in [('full','plain_pooled',r),('five','five',sm[i])]:
                    if a['reviewed']:
                        cfg=p[d,m]
                        v,ids=plugin.representation(z[j],cfg)
                        if m=='five':v=v[[1,2,3,4,9]]
                        pred=int(expit(np.r_[lp(score),v]@cfg['w']+cfg['b'])>=cfg['threshold'])
                    else:pred=sparse.review(p[d,m],score)['decision']
                    assert pred==int(q[k])
        report.append(dict(tag=tag,n=len(z),union_reviewed=len(hard),old_plugin_rows=len(rows),sparse_head_rows=2*len(rows),mismatch=0))
        print(report[-1],flush=True)
        if tag!='hold' or '--reuse-time' in sys.argv:continue
        rng=np.random.default_rng(SEED)
        ids=rng.choice(hard,size=270,replace=False)
        with raw.open('rb') as f:
            for j,i in enumerate(ids):
                f.seek(i*STEP);buf=f.read(STEP)
                k=next(u for u in [i,i+len(z)] if rows[u]['hard']=='1')
                r=rows[k];d=r['detector'];score=float(r['score'])
                rec=dict(id=r['id'],det=d)
                for m in rng.permutation(['classic','full','five']):
                    t=time.perf_counter_ns()
                    if m=='classic':a=plugin.review(OLD[d],score,features(buf))
                    else:a=sparse.review(p[d,m],score,buf)
                    rec[m]=(time.perf_counter_ns()-t)/1e6
                    assert a['decision']==(int(sm[k]['five']) if m=='five' else int(r['plain_pooled']))
                if j>=30:lat.append(rec)
    dump(out/'sparse-audit.csv',report)
    if not lat:return
    dump(out/'cpu-latency.csv',lat)
    print({k:np.percentile([r[k] for r in lat],[50,90]).tolist() for k in ['classic','full','five']})
if __name__=='__main__':main(Path(sys.argv[1]))
